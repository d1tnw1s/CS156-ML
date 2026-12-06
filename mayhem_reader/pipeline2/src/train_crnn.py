"""Pipeline 2, numbers: a CRNN trained with CTC loss reads KDA and gold.

Labels      Tesseract's readings of the clean screenshots, kept only because all 40 team
            lines add up (read_numbers_clean.py). Photo crops inherit them.
Split       games 1 to 12 train, games 13 to 20 test (40 photos, 800 number crops).
Synthetic   glyphs cut from the clean training crops (connected components, matched to
            the known string) are pasted into new random numbers on real background strips.
            That gives thousands of strings in the client's own font.
Models
    tesseract   off the shelf OCR, same preprocessing as the clean labeling
    crnn clean  synthetic + clean training crops, all made photo like by photo_augment.py
    crnn photo  the same, plus the real photo crops of the training games
Scores      exact match, character error rate, both on clean screenshots and on photos,
            plus accuracy against coverage when low confidence readings get flagged.
"""
from __future__ import annotations
import argparse, re, subprocess, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from photo_augment import photo_like

H, W = 32, 176
CHARS = "0123456789/,"
C2I = {c: i + 1 for i, c in enumerate(CHARS)}   # 0 is the CTC blank
TRAIN_MAX_GAME = 12

def label_text(field: str, value: str) -> str:
    return value if field == "kda" else f"{int(value):,}"

def fit(img: np.ndarray) -> np.ndarray:
    """Resize to height 32 keeping the aspect ratio, pad right to width 176 with edge color."""
    h, w = img.shape[:2]
    nw = min(W, max(8, int(round(w * H / h))))
    r = np.asarray(Image.fromarray(img).resize((nw, H), Image.BILINEAR))
    out = np.empty((H, W, 3), np.uint8); out[:] = r[:, -1:].mean(axis=1, keepdims=True).astype(np.uint8)
    out[:, :nw] = r
    return out

# ------------------------------------------------------------ glyphs and synthetic strings

def components(img: np.ndarray):
    g = img.astype(np.float32).max(axis=2)
    mask = g > (g.min() + 0.45 * (g.max() - g.min()))
    cols = mask.any(axis=0)
    runs, x = [], 0
    while x < len(cols):
        if cols[x]:
            s = x
            while x < len(cols) and cols[x]: x += 1
            runs.append((s, x))
        x += 1
    return runs

def harvest(df: pd.DataFrame, root: Path):
    """Cut each character of the clean crops, using the known string to name each run.

    Returns glyphs per character, background strips, and the real gaps in pixels, split
    into gaps next to a slash and gaps between other characters.
    """
    glyphs = {(col, c): [] for col in ("white", "gold") for c in CHARS}
    bgs, gaps = [], {"slash": [], "other": []}
    for r in df.itertuples():
        img = np.asarray(Image.open(root / r.crop_file).convert("RGB"))
        text = r.text_label
        runs = components(img)
        if len(runs) != len(text):
            continue
        bright = img[img.max(axis=2) > 150].astype(np.float32)
        col = "gold" if len(bright) and (bright[:, 0] - bright[:, 2]).mean() > 60 else "white"
        for (s, e), ch in zip(runs, text):
            glyphs[(col, ch)].append(img[:, max(0, s - 1):e + 1])
        for i in range(len(runs) - 1):
            kind = "slash" if "/" in (text[i], text[i + 1]) else "other"
            gaps[kind].append(runs[i + 1][0] - runs[i][1])
        bgs.append(np.concatenate([img[:, :max(2, runs[0][0] - 2)], img[:, runs[-1][1] + 2:]], axis=1))
    return glyphs, bgs, gaps

def synth(rng, glyphs, bgs, gaps):
    """A new random KDA or gold string, built from real glyphs with real spacing."""
    if rng.random() < 0.5:
        text = f"{rng.integers(0, 31)}/{rng.integers(0, 21)}/{rng.integers(0, 61)}"
    else:
        text = f"{int(rng.integers(1500, 26000)):,}"
    bgcol = bgs[rng.integers(len(bgs))].reshape(-1, 3).mean(0)
    strip = lambda w: np.tile(bgcol, (40, max(0, w), 1)).astype(np.uint8)
    col = "gold" if rng.random() < 0.15 and all(glyphs[("gold", c)] for c in text) else "white"
    pieces = [strip(int(rng.integers(4, 30)))]
    for i, ch in enumerate(text):
        pool = glyphs[(col, ch)]; pieces.append(pool[rng.integers(len(pool))])
        if i < len(text) - 1:
            kind = "slash" if "/" in (ch, text[i + 1]) else "other"
            pieces.append(strip(int(rng.choice(gaps[kind]))))
    pieces.append(strip(int(rng.integers(4, 30))))
    img = np.concatenate(pieces, axis=1)
    return img, text

# ------------------------------------------------------------ model

class CRNN(nn.Module):
    def __init__(self, n_out=len(CHARS) + 1):
        super().__init__()
        def blk(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(pool))
        self.cnn = nn.Sequential(blk(3, 32, (2, 2)), blk(32, 64, (2, 2)), blk(64, 128, (2, 1)),
                                 blk(128, 128, (2, 1)), blk(128, 128, (2, 1)))   # 32x176 -> 1x44
        self.rnn = nn.LSTM(128, 96, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.out = nn.Linear(192, n_out)
    def forward(self, x):                      # x: B,3,32,176
        f = self.cnn(x).squeeze(2).transpose(1, 2)   # B,44,128, one feature column per 4 px
        return self.out(self.rnn(f)[0])        # B,44,13 logits

def tens(X):
    t = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    return (t - 0.5) / 0.5

def decode(logp: torch.Tensor):
    """Greedy CTC decoding. Confidence = product of the best per-column probabilities."""
    best = logp.argmax(2); conf = logp.max(2).values.sum(1).exp()
    out = []
    for row in best.tolist():
        s, prev = [], 0
        for k in row:
            if k != prev and k != 0: s.append(CHARS[k - 1])
            prev = k
        out.append("".join(s))
    return out, conf.numpy()

def cer(p: str, t: str) -> float:
    d = list(range(len(t) + 1))
    for i, a in enumerate(p, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(t, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[len(t)] / max(1, len(t))

def train(Xtr, ytr, epochs, log, name, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = CRNN(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    tgt = [torch.tensor([C2I[c] for c in s]) for s in ytr]
    for ep in range(epochs):
        net.train(); order = rng.permutation(len(Xtr)); tot, t0 = 0.0, time.time()
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            logp = F.log_softmax(net(tens(Xtr[b])), 2).transpose(0, 1)   # T,B,C for CTCLoss
            targets = torch.cat([tgt[j] for j in b]); tl = torch.tensor([len(tgt[j]) for j in b])
            il = torch.full((len(b),), logp.shape[0], dtype=torch.long)
            loss = ctc(logp, targets, il, tl)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sched.step()
            tot += loss.item() * len(b)
        log(f"  {name} epoch {ep + 1}/{epochs} ctc loss {tot / len(Xtr):.3f} ({time.time() - t0:.0f}s)")
    return net

@torch.no_grad()
def read(net, X):
    net.eval(); outs, confs = [], []
    for i in range(0, len(X), 256):
        o, c = decode(F.log_softmax(net(tens(X[i:i + 256])), 2)); outs += o; confs += list(c)
    return outs, np.array(confs)

def tesseract(img: np.ndarray, field: str) -> str:
    g = img.astype(np.float32).mean(2); g = (g - g.min()) / max(1, g.max() - g.min()) * 255
    big = Image.fromarray(g.astype(np.uint8)).resize((img.shape[1] * 4, img.shape[0] * 4), Image.LANCZOS)
    a = np.where(np.asarray(big) > 110, 0, 255).astype(np.uint8)
    wl = "0123456789/ " if field == "kda" else "0123456789,"
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        Image.fromarray(a).save(f.name)
        s = subprocess.run(["tesseract", f.name, "-", "--psm", "7", "-c", f"tessedit_char_whitelist={wl}"],
                           capture_output=True, text=True).stdout
    if field == "kda":
        n = re.findall(r"\d+", s); return "/".join(n)
    d = re.sub(r"\D", "", s); return f"{int(d):,}" if d else ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--synthetic", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--load", type=Path, default=None, help="skip training and load crnn_clean.pt and crnn_photo.pt from here")
    ap.add_argument("--tesseract-csv", type=Path, default=None,
                    help="saved Tesseract readings, used when the tesseract program isn't installed")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    logf = open(a.out / ("crnn_eval_log.txt" if a.load else "crnn_log.txt"), "w")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()

    clean = pd.read_csv(a.labels / "numbers_clean.csv"); clean = clean[clean.field.isin(["kda", "gold"])].copy()
    clean["text_label"] = [label_text(f, v) for f, v in zip(clean.field, clean.value)]
    clean["gnum"] = clean.game_id.str[1:].astype(int)
    photo = pd.read_csv(a.labels / "photo_crops.csv"); photo = photo[photo.kind.isin(["kda", "gold"])].copy()
    photo["text_label"] = [label_text(f, v) for f, v in zip(photo.kind, photo.label.astype(str))]
    photo["gnum"] = photo.game_id.str[1:].astype(int)
    ctr, cte = clean[clean.gnum <= TRAIN_MAX_GAME], clean[clean.gnum > TRAIN_MAX_GAME]
    ptr, pte = photo[photo.gnum <= TRAIN_MAX_GAME], photo[photo.gnum > TRAIN_MAX_GAME]

    test_sets = {"clean": cte, "photo": pte}
    Xte = {k: np.stack([fit(np.asarray(Image.open((a.crops if k == "clean" else a.labels / "photo_crops") / f).convert("RGB")))
                        for f in df.crop_file]) for k, df in test_sets.items()}
    rows = []
    def evaluate(net, name):
        for k, df in test_sets.items():
            o, c = read(net, Xte[k])
            for r, p, cf in zip(df.itertuples(), o, c):
                rows.append(dict(model=name, split=k, crop_file=r.crop_file, game_id=r.game_id,
                                 photo=getattr(r, "photo", ""), field=r.field if k == "clean" else r.kind,
                                 truth=r.text_label, pred=p, conf=float(cf)))
    if a.load:
        for name in ("crnn clean", "crnn photo"):
            net = CRNN(); net.load_state_dict(torch.load(a.load / f"{name.replace(' ', '_')}.pt")); evaluate(net, name)
            log(f"{name}: loaded")
    else:
        train_all(a, ctr, ptr, log, evaluate)
    run_tesseract(a, test_sets, rows, log)
    finish(a, rows, log)

def train_all(a, ctr, ptr, log, evaluate):
    """Build the synthetic, clean and photo training sets and train both CRNNs."""
    glyphs, bgs, gaps = harvest(ctr, a.crops)
    log("glyphs harvested: " + ", ".join(f"{k[0][0]}{k[1]}:{len(v)}" for k, v in glyphs.items()) + f"; backgrounds {len(bgs)}; gaps slash {np.median(gaps['slash'])} other {np.median(gaps['other'])} px")
    rng = np.random.default_rng(1)
    S, St = [], []
    for _ in range(a.synthetic):
        img, t = synth(rng, glyphs, bgs, gaps)
        if rng.random() < 0.85: img = photo_like(img, rng, strength=0.6)
        S.append(fit(img)); St.append(t)
    Image.fromarray(np.concatenate(S[:12], axis=0)).save(a.out / "synthetic_examples.png")
    cl_imgs = [np.asarray(Image.open(a.crops / f).convert("RGB")) for f in ctr.crop_file]
    Cx, Ct = [], []
    for img, t in zip(cl_imgs, ctr.text_label):
        Cx.append(fit(img)); Ct.append(t)
        for _ in range(15):
            Cx.append(fit(photo_like(img, rng, strength=0.6))); Ct.append(t)
    P_imgs = [np.asarray(Image.open(a.labels / "photo_crops" / f).convert("RGB")) for f in ptr.crop_file]
    Px, Pt = [], []
    for img, t in zip(P_imgs, ptr.text_label):
        Px.append(fit(img)); Pt.append(t)
        for _ in range(3):
            Px.append(fit(photo_like(img, rng, strength=0.3))); Pt.append(t)
    log(f"training images: synthetic {len(S)}, clean {len(Cx)}, real photo {len(Px)}")

    for name, X, Y in (("crnn clean", np.stack(S + Cx), St + Ct),
                       ("crnn photo", np.stack(S + Cx + Px), St + Ct + Pt)):
        log(f"{name}: {len(X)} training images")
        net = train(X, Y, a.epochs, log, name)
        torch.save(net.state_dict(), a.out / f"{name.replace(' ', '_')}.pt")
        evaluate(net, name)

def run_tesseract(a, test_sets, rows, log):
    import shutil
    if shutil.which("tesseract") is None and a.tesseract_csv is not None:
        T = pd.read_csv(a.tesseract_csv, keep_default_na=False)
        rows += T[T.model == "tesseract"].drop(columns=["exact", "cer"], errors="ignore").to_dict("records")
        log("tesseract not installed, loaded its saved readings"); return
    t0 = time.time()
    for k, df in test_sets.items():
        root = a.crops if k == "clean" else a.labels / "photo_crops"
        for r in df.itertuples():
            fld = r.field if k == "clean" else r.kind
            p = tesseract(np.asarray(Image.open(root / r.crop_file).convert("RGB")), fld)
            rows.append(dict(model="tesseract", split=k, crop_file=r.crop_file, game_id=r.game_id,
                             photo=getattr(r, "photo", ""), field=fld, truth=r.text_label, pred=p, conf=np.nan))
    log(f"tesseract done ({time.time() - t0:.0f}s)")

def finish(a, rows, log):
    R = pd.DataFrame(rows)
    R["exact"] = R.pred == R.truth
    R["cer"] = [cer(p, t) for p, t in zip(R.pred, R.truth)]
    R.to_csv(a.out / "number_predictions.csv", index=False)
    summ = R.groupby(["model", "split", "field"]).agg(n=("exact", "size"), exact=("exact", "mean"), cer=("cer", "mean")).reset_index()
    summ.to_csv(a.out / "number_metrics.csv", index=False)
    log(summ.to_string())

if __name__ == "__main__":
    main()
