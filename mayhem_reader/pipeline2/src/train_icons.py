"""Pipeline 2, icons: read the scoreboard icons off phone photos with ResNet18 transfer learning.

Training data   one reference per class, drawn from Riot's official art by render_refs.py,
                plus COPIES photo like copies of each (photo_augment.py). No screenshot crop
                and no photo is used for training, so no test slot can leak into training.
Validation      photo crops of games 1 to 4 (20 photos). Used to watch training and to fit
                the two temperatures of the combined model, nothing else.
Test            photo crops of games 5 to 20 (80 photos, 11,200 crops), and every clean crop.

Models
    pixels      Pipeline 1's idea in full color: nearest drawn reference by correlation
    frozen      ImageNet ResNet18 features (fixed) + multinomial logistic regression
    last block  fine tune layer4 and a new linear head
    full        fine tune every layer
Every model picks only among classes of the crop's slot type. Outputs, for later scripts:
    icon_predictions.csv   one row per crop and split, a column per model
    scores_<split>.npz     ResNet logits, pixel correlations and labels (for combine.py)
    features_test.npz      512 dim features before and after fine tuning (for PCA)
"""
from __future__ import annotations
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from photo_augment import photo_like
from resnet18_weights import imagenet_resnet18

SIZE = 64
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VAL_GAMES = {"g01", "g02", "g03", "g04"}
SLOTS = ["augment", "champion", "item", "spell"]

def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS))

def _aug_job(args):
    img, seed, n = args
    rng = np.random.default_rng(seed)
    return np.stack([photo_like(img, rng) for _ in range(n)])

def to_tensor(x: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
    return (t - MEAN) / STD

def standardize(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1).astype(np.float32)
    x = x - x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)

class Net(nn.Module):
    def __init__(self, weights: Path, n_classes: int):
        super().__init__()
        self.body = imagenet_resnet18(weights)
        self.body.fc = nn.Identity()
        self.head = nn.Linear(512, n_classes)
    def forward(self, x):
        return self.head(self.body(x))

@torch.no_grad()
def embed(body: nn.Module, X: np.ndarray, bs: int = 256) -> np.ndarray:
    body.eval()
    return np.concatenate([body(to_tensor(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])

@torch.no_grad()
def logits(net: nn.Module, X: np.ndarray, bs: int = 256) -> np.ndarray:
    net.eval()
    return np.concatenate([net(to_tensor(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])

def mask_scores(S: np.ndarray, slot_ids: np.ndarray, class_slot: np.ndarray, fill=-np.inf) -> np.ndarray:
    S = S.astype(np.float64).copy()
    S[class_slot[None, :] != slot_ids[:, None]] = fill
    return S

def train_net(net, params, Xtr, ytr, Xv, yv, sv, class_slot, epochs, lr, log, name, freeze_bn=False):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / 128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        net.train()
        if freeze_bn:   # frozen layers keep their ImageNet batchnorm statistics too
            for m in net.body.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        order = rng.permutation(len(Xtr)); tot, t0 = 0.0, time.time()
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            x = to_tensor(Xtr[b]) + 0.05 * torch.randn(len(b), 3, 1, 1) * (rng.random() < 0.5)
            loss = F.cross_entropy(net(x), torch.from_numpy(ytr[b]), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        acc = (mask_scores(logits(net, Xv), sv, class_slot).argmax(1) == yv).mean()
        log(f"  {name} epoch {ep + 1}/{epochs}  train loss {tot / len(Xtr):.3f}  val photo acc {acc:.3f}  ({time.time() - t0:.0f}s)")
    return net

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True, help="render_refs.py output")
    ap.add_argument("--labels", type=Path, required=True, help="build_labels.py output")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copies", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--load", type=Path, default=None,
                    help="skip training and load frozen_logreg.npz and the two ResNet weight files from here")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / ("eval_log.txt" if a.load else "train_log.txt"), "w")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    torch.manual_seed(0); torch.set_num_threads(2)

    R = pd.read_csv(a.refs / "references.csv")
    labels = list(R.label); lid = {l: i for i, l in enumerate(labels)}
    class_slot = R.slot_type.map(SLOTS.index).to_numpy()
    clean = pd.read_csv(a.labels / "clean_labels.csv")
    photo = pd.read_csv(a.labels / "photo_crops.csv"); photo = photo[photo.kind == "icon"]
    missing = (set(clean.label) | set(photo.label)) - set(labels)
    assert not missing, f"labels without a reference: {sorted(missing)[:10]}"

    ex = np.stack([load(a.refs / f) for f in R.file]); ex_y = np.arange(len(R))
    t0 = time.time()
    if a.load:
        Xtr, ytr = ex, ex_y
    else:
        with Pool(2) as pool:
            bank = pool.map(_aug_job, [(ex[i], 1000 + i, a.copies) for i in range(len(ex))])
        Xtr = np.concatenate([ex] + bank); ytr = np.concatenate([ex_y] + [np.full(a.copies, y) for y in ex_y])
    log(f"{len(labels)} classes, {len(Xtr)} training images drawn from Riot's art ({time.time() - t0:.0f}s)")

    def table(df, root):
        X = np.stack([load(root / f) for f in df.crop_file])
        return X, df.label.map(lid).to_numpy(), df.slot_type.map(SLOTS.index).to_numpy()
    val = photo[photo.game_id.isin(VAL_GAMES)]; test = photo[~photo.game_id.isin(VAL_GAMES)]
    sets = {"clean": (clean, *table(clean, a.crops)),
            "val": (val, *table(val, a.labels / "photo_crops")),
            "test": (test, *table(test, a.labels / "photo_crops"))}
    log(", ".join(f"{k} {len(v[0])} crops" for k, v in sets.items()))
    _, Xv, yv, sv = sets["val"]
    preds, scores = {}, {k: {} for k in sets}

    # pixels
    E = standardize(ex)
    for k, (_, X, y, s) in sets.items():
        corr = mask_scores(standardize(X) @ E.T, s, class_slot)
        scores[k]["pix_corr"] = corr.astype(np.float32); scores[k]["y"] = y; scores[k]["slot"] = s
        preds[("pixels", k)] = corr.argmax(1)
    log(f"pixels  val photo acc {(preds[('pixels', 'val')] == yv).mean():.3f}")

    # frozen ImageNet features + logistic regression
    body = imagenet_resnet18(a.weights); body.fc = nn.Identity()
    t0 = time.time()
    if a.load:
        z = np.load(a.load / "frozen_logreg.npz"); W, b, mu, sd = z["coef"], z["intercept"], z["mu"], z["sd"]
    else:
        Ftr = embed(body, Xtr); mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        clf = LogisticRegression(C=0.5, max_iter=200)
        clf.fit((Ftr - mu) / sd, ytr)
        assert (clf.classes_ == np.arange(len(labels))).all()
        W, b = clf.coef_, clf.intercept_
        np.savez_compressed(a.out / "frozen_logreg.npz", coef=W.astype(np.float32), intercept=b.astype(np.float32), mu=mu, sd=sd)
        del Ftr
    feats = {}
    for k, (_, X, y, s) in sets.items():
        Fk = embed(body, X)
        if k == "test": feats["frozen"] = Fk.astype(np.float16)
        preds[("frozen", k)] = mask_scores(((Fk - mu) / sd) @ W.T + b, s, class_slot).argmax(1)
    log(f"frozen  val photo acc {(preds[('frozen', 'val')] == yv).mean():.3f}  ({time.time() - t0:.0f}s)")

    for name, lr in (("last block", 2e-3), ("full", 1e-3)):
        torch.manual_seed(0)
        net = Net(a.weights, len(labels))
        if name == "last block":
            for n_, p in net.body.named_parameters():
                p.requires_grad = n_.startswith("layer4")
        params = [p for p in net.parameters() if p.requires_grad]
        tag = name.replace(" ", "_")
        if a.load:
            sdict = torch.load(a.load / f"resnet18_{tag}_fp16.pt")
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sdict.items()})
            log(f"{name}: loaded {a.load / f'resnet18_{tag}_fp16.pt'}")
        else:
            log(f"{name}: training {sum(p.numel() for p in params):,} of {sum(p.numel() for p in net.parameters()):,} parameters")
            train_net(net, params, Xtr, ytr, Xv, yv, sv, class_slot, a.epochs, lr, log, name, freeze_bn=(name == "last block"))
        for k, (_, X, y, s) in sets.items():
            L = logits(net, X)
            scores[k][f"logits_{tag}"] = L.astype(np.float32)
            preds[(name, k)] = mask_scores(L, s, class_slot).argmax(1)
            if k == "test" and name == "full":
                feats["full"] = embed(net.body, X).astype(np.float16)
        if not a.load:
            torch.save(net.state_dict(), a.out / f"resnet18_{tag}.pt")
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()},
                       a.out / f"resnet18_{tag}_fp16.pt")

    out = []
    for k, (df, X, y, s) in sets.items():
        d = df[[c for c in ("crop_file", "photo", "game_id", "slot_type", "label") if c in df]].copy()
        d["split"] = k
        for m in ("pixels", "frozen", "last block", "full"):
            d[m] = [labels[i] for i in preds[(m, k)]]
        out.append(d)
        np.savez_compressed(a.out / f"scores_{k}.npz", **scores[k])
    pd.concat(out).to_csv(a.out / "icon_predictions.csv", index=False)
    np.savez_compressed(a.out / "features_test.npz", **feats)
    json.dump(labels, open(a.out / "labels.json", "w"))
    log("done")

if __name__ == "__main__":
    main()
