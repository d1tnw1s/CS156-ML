"""Figures for the Pipeline 2 report and notebook. Run after analyses.py and score_numbers.py.

Colors are categorical slots 1 to 6 of the validated reference palette, assigned to models in
a fixed order, so a model keeps its color in every figure. Bars carry direct value labels,
because some slots sit below 3:1 contrast on white.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MODELS = ["pipeline1", "pixels", "frozen", "last block", "full", "combined"]
NAMES = ["Pipeline 1 as is", "Pixels vs drawn refs", "Frozen ResNet18 + logistic",
         "Fine tune last block", "Fine tune all layers", "Combined (Bayes)"]
COLOR = dict(zip(MODELS, SERIES))
TIER_COLORS = {"silver": SERIES[0], "gold": SERIES[1], "prismatic": SERIES[2]}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True})
pct = matplotlib.ticker.PercentFormatter(1.0, decimals=0)

def grouped(ax, groups, series, vals, los, his, colors, ylim, label_fs=6.3):
    n = len(series); w = 0.84 / n; x = np.arange(len(groups))
    for i, (s, c) in enumerate(zip(series, colors)):
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, vals[i], w * 0.9, color=c, label=s, zorder=2)
        if los is not None:
            ax.errorbar(xs, vals[i], yerr=[np.array(vals[i]) - los[i], np.array(his[i]) - vals[i]], fmt="none",
                        ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
        for xi, vi, hi in zip(xs, vals[i], his[i] if his is not None else vals[i]):
            ax.text(xi, max(vi, hi) + 0.008, f"{vi:.0%}", ha="center", va="bottom", fontsize=label_fs, color=INK)
    ax.set_xticks(x, groups); ax.set_ylim(*ylim); ax.yaxis.set_major_formatter(pct)

def icon_accuracy(root, out):
    S = pd.read_csv(root / "results/analysis/icon_metrics.csv"); S = S[S.split == "test"]
    slots = ["champion", "spell", "item", "augment", "all"]
    get = lambda m, sl, c: S[(S.model == m) & (S.slot == sl)][c].iat[0]
    vals = [[get(m, sl, "acc") for sl in slots] for m in MODELS]
    los = [[get(m, sl, "lo") for sl in slots] for m in MODELS]
    his = [[get(m, sl, "hi") for sl in slots] for m in MODELS]
    lo = max(0.0, np.floor(min(min(l) for l in los) * 10) / 10 - 0.05)
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    grouped(ax, [s if s != "all" else "all slots" for s in slots], NAMES, vals, los, his, SERIES, (lo, 1.06))
    ax.set_ylabel("top 1 accuracy")
    ax.set_title("Icons on phone photos of games 5 to 20 (11,200 crops), 95% intervals from resampling whole photos",
                 color=INK, loc="left", fontsize=10, pad=34)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=6, handlelength=1.1, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(out / "icon_accuracy.png", dpi=180); plt.close(fig)

def tier_confusion(root, out):
    C = json.load(open(root / "results/analysis/tier_confusion.json"))
    keys = ["pipeline1", "pixels", "frozen", "full", "combined", "logistic, 6 colors", "RBF SVC, 6 colors"]
    titles = ["Pipeline 1 as is", "Pixels vs drawn refs", "Frozen + logistic", "Fine tune all", "Combined",
              "Logistic, 6 colors", "RBF SVC, 6 colors"]
    tiers = ["silver", "gold", "prismatic"]; cols = tiers + ["empty"]
    fig, axes = plt.subplots(1, len(keys), figsize=(15.5, 2.55), layout="constrained")
    for ax, k, t in zip(axes, keys, titles):
        M = np.array([[C[k].get(c, {}).get(r, 0) for c in cols] for r in tiers], float)
        R = M / M.sum(1, keepdims=True)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(4):
                ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=7.5,
                        color="white" if R[i, j] > 0.6 else INK)
        acc = np.trace(M[:, :3]) / M.sum()
        ax.set_title(f"{t}\ntier right {acc:.1%}", fontsize=8.5, color=INK)
        ax.set_xticks(range(4), ["S", "G", "P", "empty"], fontsize=7.5); ax.set_yticks(range(3), ["S", "G", "P"], fontsize=7.5)
        ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
    axes[0].set_ylabel("true tier"); fig.supxlabel("predicted tier (S silver, G gold, P prismatic)", fontsize=9, color=INK2)
    fig.savefig(out / "tier_confusion.png", dpi=180); plt.close(fig)

def pca(root, out):
    P = pd.read_csv(root / "results/icons/icon_predictions.csv"); t = P[P.split == "test"].reset_index(drop=True)
    summ = json.load(open(root / "results/analysis/summary.json"))["pca"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8))
    slot_col = {"champion": SERIES[0], "spell": SERIES[1], "item": SERIES[2], "augment": SERIES[3]}
    for j, k in enumerate(("frozen", "full")):
        Z = np.load(root / f"results/analysis/pca2_{k}.npy")
        ax = axes[0, j]
        for s, c in slot_col.items():
            m = (t.slot_type == s).to_numpy() & ~t.label.str.endswith(":empty").to_numpy()
            ax.scatter(Z[m, 0], Z[m, 1], s=3, color=c, alpha=0.5, label=s, linewidths=0)
        ax.set_title(f"{'ImageNet features (frozen)' if k == 'frozen' else 'After fine tuning'}, all filled slots\n"
                     f"PC1 {summ[k]['var_pc1']:.0%}, PC2 {summ[k]['var_pc2']:.0%} of variance", fontsize=9, loc="left", color=INK)
        ax = axes[1, j]
        a = (t.slot_type == "augment").to_numpy() & ~t.label.str.endswith(":empty").to_numpy()
        tier = t.label.str.split("|").str[1]
        Za = Z[a]; Za = Za - Za.mean(0)
        for s, c in TIER_COLORS.items():
            m = (tier[a] == s).to_numpy()
            ax.scatter(Za[m, 0], Za[m, 1], s=4, color=c, alpha=0.6, label=s, linewidths=0)
        ax.set_title(f"Augments only, by tier\n1 nearest neighbour tier accuracy in 50 PCs: {summ[k]['tier_1nn_acc_50pcs']:.1%}",
                     fontsize=9, loc="left", color=INK)
    for ax in axes.ravel():
        ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    axes[0, 0].legend(frameon=False, fontsize=8, markerscale=3, loc="best")
    axes[1, 0].legend(frameon=False, fontsize=8, markerscale=3, loc="best")
    fig.tight_layout(); fig.savefig(out / "pca.png", dpi=180); plt.close(fig)

def quality(root, out):
    pp = pd.read_csv(root / "results/analysis/icon_per_photo.csv")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for m in ("pipeline1", "full", "combined"):
        ax.scatter(pp.warp_corr, pp[m], s=16, color=COLOR[m], label=NAMES[MODELS.index(m)], zorder=3, linewidths=0)
        b = np.polyfit(pp.warp_corr, pp[m], 1); xs = np.linspace(pp.warp_corr.min(), pp.warp_corr.max(), 20)
        ax.plot(xs, np.polyval(b, xs), color=COLOR[m], lw=1.5)
    ax.set_xlabel("photo quality: correlation of the aligned photo with its screenshot")
    ax.set_ylabel("icon accuracy on that photo"); ax.yaxis.set_major_formatter(pct)
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="x", color=GRID)
    ax.set_title("Each dot is one test photo", fontsize=10, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(out / "quality.png", dpi=180); plt.close(fig)

def reject(root, out):
    R = pd.read_csv(root / "results/analysis/icon_reject.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    for m in ("full", "combined"):
        d = R[R.model == m]
        ax.plot(d.kept, d.acc_kept, color=COLOR[m], lw=2, marker="o", ms=5, label=NAMES[MODELS.index(m)], zorder=3)
        for r in d.itertuples():
            if m == "combined":
                ax.annotate(f"{r.threshold:g}", (r.kept, r.acc_kept), textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK2)
    ax.set_xlabel("share of photo crops the model answers"); ax.set_ylabel("accuracy on those")
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.grid(axis="x", color=GRID); ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Flag crops below a confidence for a hand check", fontsize=10, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(out / "reject.png", dpi=180); plt.close(fig)

def numbers(root, out):
    S = pd.read_csv(root / "results/numbers/number_metrics_ci.csv")
    models = ["tesseract", "crnn clean", "crnn photo"]
    names = ["Tesseract (off the shelf)", "CRNN, synthetic + clean", "CRNN, plus real photos of games 1 to 12"]
    g = ["kda", "gold"]
    get = lambda m, f, c: S[(S.model == m) & (S.field == f)][c].iat[0]
    vals = [[get(m, f, "exact") for f in g] for m in models]
    los = [[get(m, f, "lo") for f in g] for m in models]; his = [[get(m, f, "hi") for f in g] for m in models]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    grouped(ax, ["KDA", "gold"], names, vals, los, his, SERIES[:3], (0, 1.12), label_fs=7.5)
    ax.set_ylabel("exact match"); ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    ax.set_title("Numbers on phone photos of games 13 to 20 (800 crops)", fontsize=10, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(out / "number_accuracy.png", dpi=180); plt.close(fig)

def ctc_columns(root, out):
    import torch, torch.nn.functional as F
    sys.path.insert(0, str(Path(__file__).parent))
    from train_crnn import CRNN, fit, tens, CHARS
    net = CRNN(); net.load_state_dict(torch.load(root / "models/crnn_photo.pt")); net.eval()
    R = pd.read_csv(root / "results/numbers/number_predictions.csv", keep_default_na=False)
    r = R[(R.model == "crnn photo") & (R.split == "photo") & (R.field == "kda")].iloc[7]
    img = fit(np.asarray(Image.open(root / "data/labels/photo_crops" / r.crop_file).convert("RGB")))
    with torch.no_grad():
        p = F.softmax(net(tens(img[None])), 2)[0].numpy()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 3.6), gridspec_kw=dict(height_ratios=[1, 2.2]), sharex=True)
    axes[0].imshow(img, extent=[0, p.shape[0], 0, 1], aspect="auto"); axes[0].axis("off")
    axes[0].set_title(f"A photo crop, truth {r.truth}, read as {r.pred}", fontsize=9.5, loc="left", color=INK)
    axes[1].imshow(p.T, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=[0, p.shape[0], len(CHARS) + 0.5, -0.5])
    axes[1].set_yticks(range(len(CHARS) + 1), ["blank"] + list(CHARS), fontsize=7)
    axes[1].set_xlabel("feature column (one per 4 pixels of width)"); axes[1].grid(False)
    fig.tight_layout(); fig.savefig(out / "ctc_columns.png", dpi=180); plt.close(fig)

def domain_gap(root, out):
    """Riot's art, the drawn reference, the clean crop and the photo crop for a few slots."""
    L = pd.read_csv(root / "data/labels/clean_labels.csv"); R = pd.read_csv(root / "data/refs_drawn/references.csv").set_index("label")
    ph = pd.read_csv(root / "data/labels/photo_crops.csv"); ph = ph[ph.kind == "icon"]
    picks = []
    for st in ("champion", "spell", "item"):
        picks.append(L[(L.slot_type == st) & (L.is_empty == 0) & (L.game_id == "g09")].iloc[1])
    for tier in ("silver", "gold", "prismatic"):
        picks.append(L[(L.slot_type == "augment") & L.label.str.endswith("|" + tier) & (L.game_id >= "g08")].iloc[0])
    fig, axes = plt.subplots(3, len(picks), figsize=(len(picks) * 1.25, 4.0))
    for j, r in enumerate(picks):
        phf = ph[(ph.clean_file == r.crop_file)].crop_file.iloc[2]
        imgs = [Image.open(root / "data/refs_drawn" / R.loc[r.label, "file"]), Image.open(root / "data/crops" / r.crop_file),
                Image.open(root / "data/labels/photo_crops" / phf)]
        for i, im in enumerate(imgs):
            axes[i, j].imshow(im.convert("RGB")); axes[i, j].axis("off")
        axes[0, j].set_title(r.slot_type if r.slot_type != "augment" else r.label.split("|")[1], fontsize=8, color=INK2)
    for i, s in enumerate(["drawn from\nRiot's art", "clean\nscreenshot", "phone\nphoto"]):
        axes[i, 0].text(-0.12, 0.5, s, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8, color=INK2)
    fig.tight_layout(); fig.savefig(out / "domain_gap.png", dpi=180); plt.close(fig)

def mistakes(root, out, n=12):
    P = pd.read_csv(root / "results/icons/icon_predictions.csv"); t = P[(P.split == "test") & (P.combined != P.label)]
    t = t[~t.label.str.endswith(":empty")].sample(n=min(n, len(t)), random_state=0)
    R = pd.read_csv(root / "data/refs_drawn/references.csv").set_index("label")
    fig, axes = plt.subplots(3, n, figsize=(n * 0.95, 3.2))
    for j, r in enumerate(t.itertuples()):
        imgs = [Image.open(root / "data/labels/photo_crops" / r.crop_file), Image.open(root / "data/refs_drawn" / R.loc[r.label, "file"]),
                Image.open(root / "data/refs_drawn" / R.loc[r.combined, "file"])]
        for i, im in enumerate(imgs):
            axes[i, j].imshow(im.convert("RGB")); axes[i, j].axis("off")
    for i, s in enumerate(["photo", "truth", "model said"]):
        axes[i, 0].text(-0.15, 0.5, s, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8, color=INK2)
    fig.tight_layout(); fig.savefig(out / "mistakes.png", dpi=180); plt.close(fig)

def augment_demo(root, out):
    from photo_augment import photo_like
    R = pd.read_csv(root / "data/refs_drawn/references.csv")
    rows = [R[R.slot_type == s].iloc[i] for s, i in (("champion", 40), ("item", 60), ("augment", 30))]
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(3, 7, figsize=(7.5, 3.4))
    for i, r in enumerate(rows):
        img = np.asarray(Image.open(root / "data/refs_drawn" / r.file).convert("RGB"))
        for j in range(7):
            axes[i, j].imshow(img if j == 0 else photo_like(img, rng)); axes[i, j].axis("off")
    axes[0, 0].set_title("drawn", fontsize=8, color=INK2); axes[0, 3].set_title("photo like copies", fontsize=8, color=INK2)
    fig.tight_layout(); fig.savefig(out / "augment_demo.png", dpi=180); plt.close(fig)

if __name__ == "__main__":
    root = Path(sys.argv[1]); out = root / "figures"; out.mkdir(exist_ok=True)
    for f in (icon_accuracy, tier_confusion, pca, quality, reject, numbers, ctc_columns, domain_gap, mistakes, augment_demo):
        try:
            f(root, out)
        except FileNotFoundError as e:
            print(f"skipped {f.__name__}: {e}")
