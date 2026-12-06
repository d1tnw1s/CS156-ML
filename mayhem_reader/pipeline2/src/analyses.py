"""Every number and figure about the icon models that the report quotes.

1. Accuracy per split, slot type and model, with 95% intervals from a bootstrap over whole
   photos, plus paired differences between models and the design effect.
2. The close category test: silver, gold and prismatic versions of one augment picture.
   Tier confusion matrices for every model, and two simple classifiers (logistic regression,
   RBF kernel SVC) that see only 6 numbers per crop, the line art color and the frame color.
3. PCA of the 512 ResNet features before and after fine tuning.
4. Accuracy per photo against photo quality.
5. A check that fine tuning is not convex, on the trained network.
6. The reject option on the combined model.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
import p2math as M

MODELS = ["pipeline1", "pixels", "frozen", "last block", "full", "combined"]
NAMES = {"pipeline1": "Pipeline 1 as is", "pixels": "Pixels, drawn refs", "frozen": "Frozen ResNet18 + logistic",
         "last block": "Fine tune last block", "full": "Fine tune all layers", "combined": "Combined (Bayes)"}
TIERS = ["silver", "gold", "prismatic"]

def tier_of(lab: str) -> str:
    return "empty" if lab.endswith(":empty") else lab.split("|")[1] if "|" in lab else "?"

def load(root: Path) -> pd.DataFrame:
    P = pd.read_csv(root / "results/icons/icon_predictions.csv")
    p1 = pd.read_csv(root / "results/p1_photos/p1_photo_predictions.csv")
    P = P.merge(p1, on="crop_file", how="left")
    return P

def accuracy_tables(P: pd.DataFrame, out: Path) -> dict:
    rows, diffs = [], []
    for split in ("clean", "val", "test"):
        d0 = P[P.split == split]
        for slot in ["all", "champion", "spell", "item", "augment"]:
            d = d0 if slot == "all" else d0[d0.slot_type == slot]
            for m in MODELS:
                if d[m].isna().all(): continue
                ok = (d[m] == d.label).to_numpy()
                row = dict(split=split, slot=slot, model=m, n=len(d), acc=ok.mean())
                if split != "clean":
                    bs = M.photo_bootstrap(ok, d.photo.to_numpy(), B=2000, seed=1)
                    row.update(lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
                rows.append(row)
    S = pd.DataFrame(rows); S.to_csv(out / "icon_metrics.csv", index=False)
    t = P[P.split == "test"]
    for a, b in [("combined", "pipeline1"), ("full", "pipeline1"), ("combined", "full"), ("combined", "pixels"),
                 ("full", "pixels"), ("full", "frozen"), ("last block", "frozen")]:
        da = (t[a] == t.label).to_numpy().astype(float); db = (t[b] == t.label).to_numpy().astype(float)
        bs = M.photo_bootstrap(da - db + 1, t.photo.to_numpy(), B=2000, seed=2) - 1   # shift keeps it a mean
        diffs.append(dict(model=a, minus=b, diff=(da - db).mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    D = pd.DataFrame(diffs); D.to_csv(out / "icon_differences.csv", index=False)
    rho, deff = M.design_effect((t.full == t.label).to_numpy(), t.photo.to_numpy())
    return {"icc_full": rho, "design_effect_full": deff, "crops_per_photo": len(t) / t.photo.nunique()}

def tier_study(P: pd.DataFrame, root: Path, out: Path) -> dict:
    t = P[(P.split == "test") & (P.slot_type == "augment") & ~P.label.str.endswith(":empty")].copy()
    t["true_tier"] = t.label.map(tier_of)
    res = {"n": len(t), "true_tier_counts": t.true_tier.value_counts().to_dict(), "models": {}}
    conf = {}
    for m in MODELS:
        pt = t[m].map(tier_of)
        cm = pd.crosstab(t.true_tier, pt).reindex(index=TIERS, columns=TIERS + ["empty"], fill_value=0)
        conf[m] = cm
        same_pic = (t[m].str.split("|").str[0] == t.label.str.split("|").str[0])
        res["models"][m] = {"tier_acc": float((pt == t.true_tier).mean()),
                            "picture_right_tier_wrong": int((same_pic & (pt != t.true_tier)).sum()),
                            "said_empty": int((pt == "empty").sum())}
    # simple classifiers on 6 numbers: line art color and frame color
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from photo_augment import photo_like
    def feat(a):
        a = a.astype(np.float32); inner = a[2:-2, 2:-2].reshape(-1, 3)
        lum = inner @ np.array([0.299, 0.587, 0.114], np.float32)
        glyph = inner[lum >= np.percentile(lum, 88)].mean(0)
        ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3), a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
        return np.r_[glyph, np.median(ring, 0)] / 255
    R = pd.read_csv(root / "data/refs_drawn/references.csv")
    R = R[(R.slot_type == "augment") & ~R.label.str.endswith(":empty")]
    rng = np.random.default_rng(0); Xtr, ytr = [], []
    for r in R.itertuples():
        img = np.asarray(Image.open(root / "data/refs_drawn" / r.file).convert("RGB"))
        for j in range(8):
            Xtr.append(feat(img if j == 0 else photo_like(img, rng))); ytr.append(tier_of(r.label))
    Xtr, ytr = np.array(Xtr), np.array(ytr)
    Xte = np.array([feat(np.asarray(Image.open(root / "data/labels/photo_crops" / f).convert("RGB"))) for f in t.crop_file])
    for name, clf in (("logistic, 6 colors", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                      ("RBF SVC, 6 colors", make_pipeline(StandardScaler(), SVC(C=3.0, gamma="scale")))):
        clf.fit(Xtr, ytr); p = clf.predict(Xte)
        conf[name] = pd.crosstab(t.true_tier, pd.Series(p, index=t.index)).reindex(index=TIERS, columns=TIERS + ["empty"], fill_value=0)
        res["models"][name] = {"tier_acc": float((p == t.true_tier.to_numpy()).mean()), "said_empty": 0}
    json.dump({k: v.to_dict() for k, v in conf.items()}, open(out / "tier_confusion.json", "w"), indent=1)
    return res, conf

def pca_study(P: pd.DataFrame, root: Path, out: Path) -> dict:
    F_ = np.load(root / "results/icons/features_test.npz")
    t = P[P.split == "test"].reset_index(drop=True)
    res = {}
    for k in ("frozen", "full"):
        X = F_[k].astype(np.float32); X = X - X.mean(0)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        ev = s ** 2 / (s ** 2).sum()
        Z = X @ Vt[:2].T
        np.save(out / f"pca2_{k}.npy", Z)
        # how well do tiers separate: leave one out 1 nearest neighbour on augment crops, in 50 PCs
        a = t.slot_type.eq("augment") & ~t.label.str.endswith(":empty")
        Xa = (X @ Vt[:50].T)[a.to_numpy()]; ya = t.label[a].map(tier_of).to_numpy()
        Xa = Xa / np.linalg.norm(Xa, axis=1, keepdims=True)
        sim = Xa @ Xa.T; np.fill_diagonal(sim, -np.inf)
        nn1 = (ya[sim.argmax(1)] == ya).mean()
        res[k] = {"var_pc1": float(ev[0]), "var_pc2": float(ev[1]), "pcs_for_90pct": int(np.searchsorted(np.cumsum(ev), 0.9) + 1),
                  "tier_1nn_acc_50pcs": float(nn1)}
    return res

def quality_study(P: pd.DataFrame, root: Path, out: Path) -> dict:
    from scipy.stats import spearmanr
    al = pd.read_csv(root / "data/aligned/alignment.csv"); al["photo"] = al.photo.str.replace(".jpeg", "", regex=False)
    t = P[P.split == "test"]
    pp = t.groupby("photo").apply(lambda d: pd.Series({m: (d[m] == d.label).mean() for m in MODELS}))
    pp = pp.join(al.set_index("photo")[["warp_corr", "inliers", "scale_px_per_screen_px"]])
    pp.to_csv(out / "icon_per_photo.csv")
    return {m: {"spearman_vs_warp_corr": float(spearmanr(pp.warp_corr, pp[m]).statistic),
                "worst_photo": float(pp[m].min()), "median_photo": float(pp[m].median())} for m in MODELS}

def nonconvex_check(root: Path, weights: Path) -> dict:
    """Shuffle the 512 hidden channels inside layer4.1 (conv1's outputs, bn1, conv2's inputs).
    The network computes exactly the same function, so the loss is identical. If the loss
    were convex in the weights, every point on the straight line between the two weight
    settings would have a loss no higher than theirs. Walk the line and look."""
    from train_icons import Net, load as load_img, to_tensor
    labels = json.load(open(root / "results/icons/labels.json")); lid = {l: i for i, l in enumerate(labels)}
    net = Net(weights, len(labels))
    full = root / "results/icons/resnet18_full.pt"
    sd0 = torch.load(full if full.exists() else root / "models/resnet18_full_fp16.pt")
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd0.items()}); net.eval()
    ph = pd.read_csv(root / "data/labels/photo_crops.csv"); ph = ph[(ph.kind == "icon") & ph.game_id.isin(["g01", "g02"])].head(512)
    X = to_tensor(np.stack([load_img(root / "data/labels/photo_crops" / f) for f in ph.crop_file]))
    y = torch.tensor(ph.label.map(lid).to_numpy())
    sd = {k: v.clone() for k, v in net.state_dict().items()}
    def loss(state):
        net.load_state_dict(state)
        with torch.no_grad():
            return float(F.cross_entropy(net(X), y))
    perm = {k: v.clone() for k, v in sd.items()}
    pi = torch.randperm(512, generator=torch.Generator().manual_seed(0))
    for k in ("body.layer4.1.conv1.weight", "body.layer4.1.bn1.weight", "body.layer4.1.bn1.bias",
              "body.layer4.1.bn1.running_mean", "body.layer4.1.bn1.running_var"):
        perm[k] = perm[k][pi]
    perm["body.layer4.1.conv2.weight"] = perm["body.layer4.1.conv2.weight"][:, pi]
    path = {}
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        st = {k: (1 - t) * sd[k].float() + t * perm[k].float() if sd[k].is_floating_point() else sd[k] for k in sd}
        path[str(t)] = loss(st)
    net.load_state_dict(sd)
    return {"loss_along_line": path, "convex_bound": (path["0"] + path["1.0"]) / 2}

def reject_curve(P: pd.DataFrame, out: Path) -> pd.DataFrame:
    t = P[P.split == "test"]
    rows = []
    for m in ("full", "combined"):
        conf = t[f"{m} conf"].to_numpy(); ok = (t[m] == t.label).to_numpy()
        for thr in [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
            keep = conf >= thr
            rows.append(dict(model=m, threshold=thr, kept=keep.mean(), acc_kept=ok[keep].mean() if keep.any() else np.nan))
    R = pd.DataFrame(rows); R.to_csv(out / "icon_reject.csv", index=False)
    return R

def main(root: Path, weights: Path):
    out = root / "results/analysis"; out.mkdir(parents=True, exist_ok=True)
    P = load(root)
    summary = {"design": accuracy_tables(P, out)}
    tier, _ = tier_study(P, root, out); summary["tiers"] = tier
    summary["pca"] = pca_study(P, root, out)
    summary["quality"] = quality_study(P, root, out)
    summary["nonconvex"] = nonconvex_check(root, weights)
    reject_curve(P, out)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    S = pd.read_csv(out / "icon_metrics.csv")
    print(S[S.split == "test"].pivot_table(index="slot", columns="model", values="acc")[MODELS].round(3).to_string())
    print(pd.read_csv(out / "icon_differences.csv").round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "quality"}, indent=1, default=lambda x: round(float(x), 4)))

if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
