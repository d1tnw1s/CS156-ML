"""Score the icon models: accuracy with Wilson intervals, per slot type, clean vs photo."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

MODELS = ["pixels", "frozen", "last block", "full"]

def wilson(k: int, n: int, z: float = 1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def main(res: Path):
    P = pd.read_csv(res / "icon_predictions.csv")
    rows = []
    for split in ("clean", "val", "test"):
        for slot in ["all", "champion", "spell", "augment", "item"]:
            d = P[P.split == split] if slot == "all" else P[(P.split == split) & (P.slot_type == slot)]
            for m in MODELS:
                k = int((d[m] == d.label).sum()); n = len(d); lo, hi = wilson(k, n)
                rows.append(dict(split=split, slot=slot, model=m, n=n, correct=k, acc=k / n, lo=lo, hi=hi))
    S = pd.DataFrame(rows); S.to_csv(res / "icon_metrics.csv", index=False)
    piv = S.pivot_table(index=["split", "slot"], columns="model", values="acc")[MODELS]
    print(piv.round(3).to_string())
    t = P[P.split == "test"]
    # empty slots are easy, so also report on filled slots only
    f = t[~t.label.str.endswith(":empty")]
    print("\ntest, filled slots only:", {m: round((f[m] == f.label).mean(), 3) for m in MODELS}, "n =", len(f))
    # per photo accuracy, to see whether bad photos drive the errors
    pp = t.groupby("photo").apply(lambda d: pd.Series({m: (d[m] == d.label).mean() for m in MODELS}))
    pp.to_csv(res / "icon_per_photo.csv")
    print("\nper photo accuracy (test), quantiles:\n", pp.quantile([0, 0.1, 0.5, 0.9, 1]).round(3).to_string())
    # reject option for the full model
    conf = t["full conf"].to_numpy(); ok = (t.full == t.label).to_numpy()
    out = []
    for thr in [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
        keep = conf >= thr
        out.append(dict(threshold=thr, kept=keep.mean(), acc_kept=ok[keep].mean(), flagged_wrong_share=(~ok[~keep]).mean() if (~keep).any() else np.nan))
    R = pd.DataFrame(out); R.to_csv(res / "icon_reject.csv", index=False)
    print("\nreject option (full model, test photos):\n", R.round(3).to_string())
    # do the two models make the same mistakes?
    both = pd.crosstab(t.pixels == t.label, t.full == t.label, rownames=["pixels right"], colnames=["full right"])
    print("\n", both)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
