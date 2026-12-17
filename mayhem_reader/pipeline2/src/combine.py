"""Combine Pipeline 1's idea (pixel correlation) with the fine tuned ResNet18, by Bayes rule.

The pixel model as a probability
    A standardized crop x lies on the unit sphere. Give each class c a von Mises Fisher
    likelihood p(x | c) = C_d(kappa) exp(kappa mu_c^T x), where mu_c is the class's drawn
    reference and every class shares kappa. With a uniform prior the normalizer cancels and
    p(c | x) = softmax_c(kappa * corr(x, mu_c)). kappa is fit by maximum likelihood on the
    validation photos (p2math.vmf_kappa_mle), a concave one dimensional problem.

The ResNet as a probability
    softmax(logits / T). T is fit the same way on validation photos (temperature scaling).
    Training on drawn icons leaves the network overconfident on real photos.

Combining
    If the two views are conditionally independent given the class,
        p(c | x_pix, x_net) is proportional to p(c | x_pix) p(c | x_net) / p(c),
    so with a uniform prior the combined score is log p_pix + log p_net. Nothing is tuned on
    the test games. The script also prints a grid of fixed weights, on validation and test,
    to show where the Bayes weight lands.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from p2math import vmf_kappa_mle

def log_softmax_masked(S: np.ndarray) -> np.ndarray:
    m = np.max(np.where(np.isfinite(S), S, -1e300), axis=1, keepdims=True)
    z = np.where(np.isfinite(S), S - m, -np.inf)
    return z - np.log(np.exp(z).sum(1, keepdims=True))

def nll(logp, y):
    return float(-logp[np.arange(len(y)), y].mean())

def ece(conf, ok, bins=15):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)

def main(res: Path):
    labels = json.load(open(res / "labels.json"))
    S = {k: dict(np.load(res / f"scores_{k}.npz")) for k in ("clean", "val", "test")}
    for k in S:
        S[k]["net"] = S[k]["logits_full"].astype(np.float64)
        S[k]["net"][~np.isfinite(S[k]["pix_corr"])] = -np.inf        # same slot mask as pixels
    v = S["val"]
    kappa = vmf_kappa_mle(v["pix_corr"].astype(np.float64), v["y"], lo=1.0, hi=2000.0)
    inv_t = vmf_kappa_mle(v["net"], v["y"], lo=0.01, hi=100.0)
    out = {"kappa_pixels": kappa, "temperature_resnet": 1 / inv_t}
    print(f"vMF kappa (pixels) = {kappa:.2f}, ResNet temperature T = {1 / inv_t:.3f}  (both fit on games 1 to 4)")
    rows = []
    for k, s in S.items():
        lp_pix = log_softmax_masked(kappa * s["pix_corr"].astype(np.float64))
        lp_net = log_softmax_masked(s["net"] * inv_t)
        lp_raw = log_softmax_masked(s["net"])
        comb = lp_pix + lp_net
        s["comb"] = comb; s["lp_net"] = lp_net; s["lp_pix"] = lp_pix
        y = s["y"]
        for name, lp in (("pixels (vMF)", lp_pix), ("ResNet raw", lp_raw), ("ResNet T-scaled", lp_net),
                         ("combined", log_softmax_masked(comb))):
            conf = np.exp(lp.max(1)); ok = lp.argmax(1) == y
            rows.append(dict(split=k, model=name, acc=ok.mean(), nll=nll(lp, y), ece=ece(conf, ok)))
    C = pd.DataFrame(rows); C.to_csv(res / "combine_calibration.csv", index=False)
    print(C.round(4).to_string(index=False))
    # transparency: fixed weights w on the pixel term, log p_net(raw logits) + w * corr / 0.05
    grid = []
    for w in (0, 0.25, 0.5, 1, 2, 4, 8, 16):
        row = {"w": w}
        for k in ("val", "test"):
            sc = S[k]["net"] + w * np.where(np.isfinite(S[k]["pix_corr"]), S[k]["pix_corr"], -1e3) / 0.05
            row[k] = float((sc.argmax(1) == S[k]["y"]).mean())
        grid.append(row)
    G = pd.DataFrame(grid); G.to_csv(res / "combine_grid.csv", index=False); print(G.round(4).to_string(index=False))
    # the Bayes combination in the same units: log p_net + kappa corr, net scaled by 1/T
    out["equivalent_w"] = float(kappa * 0.05 / inv_t)
    print(f"Bayes weight in the grid's units: w = kappa * 0.05 * T = {out['equivalent_w']:.2f}")
    P = pd.read_csv(res / "icon_predictions.csv")
    for k, s in S.items():
        m = P.split == k
        P.loc[m, "combined"] = [labels[i] for i in s["comb"].argmax(1)]
        P.loc[m, "combined conf"] = np.exp(log_softmax_masked(s["comb"]).max(1))
        P.loc[m, "full conf"] = np.exp(s["lp_net"].max(1))
    P.to_csv(res / "icon_predictions.csv", index=False)
    json.dump(out, open(res / "combine.json", "w"), indent=1)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
