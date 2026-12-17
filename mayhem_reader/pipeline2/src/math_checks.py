"""Check every derivation in p2math.py against an independent computation.

Writes results/math/math_checks.json and two figures. Each check prints what it compares
and the largest difference.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import p2math as M

def ctc_checks(out: dict, figdir: Path):
    # toy example: 3 time steps, alphabet {blank, "1", "2"}, label "12"
    P = np.array([[0.2, 0.7, 0.1],
                  [0.5, 0.3, 0.2],
                  [0.1, 0.1, 0.8]])
    brute, paths = M.ctc_brute_force(P, [1, 2])
    alpha = M.ctc_alpha(np.log(P), [1, 2])
    rec = float(np.exp(np.logaddexp(alpha[-1, -1], alpha[-1, -2])))
    out["ctc_toy"] = {"probs": P.tolist(), "paths": [["".join("-12"[k] for k in p), round(v, 4)] for p, v in paths],
                      "p_brute_force": round(brute, 6), "p_forward": round(rec, 6),
                      "loss": round(-np.log(rec), 6), "alpha": np.round(np.exp(alpha), 4).tolist()}
    print(f"CTC toy: {len(paths)} paths collapse to '12', brute force p = {brute:.4f}, forward recursion p = {rec:.4f}")
    # random cases against PyTorch, loss and gradient, including a repeated character
    rng = np.random.default_rng(0); worst_l = worst_g = 0.0
    for label in ([1, 2], [3, 3], [1, 11, 2, 2], [5, 11, 1, 0 + 7, 11, 9]):
        z = rng.normal(size=(20, 13))
        zt = torch.tensor(z, requires_grad=True)
        lt = F.ctc_loss(F.log_softmax(zt, 1)[:, None], torch.tensor([label]), torch.tensor([20]),
                        torch.tensor([len(label)]), reduction="sum")
        lt.backward()
        mine_l = M.ctc_loss(z - np.logaddexp.reduce(z, axis=1, keepdims=True), label)
        mine_g = M.ctc_grad_logits(z, label)
        worst_l = max(worst_l, abs(mine_l - lt.item())); worst_g = max(worst_g, np.abs(mine_g - zt.grad.numpy()).max())
    out["ctc_vs_torch"] = {"max_loss_diff": worst_l, "max_grad_diff": float(worst_g)}
    print(f"CTC vs torch.nn.functional.ctc_loss: loss diff {worst_l:.2e}, gradient diff {worst_g:.2e}")
    # figure: the alpha trellis of the toy example
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    A = np.exp(alpha).T
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.imshow(A, cmap="Blues", vmin=0, vmax=A.max() * 1.15)
    for s in range(A.shape[0]):
        for t in range(A.shape[1]):
            ax.text(t, s, f"{A[s, t]:.3f}" if A[s, t] > 0 else "0", ha="center", va="center", fontsize=9, color="#191919")
    ax.set_yticks(range(5), ["blank", "1", "blank", "2", "blank"]); ax.set_xticks(range(3), ["t = 1", "t = 2", "t = 3"])
    ax.set_title(f"alpha for label '12', p = {rec:.4f}", fontsize=10, loc="left", color="#191919")
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.tight_layout(); fig.savefig(figdir / "ctc_alpha.png", dpi=180); plt.close(fig)

def ce_checks(out: dict):
    rng = np.random.default_rng(1)
    z = rng.normal(size=7); y = 3; eps = 1e-6
    num = np.array([(M.ce_loss(z + eps * e, y) - M.ce_loss(z - eps * e, y)) / (2 * eps) for e in np.eye(7)])
    d = float(np.abs(num - M.ce_grad(z, y)).max())
    X = rng.normal(size=(40, 4)); W = rng.normal(size=(4, 3))
    H = M.logistic_hessian(X, W); ev = np.linalg.eigvalsh(H)
    out["softmax_ce"] = {"grad_vs_finite_difference": d, "logistic_hessian_min_eig": float(ev.min()),
                         "logistic_hessian_zero_eigs": int((np.abs(ev) < 1e-10).sum())}
    print(f"softmax CE gradient p - y vs finite differences: {d:.1e}; logistic Hessian smallest eigenvalue {ev.min():.1e}")

def homography_checks(out: dict, root: Path):
    """My DLT + RANSAC against OpenCV on the SIFT matches of two photos of game 7.

    The matches (keypoint pairs only, no pixels) ship in data/homography_points.npz, so this
    runs without the private photos."""
    import cv2
    pts = np.load(root / "data/homography_points.npz")
    rows = []
    for ph in ["game_07_1", "game_07_4"]:
        src, dst = pts[ph + "_src"], pts[ph + "_dst"]; m = src
        Hcv, inl_cv = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        Hm, inl_m = M.ransac_homography(src.astype(float), dst.astype(float), 4.0, draws=2000)
        grid = np.array([[x, y] for x in range(60, 1600, 120) for y in range(330, 1180, 85)], float)
        # compare where the two homographies send screenshot points back into the photo
        diff = np.linalg.norm(M.project(np.linalg.inv(Hm), grid) - M.project(np.linalg.inv(Hcv), grid), axis=1)
        w = inl_m.mean()
        rows.append(dict(photo=ph, matches=len(m), inliers_mine=int(inl_m.sum()), inliers_opencv=int(inl_cv.sum()),
                         inlier_ratio=round(float(w), 3), draws_needed_99=round(M.ransac_draws(w), 1),
                         max_disagreement_px=round(float(diff.max()), 2)))
        print(f"homography {ph}: {len(m)} matches, my DLT+RANSAC {inl_m.sum()} inliers vs OpenCV {inl_cv.sum()}, "
              f"max disagreement {diff.max():.2f} px, inlier ratio {w:.2f} -> {M.ransac_draws(w):.1f} draws for 99%")
    out["homography"] = rows
    out["ransac_draws_at_ratio"] = {str(w): round(M.ransac_draws(w), 1) for w in (0.1, 0.2, 0.3, 0.5)}

def power_checks(out: dict, figdir: Path):
    ns = [20, 40, 60, 100, 200, 400]
    res = []
    for b in (np.log(1.5), np.log(2.0)):
        for n in ns:
            res.append(dict(odds_ratio=round(float(np.exp(b)), 1), n=n, formula=round(M.power_formula(n, b), 3),
                            sim_1_feature=round(M.power_sim(n, b, 0, sims=300), 3),
                            sim_with_10_noise=round(M.power_sim(n, b, 10, sims=300), 3)))
    R = pd.DataFrame(res); out["power"] = res
    print(R.to_string(index=False))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.3))
    for (orr, d), c in zip(R.groupby("odds_ratio"), ["#257de0", "#f47230"]):
        ax.plot(d.n, d.sim_1_feature, color=c, lw=2, marker="o", ms=5, label=f"odds ratio {orr} per SD")
        ax.plot(d.n, d.sim_with_10_noise, color=c, lw=1.2, ls="--", marker="o", ms=4, label="same, plus 10 useless features")
    ax.axvline(40, color="#9c9c9c", lw=1); ax.text(42, 0.04, "my 40 team rows", fontsize=8, color="#666666")
    ax.axhline(0.8, color="#e6e6e6", lw=1)
    ax.set_xscale("log"); ax.set_xticks(ns, [str(n) for n in ns]); ax.set_ylim(0, 1)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("team rows (two per game)"); ax.set_ylabel("power at alpha 0.05")
    ax.legend(frameon=False, fontsize=7); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Can 20 games find a real effect on winning?", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(figdir / "power.png", dpi=180); plt.close(fig)

if __name__ == "__main__":
    root = Path(sys.argv[1]); outdir = root / "results/math"; outdir.mkdir(parents=True, exist_ok=True)
    figdir = root / "figures"; figdir.mkdir(exist_ok=True)
    out = {}
    ctc_checks(out, figdir); ce_checks(out); homography_checks(out, root); power_checks(out, figdir)
    json.dump(out, open(outdir / "math_checks.json", "w"), indent=1, default=float)
