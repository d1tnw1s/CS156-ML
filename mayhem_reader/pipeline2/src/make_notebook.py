"""Write notebooks/pipeline2.ipynb, the run notebook for Pipeline 2."""
import sys
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Mayhem Reader, pipeline 2: reading the scoreboard off phone photos

Pipeline 1 read clean screenshots perfectly by drawing Riot's icons the way the client draws them and matching pixels. Its feedback asked for three things. A CNN or other vision model, messier and more natural images, and real depth on the OCR's loss function. Pipeline 2 does all three on **20 new games**, each with one clean screenshot and **5 phone photos** of the same screen.

| Part | Status | Where |
|---|---|---|
| Scoreboard cropper, icon matcher, empty slot and tint rules | **Reused from Pipeline 1**, unchanged | `../src/crop_scoreboard.py`, `../src/match.py` |
| Labels for clean crops | **Reused**: Pipeline 1's matcher, 100% on clean screenshots in assignment 1 | section 2 |
| Phone photos, SIFT + homography alignment, label transfer | **New** | section 1 |
| Number labels checked by team totals | **New** | section 2 |
| Full color references drawn from Riot's art | **New**, extends Pipeline 1's renderer | section 4 |
| Pipeline 1 run on photos as the baseline | **Reused code, new data** | section 5 |
| ResNet18 transfer learning, three depths (unit 2, CNNs and transfer learning) | **New** | section 6 |
| Bayes combination of pixels and ResNet (von Mises Fisher) | **New** | section 6 |
| Tier study with logistic regression and an RBF kernel SVC (unit 2, kernels and SVMs) | **New** | section 7 |
| PCA of the network's features (unit 2, PCA) | **New** | section 7 |
| CRNN with CTC loss for KDA and gold, against Tesseract | **New** | section 8 |
| Six derivations, each checked in code | **New** | section 3 |

The notebook runs from `data/` (crops and labels with no player names) and the trained weights in `models/`. Set `TRAIN = True` to retrain every model, which takes about an hour on a laptop CPU.
""")
code(r"""
import json, platform, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display

TRAIN = False
ROOT = Path("..").resolve()          # pipeline2/
P1 = ROOT.parent                     # mayhem_reader/, Pipeline 1
REFS = ROOT / "data/refs" if (ROOT / "data/refs/manifest.csv").exists() else P1 / "sample/refs"
WEIGHTS = ROOT / "models/resnet18-v1-7.onnx"
sys.path.insert(0, str(ROOT / "src"))
pd.set_option("display.precision", 4)

def run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "src" / script), *map(str, args)], cwd=ROOT / "src",
                       capture_output=True, text=True)
    print(r.stdout[-6000:]); print(r.stderr[-3000:] if r.returncode else "", end="")
    r.check_returncode()

if not WEIGHTS.exists():   # ImageNet ResNet18 from the ONNX model zoo, 46 MB
    import urllib.request
    urllib.request.urlretrieve("https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
                               "classification/resnet/model/resnet18-v1-7.onnx", WEIGHTS)
import torch, sklearn, cv2
print(platform.python_version(), "torch", torch.__version__, "sklearn", sklearn.__version__, "opencv", cv2.__version__)
print("reference icons:", REFS, json.loads((REFS / "meta.json").read_text())["downloaded_at"])
""")

md(r"""
## 1. Data
**New.** 20 games. For each, one laptop screenshot of the 점수판 (scoreboard) tab and 5 phone photos of the monitor showing the same screen, at different angles, distances and light. Pipeline 1's cropper (**reused**) cut every clean screenshot into 140 icon slots plus KDA and gold.

Each photo is lined up with its screenshot (`src/align_photos.py`). SIFT keypoints in both images are matched with Lowe's ratio test, and RANSAC fits a homography $H$. A monitor is a flat rectangle, so one $3\times3$ matrix maps any photo of it onto the screenshot. Warped by $H$, the photo lands in the screenshot's frame, so Pipeline 1's crop boxes cut the same slots out of it, and **every photo crop inherits the label of its clean twin**. No photo was labeled by hand.

Each photo was also matched against all 20 screenshots. If my file order were wrong, another game would win.
""")
code(r"""
al = pd.read_csv(ROOT / "data/aligned/alignment.csv")
print(f"{len(al)} photos, own game has the most inliers in {(al.best_game == al.game_id).sum()} of {len(al)}")
print(f"inliers: median {al.inliers.median():.0f}, min {al.inliers.min()}; own game over runner up: min {(al.best_inliers / al.runner_up_inliers).min():.1f}x")
al.describe().loc[["mean", "min", "50%", "max"], ["inliers", "runner_up_inliers", "warp_corr"]]
""")

md(r"""
## 2. Labels
**Icons, reused.** Pipeline 1's rendered matcher names every filled clean crop. It scored 100% on 1,270 clean crops in assignment 1, so its answer is the label. Augments add a tier (silver, gold, prismatic) from the line art color, with Pipeline 1's `glyph_tint` rule, because the same picture in another tier is another augment. Empty slots come from Pipeline 1's pixel spread rule.

**Numbers, new.** Tesseract reads KDA and gold off the clean screenshots. A reading only becomes a label because the scoreboard checks itself. The 5 players' kills, deaths and assists add up to the team line, and their gold adds up to the team gold.
""")
code(r"""
tc = pd.read_csv(ROOT / "data/labels/team_checks.csv")
print(f"team KDA lines that add up: {tc.kda_ok.sum()} of {len(tc)}, team gold totals that add up: {tc.gold_ok.sum()} of {len(tc)}")
display(pd.read_csv(ROOT / "data/labels/manual_fixes.csv"))
cl = pd.read_csv(ROOT / "data/labels/clean_labels.csv")
cl.assign(filled=cl.is_empty == 0).groupby("slot_type").agg(crops=("label", "size"), filled=("filled", "sum"), classes=("label", "nunique"))
""")

md(r"""
## 3. The math, checked
Every derivation here has a function in `src/p2math.py` and a check against an independent computation.

### 3.1 CTC, the loss behind the OCR
The number reader outputs, for each of $T$ feature columns, a softmax $y_t(k)$ over 12 characters plus a blank. A path $\pi \in \{0,\dots,12\}^T$ maps to a string by $\mathcal{B}$, which merges repeats and then drops blanks, so $\mathcal{B}(\texttt{-11-2}) = \texttt{12}$. CTC (Graves et al. 2006) scores a label $l$ by every path that collapses to it,
$$p(l \mid x) = \sum_{\pi:\,\mathcal{B}(\pi) = l} \prod_{t=1}^T y_t(\pi_t), \qquad \mathcal{L} = -\ln p(l \mid x).$$
There are $K^T$ paths, so the sum runs as dynamic programming over $l' = (\text{blank}, l_1, \text{blank}, l_2, \dots, \text{blank})$, of length $2L+1$. The forward variable $\alpha_t(s)$, the probability of all path prefixes up to $t$ that end on $l'_s$, obeys
$$\alpha_t(s) = \big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + [\,l'_s \ne \text{blank},\ l'_s \ne l'_{s-2}\,]\,\alpha_{t-1}(s-2)\big)\, y_t(l'_s),$$
with $p(l\mid x) = \alpha_T(2L+1) + \alpha_T(2L)$. The skip over $s-2$ is forbidden between two copies of one character, which is why "11" needs a blank in between. With the backward variable $\beta_t(s)$ defined the same way from the end, and $\alpha_t(s)\beta_t(s)$ counting $y_t(l'_s)$ twice, the gradient with respect to the logits $u_t(k)$ is
$$\frac{\partial \mathcal{L}}{\partial u_t(k)} = y_t(k) - \frac{1}{p(l\mid x)\, y_t(k)} \sum_{s:\, l'_s = k} \alpha_t(s)\,\beta_t(s).$$
That's "predicted minus the posterior share of paths through $k$ at time $t$", the CTC version of $p - y$.
""")
code(r"""
run("math_checks.py", ROOT)
mc = json.load(open(ROOT / "results/math/math_checks.json"))
print(pd.DataFrame(mc["ctc_toy"]["paths"], columns=["path", "probability"]).to_string(index=False))
display(Image(ROOT / "figures/ctc_alpha.png", width=380))
""")

md(r"""
### 3.2 Softmax cross entropy, and why fine tuning isn't convex
For logits $z$ and true class $y$, $\mathcal{L} = -z_y + \log\sum_j e^{z_j}$, so $\partial \mathcal{L}/\partial z_j = p_j - [j = y]$, the vector $p - e_y$. With frozen features $f(x)$ and $z = W^\top f$, the chain rule gives $\nabla_W \mathcal{L} = f\,(p - e_y)^\top$, and the Hessian in $\mathrm{vec}(W)$ is
$$H = \frac{1}{n}\sum_i \big(\mathrm{diag}(p_i) - p_i p_i^\top\big) \otimes f_i f_i^\top.$$
Both factors are positive semidefinite (the first is a covariance matrix of a one hot draw), and so is their Kronecker product. So **frozen features plus logistic regression is a convex problem** with one optimum. Fine tuning is not convex. Swapping two channels inside a block leaves the network's function and loss unchanged, but the midpoint of the two weight settings is a different network. If the loss were convex the midpoint could not be worse. Section 7 checks this on the trained network.

### 3.3 A probability for Pipeline 1's correlation (von Mises Fisher)
A standardized crop $\tilde x$ has length 1, so it lives on a sphere. Give class $c$ a von Mises Fisher likelihood $p(\tilde x \mid c) = C_d(\kappa)\exp(\kappa\,\mu_c^\top \tilde x)$, with $\mu_c$ the class's standardized drawn reference and one $\kappa$ for every class. With a uniform prior $C_d(\kappa)$ cancels,
$$p(c \mid \tilde x) = \frac{\exp(\kappa\,\rho_c)}{\sum_{c'} \exp(\kappa\,\rho_{c'})}, \qquad \rho_c = \mu_c^\top \tilde x,$$
which is Pipeline 1's correlation turned into a softmax. The log likelihood $\ell(\kappa) = \sum_i \big(\kappa\rho_{i,y_i} - \log\sum_c e^{\kappa\rho_{i,c}}\big)$ has $\ell'(\kappa) = \sum_i (\rho_{i,y_i} - \mathbb{E}_{p}[\rho_{i,c}])$ and $\ell''(\kappa) = -\sum_i \mathrm{Var}_p[\rho_{i,c}] \le 0$, so it's concave and the maximum is where the observed correlation with the true class equals its expectation under the model. If the pixel view and the network's view are independent given the class, Bayes rule gives
$$p(c \mid \text{pixels}, \text{net}) \propto \frac{p(c \mid \text{pixels})\,p(c \mid \text{net})}{p(c)},$$
so the combined score is $\log p_{\text{pix}} + \log p_{\text{net}}$, with no weight to tune. The network's probabilities get their own temperature $T$, fit the same way.

### 3.4 Homography by the direct linear transform
A point $(x, y)$ in the photo maps to $(u, v)$ in the screenshot by $\lambda (u, v, 1)^\top = H (x, y, 1)^\top$. Eliminating $\lambda$ gives two equations linear in the 9 entries $h$ of $H$,
$$\begin{pmatrix} -x & -y & -1 & 0 & 0 & 0 & ux & uy & u \\ 0 & 0 & 0 & -x & -y & -1 & vx & vy & v \end{pmatrix} h = 0.$$
Stacking $n \ge 4$ matches gives $Ah = 0$. With $\lVert h\rVert = 1$, $\lVert Ah\rVert^2 = h^\top A^\top A h$ is smallest at the eigenvector of $A^\top A$ with the smallest eigenvalue, which is the last right singular vector of $A$. Hartley's normalization (centroid to 0, mean distance $\sqrt2$) keeps $A$ well conditioned. RANSAC fits $H$ to random sets of 4 matches. If a share $w$ of the matches are right, one draw is all right with probability $w^4$, so $N = \log(1 - 0.99)/\log(1 - w^4)$ draws find a clean set with 99% probability.
""")
code(r"""
display(pd.DataFrame(mc["homography"]))
print("RANSAC draws needed for 99% at inlier ratio w:", mc["ransac_draws_at_ratio"])
print("CTC against PyTorch:", mc["ctc_vs_torch"], "| softmax CE:", mc["softmax_ce"])
""")

md(r"""
### 3.5 Error bars that respect the photos
The 11,200 test crops come from 80 photos, and blur or glare hits a whole photo at once, so crops from one photo aren't independent. If crops in a photo correlate at $\rho$, the variance of the mean grows by the design effect $1 + (m-1)\rho$ with $m$ crops per photo. Every interval here comes from a bootstrap that resamples whole photos, so it carries that correlation automatically.

### 3.6 Can 20 games predict a win?
My professor suggested predicting the winning team from the icons. For one standardized predictor, the Fisher information of the logistic coefficient at $\beta \approx 0$ is $n\,p(1-p)$, so the Wald test has power $\Phi\big(|\beta|\sqrt{n p (1-p)} - z_{0.975}\big)$. Simulations add useless features, as champion and item dummies would.
""")
code(r"""
display(pd.DataFrame(mc["power"]))
display(Image(ROOT / "figures/power.png", width=420))
""")

md(r"""
## 4. References drawn from Riot's art (new, extends Pipeline 1)
Pipeline 1 compared crops with icons inside a circle or an inset, and augments in gray. A CNN sees whole crops in color, so its references must look like whole crops. `src/render_refs.py` draws every official icon at Pipeline 1's calibrated size, pastes it into the ring, border or frame the client draws, and for augments multiplies the gray line art by the tier color. Those rings, borders, frames and tier colors are medians over the clean screenshots of games 1 to 4 only, pooled across all icons. They say how the client draws a slot, not which icon sits in it, so no test label leaks into training. Every class gets exactly one reference, and every augment picture gets one per tier.
""")
code(r"""
run("render_refs.py", "--crops", ROOT / "data/crops", "--preds", ROOT / "data/predictions", "--refs", REFS, "--out", ROOT / "data/refs_drawn")
""")

md(r"""
## 5. Baseline: Pipeline 1, unchanged, on the photos
Pipeline 1's own rules decide which photo slots are empty and which frame color an augment has, and its rendered matcher names the rest. It calibrates its drawing size on the photo crops without labels, as it did on screenshots.
""")
code(r"""
run("p1_on_photos.py", "--p1", P1, "--refs", REFS, "--pool", REFS / "mayhem_pool.csv" if (REFS / "mayhem_pool.csv").exists() else P1 / "sample/refs/mayhem_pool.csv",
    "--labels", ROOT / "data/labels", "--clean-preds", ROOT / "data/predictions", "--out", ROOT / "results/p1_photos")
""")

md(r"""
## 6. Transfer learning (new)
Each class has one drawn reference. `src/photo_augment.py` turns each into 16 photo like copies: perspective, a small shift, resolution loss, blur, exposure, white balance, glare, moiré, noise and JPEG. Training only ever sees these. ImageNet ResNet18 weights come from the ONNX model zoo, mapped onto torchvision's ResNet18 and checked against ONNX Runtime (`src/resnet18_weights.py`).

Four models, from least to most learned. **Pixels**, Pipeline 1's correlation against the drawn references. **Frozen**, ImageNet features with multinomial logistic regression (convex, section 3.2). **Last block**, fine tune `layer4` and a new head. **Full**, fine tune every layer. Photos of games 1 to 4 are validation and are used only to watch training and to fit $\kappa$ and $T$. Photos of games 5 to 20 are the test set.
""")
code(r"""
icon_args = ["--refs", ROOT / "data/refs_drawn", "--labels", ROOT / "data/labels", "--crops", ROOT / "data/crops",
             "--weights", WEIGHTS, "--out", ROOT / "results/icons"]
run("train_icons.py", *icon_args, *([] if TRAIN else ["--load", ROOT / "models"]))
run("combine.py", ROOT / "results/icons")
""")

md(r"""
## 7. Results for icons
Accuracy per slot type, with 95% intervals from resampling whole photos, paired differences between models, the tier study (the close categories), PCA of the features, accuracy against photo quality, the non convexity check and the reject option.
""")
code(r"""
run("analyses.py", ROOT, WEIGHTS)
S = pd.read_csv(ROOT / "results/analysis/icon_metrics.csv")
models = ["pipeline1", "pixels", "frozen", "last block", "full", "combined"]
S[S.split == "test"].pivot_table(index="slot", columns="model", values="acc")[models]
""")
code(r"""
display(pd.read_csv(ROOT / "results/analysis/icon_differences.csv"))
summary = json.load(open(ROOT / "results/analysis/summary.json"))
print(json.dumps({k: summary[k] for k in ("design", "tiers", "pca", "nonconvex")}, indent=1, default=float)[:4000])
""")
code(r"""
run("figures.py", ROOT)
for f in ["domain_gap", "augment_demo", "icon_accuracy", "tier_confusion", "pca", "quality", "reject", "mistakes"]:
    display(Image(ROOT / f"figures/{f}.png", width=900 if f in ("icon_accuracy", "tier_confusion") else 600))
""")

md(r"""
## 8. Numbers: a CRNN trained with CTC (new)
Games 1 to 12 train and games 13 to 20 test. Synthetic strings come from the client's own font. Every character is cut out of the clean training crops (columns of ink matched to the known string, white and gold glyphs kept apart) and pasted into new random KDA and gold strings with real spacing and backgrounds. The CRNN's five conv blocks turn a $32 \times 176$ crop into 44 feature columns, a two layer BiLSTM reads them, and each column outputs a softmax over 12 characters plus the blank. It trains on the CTC loss of section 3.1 and decodes greedily. Tesseract 5 is the baseline. Its LSTM engine is trained with a CTC loss too, but on general fonts.
""")
code(r"""
num_args = ["--labels", ROOT / "data/labels", "--crops", ROOT / "data/crops", "--out", ROOT / "results/numbers",
            "--tesseract-csv", ROOT / "data/labels/tesseract_readings.csv"]
run("train_crnn.py", *num_args, *([] if TRAIN else ["--load", ROOT / "models"]))
run("score_numbers.py", ROOT / "results/numbers")
run("figures.py", ROOT)
display(Image(ROOT / "figures/number_accuracy.png", width=560)); display(Image(ROOT / "figures/ctc_columns.png", width=620))
""")

md(r"""
## 9. Pipeline 1 against Pipeline 2
The table puts the headline numbers side by side. Pipeline 1's clean score is its assignment 1 result against hand labels (1,270 of 1,270), since here its own answers are the clean labels. Pipeline 1 is perfect on clean screenshots and falls apart on photos. Pipeline 2 keeps most of that accuracy on photos and says when it's unsure.
""")
code(r"""
S = pd.read_csv(ROOT / "results/analysis/icon_metrics.csv"); N = pd.read_csv(ROOT / "results/numbers/number_metrics_ci.csv")
row = lambda m, split: S[(S.model == m) & (S.split == split) & (S.slot == "all")].acc.iat[0]
pd.DataFrame({
    "icons, clean screenshots": [1.0, row("combined", "clean")],   # Pipeline 1: 1,270 of 1,270 in assignment 1
    "icons, photos (test)": [row("pipeline1", "test"), row("combined", "test")],
    "KDA, photos (test)": [N[(N.model == "tesseract") & (N.field == "kda")].exact.iat[0], N[(N.model == "crnn photo") & (N.field == "kda")].exact.iat[0]],
    "gold, photos (test)": [N[(N.model == "tesseract") & (N.field == "gold")].exact.iat[0], N[(N.model == "crnn photo") & (N.field == "gold")].exact.iat[0]],
}, index=["Pipeline 1 (matcher, Tesseract)", "Pipeline 2 (combined, CRNN)"])
""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
