# Mayhem Reader, pipeline 2

Pipeline 1 read ARAM Mayhem scoreboard screenshots perfectly by drawing Riot's icons the way the client draws them and matching pixels. Pipeline 2 reads the same scoreboard off **phone photos of the monitor**, with glare, blur, moiré and tilt, using ResNet18 transfer learning for the icons and a CRNN trained with CTC loss for KDA and gold.

The write up is `report/pipeline2_report.pdf`. Every number in it comes from `notebooks/pipeline2.ipynb`.

## Results

Phone photos the models never trained on. Icons on games 5 to 20 (11,200 crops), numbers on games 13 to 20 (800 crops). Intervals come from a bootstrap over whole photos.

| | icons | KDA | gold |
|---|---|---|---|
| Pipeline 1 unchanged (rendered matcher, Tesseract) | 79.2% (77.4 to 81.0) | 45.5% | 79.8% |
| Pipeline 2 (ResNet18 + pixels by Bayes rule, CRNN) | **94.3%** (92.7 to 95.7) | **98.8%** | **99.8%** |

Icons by model, photos of the test games:

| model | champion | spell | item | augment | all |
|---|---|---|---|---|---|
| Pipeline 1 as is | 99.5 | 86.8 | 95.7 | 52.3 | 79.2 |
| Pixels vs drawn references | 98.6 | 90.2 | 96.1 | 77.4 | 88.8 |
| Frozen ResNet18 + logistic regression | 75.8 | 94.1 | 84.9 | 42.5 | 70.4 |
| Fine tune last block | 95.5 | 95.3 | 95.4 | 70.3 | 86.4 |
| Fine tune all layers | 99.4 | 96.9 | 95.3 | 77.8 | 89.6 |
| Combined (Bayes rule, no tuned weight) | 100.0 | 99.3 | 98.1 | 86.6 | **94.3** |

## What's reused and what's new

| part | status |
|---|---|
| Scoreboard cropper, empty slot, frame and tint rules (`../src/crop_scoreboard.py`) | reused, unchanged |
| Rendered icon matcher (`../src/match.py`), used to label clean crops | reused, unchanged |
| Pipeline 1 run on phone photos, the baseline (`src/p1_on_photos.py`) | reused code, new data |
| Phone photos, SIFT + RANSAC homography, label transfer (`src/align_photos.py`, `src/build_labels.py`) | new |
| Number labels checked against team totals (`src/read_numbers_clean.py`) | new |
| Full color references drawn from Riot's art (`src/render_refs.py`) | new |
| ResNet18 at three depths trained only on drawn art (`src/train_icons.py`, `src/photo_augment.py`) | new |
| von Mises Fisher view of correlation, Bayes combination (`src/combine.py`) | new |
| Tier study with logistic regression and an RBF SVC, PCA of features, photo bootstrap (`src/analyses.py`) | new |
| CRNN with CTC and synthetic glyph data, Tesseract baseline (`src/train_crnn.py`) | new |
| Six derivations checked in code (`src/p2math.py`, `src/math_checks.py`) | new |

## Run it

From `mayhem_reader/pipeline2`, inside Pipeline 1's virtual environment:

```
pip install -r requirements.txt
brew install tesseract          # optional, saved readings are used without it
cd notebooks && jupyter nbconvert --to notebook --execute pipeline2.ipynb --inplace --ExecutePreprocessor.timeout=3600
```

The notebook runs from `data/` (icon and number crops, no player names) and the trained weights in `models/`, in about 20 minutes on a laptop CPU. It downloads ImageNet ResNet18 from the ONNX model zoo (46 MB) on its first run. Set `TRAIN = True` in its first code cell to retrain every model, about an hour more.

`run_pipeline2.sh` reruns everything from the raw screenshots and photos, which stay on my computer because they show other players' names.

## Files

| path | what |
|---|---|
| `notebooks/pipeline2.ipynb` | the run notebook |
| `src/` | every script, one per step, each with a docstring saying what it does |
| `tests/` | unit tests for the math, augmentation and the number reader |
| `data/crops/` | clean crops of the 20 screenshots, cut by Pipeline 1 |
| `data/labels/` | clean labels, number readings, team checks, and every photo crop with its inherited label |
| `data/refs/` | Riot's icons, patch 16.23.1, downloaded 28 November 2026 |
| `models/` | ResNet18 weights (half precision), the frozen model's logistic regression, both CRNNs |
| `results/`, `figures/` | what the notebook writes |
| `report/` | the LaTeX report, and `numbers.tex`, which `src/report_numbers.py` writes from `results/` |
