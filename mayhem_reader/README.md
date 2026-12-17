# Mayhem Reader

[![tests](https://github.com/d1tnw1s/CS156-ML/actions/workflows/mayhem_reader.yml/badge.svg)](https://github.com/d1tnw1s/CS156-ML/actions/workflows/mayhem_reader.yml)

Reads ARAM Mayhem post game screenshots and turns them into data. Riot's public API doesn't serve Mayhem games, so the screen is the only source.

Pipeline 1 asks one question. Can a model that has only seen Riot's official icon art read the icons on my client's scoreboard? Every class (champion, summoner spell, augment, item) gets one reference image, and every crop from my screenshots is test data.

## Pipeline 2

`pipeline2/` reads the same scoreboard off phone photos of the monitor, with ResNet18 transfer learning for the icons and a CRNN trained with CTC loss for KDA and gold. It reuses `src/crop_scoreboard.py` and `src/match.py` unchanged. See `pipeline2/README.md` and `pipeline2/report/pipeline2_report.pdf`.

## Run it

The repo carries everything the notebook needs, so it runs without the private screenshots and without internet.

```
git clone https://github.com/d1tnw1s/CS156-ML.git
cd CS156-ML/mayhem_reader
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebooks/pipeline.ipynb
```

Or open `notebooks/pipeline.ipynb` in Jupyter or VS Code and run all cells. It reruns the matcher on `sample/`, scores it against the review labels, rewrites `results/` and `figures/`, and computes every number the writeup quotes. It takes about a minute.

## The math

The notebook derives four results and checks each one on the data.

1. **Linear algebra** (section 3). Distance between standardized vectors equals the square root of 2 minus twice the correlation, so condition 2 is one matrix product. Checked against SciPy's pairwise distances and scikit-learn's 1 nearest neighbor classifier.
2. **Multivariate calculus** (section 4). The least squares gain and offset between a crop and an icon, solved in closed form with the Hessian. It splits naive's distance into shape, contrast and brightness, which shows why naive fails on augments. Checked against numpy's least squares solver and a table that switches the drawing and the fit on and off.
3. **Bayesian statistics** (section 6). Condition 3 is Bayes rule with a flat prior over the Mayhem list and an all or nothing likelihood. The flat posterior predicts the name accuracy before any hovering, as a Poisson binomial distribution. Checked by computing Bayes rule over the whole list for every crop.
4. **The binomial model and the Beta posterior** (section 7). Lower bounds on accuracy after zero errors, from the exact binomial tail, a flat Beta prior and Wilson's interval, and why they differ. All of them reduce to the rule of three or close to it.

## What's in the repo

| Path | What it does |
|---|---|
| `src/download_refs.py` | downloads the official icons from Data Dragon and CommunityDragon |
| `src/crop_scoreboard.py` | finds the scoreboard in a screenshot and cuts out every icon slot |
| `src/wiki_augments.py` | reads the League wiki's Mayhem augment list (tiers, disabled flags) from a PDF print |
| `src/match.py` | matches every crop under the three conditions |
| `src/review_page.py` | builds the labeling page |
| `src/evaluate.py` | scores predictions against labels, writes tables and figures |
| `src/analysis.py` | the checks behind the notebook's numbers |
| `src/make_sample.py` | copies the shareable part of `data/` into `sample/` |
| `notebooks/pipeline.ipynb` | the run notebook |
| `sample/` | icon crops, reference icons, labels and hover checked augment names |
| `results/`, `figures/` | what the notebook writes |
| `tests/` | unit tests, run by GitHub Actions on every push |

## Environment

Python 3.12, also tested on 3.13. `requirements.txt` pins every package to the exact version tested, from `pip freeze` of a clean environment. OpenCV is the headless build, since nothing opens a window. To start fresh on a Mac:

```
cd ~/Documents/CS156-ML/mayhem_reader
rm -rf .venv
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In a new terminal window, run the `cd` and `source` lines again before the scripts.

## Full pipeline

These steps need the screenshots, which stay on my computer.

### 1. Screenshots

Put them in `data/screenshots/`, three per game, PNG, same client window size every time. Per game you need the 점수판 (scoreboard) tab and the 통계 (stats) tab scrolled to the top and to the bottom.

Any names work, as long as the three shots of one game share a name and end in a different number, like `game 3-1.png`, `game 3-2.png`, `game 3-3.png` (game ID `game_3`). The cropper reads which tab each screenshot shows, so the order of the three doesn't matter.

### 2. Reference icons

```
python src/download_refs.py
```

Downloads champion, item and summoner spell icons from Data Dragon, and Arena plus Mayhem augment icons (with rarity) from CommunityDragon, into `data/refs/`. `manifest.csv` lists every file with English and Korean names. Rerunning skips files already on disk.

### 3. Crop the scoreboards

```
python src/crop_scoreboard.py
```

It skips the stats screenshots (pipeline 2 reads those) and, for each scoreboard, writes

| Output | Contents |
|---|---|
| `data/crops/<game>/` | 140 icon crops (2 spells, 1 champion, 5 augment slots, 6 item slots per player), text crops for level, KDA and gold, and the header |
| `data/crops/index.csv` | one row per crop with position, `is_empty`, augment `frame_color`, `is_me`, `is_ally` |
| `data/crops/games.csv` | one row per screenshot with alignment score, capture scale and checks |
| `debug/<game>_overlay.png` | every crop box drawn on the screenshot |
| `debug/<game>_sheet.png` | all icon crops of the game in one grid, your row marked in gold, empty slots crossed out |
| `data/redacted/<game>_score.png` | the screenshot with every player name pixelated |

Open the overlay for your first few games. Every box should sit on its icon.

#### How the cropper works

1. It finds the tab bar with template matching. The match position and scale say how this screenshot differs from the calibration screenshot, so shifted captures and other capture sizes (tested from 0.5x to 1.5x) still line up.
2. It reads which tab is open from the bright underline under it, and only crops the scoreboard.
3. It maps the boxes in `src/layout.json` into the screenshot and cuts them out at calibration size.
4. Simple pixel rules add metadata. Low pixel spread means an empty slot. The median color of an augment's frame gives gray or purple. Gold text in the name marks your row.
5. A sanity check compares the item strip border against its known color in every row.

`src/layout.json` was measured on one Korean client scoreboard at 2104x1432. If the client layout changes, measure again and update that file.

### 3b. Mayhem augment list (for condition 3)

Save the wiki page "ARAM: Mayhem/Augments" as a PDF from your browser, then

```
python src/wiki_augments.py "path/to/the.pdf"
```

It reads all 223 augments on the page with their tier and icon, flags the 11 the page marks as disabled, links each wiki icon to the closest CommunityDragon icon, and writes `data/refs/mayhem_pool.csv`. On the wiki's own icons the tint matches the listed tier for all 140 enabled silver and gold augments, which is the check behind condition 3's tint rule.

The wiki's icon doesn't always match the one in game. For Twin Fire and Zealot the wiki shows BONK!'s icon, but 9 crops in these screenshots match CommunityDragon's Twin Fire and Zealot icon. For Bread And Butter, Bread And Cheese and Bread And Jam the wiki shows the Arena icon, while CommunityDragon's Mayhem copies use a flame placeholder, and 22 gold crops show that flame. So `match.py` takes each augment's picture from CommunityDragon, the client's own data, and takes the list of augments, their tiers and the disabled flags from the wiki. The script prints every augment whose wiki icon looks different.

### 4. Match the crops

```
python src/match.py
```

Every non empty crop is compared against every reference icon of its type.

| Condition | What it does |
|---|---|
| 1, naive | raw RGB pixels of the crop against the official icon resized to the crop size |
| 2, rendered | the official icon drawn the way the client draws it (scale, circle crop for portraits, frame and dark background for augments, grayscale for augments), each image standardized so the distance depends only on correlation |
| 3, rendered plus context | augments only. Keeps condition 2's picture, then picks the augment using the current Mayhem pool (`data/refs/mayhem_pool.csv`, built from the League wiki by `src/wiki_augments.py`) and the tier the glyph tint shows (purple prismatic, beige gold, blue gray silver). If no augment on the list has that picture in that tier, the crop gets no name |

The drawing scale for condition 2 is picked without labels, as the scale where crops correlate most strongly with their best match. On these screenshots that gives 72 px for portraits (the client zooms into the square icon), 46 px for items, 26 px for spells and 48 px for augments.

Classes merge official icons that are pixel identical or share a name. Augment icons that look identical once drawn (correlation 0.995 or more) merge too, because Riot reuses one picture for several augments. So do augment icons with the same outline in another tint, since the client redraws the line art in the tier color anyway. Riot's flame placeholder, for example, comes as a silver, a gold and a prismatic icon, and 19 enabled Mayhem augments use it. All in all 554 augment icons turn into 207 distinct pictures. A class is one picture, and it remembers every augment that uses it. Augments don't merge by name, because an Arena and a Mayhem augment can share a name but not a picture.

Each crop gets its five closest classes and the ratio test value d1/d2. Results go to `data/predictions/`. The script also starts `data/augment_names.csv`, a sheet listing your own augments.

### 5. Review and label

```
open debug/review.html
```

Crops are grouped by prediction. Click the ones that don't belong and pick the right class, then press **Looks right** on each group. For augments you check the picture, not the name. Download `labels.csv` from the page and move it to `data/labels.csv`.

### 6. Name your own augments (tests condition 3)

Open `data/augment_names.csv`. It lists your own augments with condition 3's guess (`my_guess`), how many names are still possible, and which. When more than one name is left, those augments use the exact same icon at the same tier, so no screenshot can tell them apart. Hover each augment in the client's match history and type the name you see in `true_name`, in Korean or English, the way the tooltip shows it. Save it as CSV with the same name. These hand checked names are the only ground truth for condition 3, since the guesses come from the model. Don't copy `my_guess` over, or condition 3 grades itself. `evaluate.py` warns you when every name matches the guesses.

Besides the single pick, `evaluate.py` reports how often the true name is among the names still possible. When several augments share one icon at one tier, that's the fair test, because the single pick between them is a guess.

### 7. Evaluate

```
python src/evaluate.py
```

Writes `results/results.md` (tables), `results/metrics.csv`, and five figures in `figures/`: the drawing size calibration, accuracy per icon type with 95% Wilson intervals, the hand check budget curve, augment picture sharing, and the mistakes.

### 8. Refresh the public sample

```
python src/make_sample.py
```

Copies the icon crops, the reference icons, `data/labels.csv` and `data/augment_names.csv` into `sample/`, plus `example_overlay.png`, one redacted scoreboard cut down to the table. Look at that image before you commit it. Then rerun the notebook.

## Privacy

Screenshots show other players' Riot IDs, so everything under `data/` stays out of git. `sample/` only holds icon crops, which show champions, spells, augments and items but no names, plus the official icons and the labels. Text crops, headers and screenshots never leave `data/`.

Mayhem Reader isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc. The augment list comes from the League of Legends Wiki under CC BY-SA.

## Tests

```
python -m unittest discover -s tests
python -m pyflakes src tests
```

GitHub Actions runs both on Python 3.12 and 3.13 whenever a push changes this folder, then executes the notebook on `sample/`. The workflow lives at the root of the class repo, in `.github/workflows/mayhem_reader.yml`. The downloader tests run offline against a fake server. The cropper tests use the calibration screenshot and are skipped if it isn't in `data/screenshots/`.
