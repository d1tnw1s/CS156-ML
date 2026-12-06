#!/bin/zsh
# Pipeline 2 from the raw images, end to end. About 1.5 hours on a laptop CPU.
#   IMAGES   folder with "screenshots" and "phone photos" (private, never committed)
# Everything lands in this folder's data/, results/, figures/ and report/.
set -e
HERE="${0:A:h}"; P1="${HERE:h}"; S="$HERE/src"
IMAGES="${IMAGES:-$HOME/Documents/Second Pipeline Images}"
WEIGHTS="$HERE/models/resnet18-v1-7.onnx"
[ -f "$WEIGHTS" ] || curl -L -o "$WEIGHTS" https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/resnet/model/resnet18-v1-7.onnx
cd "$S"
python resnet18_weights.py "$WEIGHTS"
[ -f "$HERE/data/refs/manifest.csv" ] || python "$P1/src/download_refs.py" --out "$HERE/data/refs"
python prepare_inputs.py --images "$IMAGES" --work "$HERE"
python "$P1/src/crop_scoreboard.py" --input "$HERE/data/screenshots" --out "$HERE/data/crops" --debug-dir "$HERE/debug" --no-redact
python "$P1/src/match.py" --crops "$HERE/data/crops" --refs "$HERE/data/refs" --pool "$HERE/data/refs/mayhem_pool.csv" --out "$HERE/data/predictions" --review "$HERE/debug/review.html"
python read_numbers_clean.py --shots "$HERE/data/screenshots" --crops "$HERE/data/crops" --out "$HERE/data/labels"
python align_photos.py --shots "$HERE/data/screenshots" --photos "$HERE/raw/photos" --out "$HERE/data/aligned"
python build_labels.py --crops "$HERE/data/crops" --preds "$HERE/data/predictions" --aligned "$HERE/data/aligned" --numbers "$HERE/data/labels/numbers_clean.csv" --p1 "$P1" --out "$HERE/data/labels"
python render_refs.py --crops "$HERE/data/crops" --preds "$HERE/data/predictions" --refs "$HERE/data/refs" --out "$HERE/data/refs_drawn"
python p1_on_photos.py --p1 "$P1" --refs "$HERE/data/refs" --pool "$HERE/data/refs/mayhem_pool.csv" --labels "$HERE/data/labels" --clean-preds "$HERE/data/predictions" --out "$HERE/results/p1_photos"
python train_icons.py --refs "$HERE/data/refs_drawn" --labels "$HERE/data/labels" --crops "$HERE/data/crops" --weights "$WEIGHTS" --out "$HERE/results/icons"
python combine.py "$HERE/results/icons"
python analyses.py "$HERE" "$WEIGHTS"
python train_crnn.py --labels "$HERE/data/labels" --crops "$HERE/data/crops" --out "$HERE/results/numbers"
python score_numbers.py "$HERE/results/numbers"
python math_checks.py "$HERE"
python figures.py "$HERE"
python report_numbers.py "$HERE"
cd "$HERE/report" && pdflatex -interaction=nonstopmode pipeline2_report.tex >/dev/null && pdflatex -interaction=nonstopmode pipeline2_report.tex >/dev/null
echo "done: report/pipeline2_report.pdf"
