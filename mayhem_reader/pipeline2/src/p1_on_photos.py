"""Pipeline 1, unchanged, run on the phone photo crops. This is the baseline.

Pipeline 1's own rules decide which photo slots are empty (pixel spread below 15) and the
frame color, and its rendered matcher (condition 2) plus glyph_tint name the rest. The
matcher calibrates its drawing size on the photo crops without labels, exactly as it did on
screenshots. Its augment classes can merge differently at a different size, so every
prediction is mapped back to the clean run's class through the reference files they share.
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
import pandas as pd

TIER = {"blue": "silver", "beige": "gold", "purple": "prismatic"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", type=Path, required=True)
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--clean-preds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(a.p1 / "src/match.py"), "--crops", str(a.labels / "photo_crops"),
                    "--refs", str(a.refs), "--pool", str(a.pool), "--out", str(a.out / "p1_photo_run"),
                    "--review", str(a.out / "p1_photo_run/review.html")], check=True)
    clean_cls = pd.read_csv(a.clean_preds / "classes.csv")
    file_to_clean = {f: c for c, fs in zip(clean_cls.class_id, clean_cls.ref_files) for f in fs.split("|")}
    photo_cls = pd.read_csv(a.out / "p1_photo_run/classes.csv")
    photo_to_clean = {c: file_to_clean.get(fs.split("|")[0], c) for c, fs in zip(photo_cls.class_id, photo_cls.ref_files)}
    P = pd.read_csv(a.out / "p1_photo_run/predictions.csv"); P = P[P.condition == "rendered"].set_index("crop_file")
    idx = pd.read_csv(a.labels / "photo_crops/index.csv")
    pred = []
    for r in idx.itertuples():
        if r.is_empty == 1:
            pred.append(f"{r.slot_type}:empty"); continue
        p = P.loc[r.crop_file]
        c = photo_to_clean.get(p.pred_class, p.pred_class)
        pred.append(f"{c}|{TIER.get(p.glyph_tint, 'gold')}" if r.slot_type == "augment" else c)
    out = pd.DataFrame({"crop_file": idx.crop_file, "pipeline1": pred})
    out.to_csv(a.out / "p1_photo_predictions.csv", index=False)
    lab = pd.read_csv(a.labels / "photo_crops.csv").merge(out, on="crop_file")
    print("Pipeline 1 on photos, all games:", round((lab.pipeline1 == lab.label).mean(), 4),
          lab.assign(ok=lab.pipeline1 == lab.label).groupby("slot_type").ok.mean().round(3).to_dict())

if __name__ == "__main__":
    main()
