"""Labels for every clean crop, and the same slots cut out of the aligned photos.

Clean labels (reused from Pipeline 1)
    Pipeline 1's rendered matcher (condition 2) names every non empty clean crop. It scored
    100% on clean screenshots in assignment 1, so its answer is the label. Augments add a
    tier, read from the color of the line art by Pipeline 1's glyph_tint rule, because the
    same picture in silver, gold or prismatic is a different augment for the player.
    Label format
        champion:<id>, spell:<id>, item:<id>      Pipeline 1's class
        augment:<id>|<tier>                        Pipeline 1's picture class plus tier
        <slot>:empty                               the cropper's empty slot rule

Photo crops (new)
    Every aligned photo gets cut with the clean screenshot's boxes, so every photo crop
    inherits its clean twin's label. The script also writes an index.csv for the photo
    crops in Pipeline 1's format, with the empty and frame color rules run on the photo
    itself, so Pipeline 1's matcher can run on photos unchanged as the baseline.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ICON = ("champion", "spell", "augment", "item")
TIER = {"blue": "silver", "beige": "gold", "purple": "prismatic"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--aligned", type=Path, required=True)
    ap.add_argument("--numbers", type=Path, required=True)
    ap.add_argument("--p1", type=Path, required=True, help="Pipeline 1 folder (for its pixel rules)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.p1 / "src"))
    import crop_scoreboard as cs
    layout = json.load(open(a.p1 / "src/layout.json"))

    idx = pd.read_csv(a.crops / "index.csv")
    P = pd.read_csv(a.preds / "predictions.csv"); P = P[P.condition == "rendered"].set_index("crop_file")
    icons = idx[idx.slot_type.isin(ICON)].copy()
    icons["p1_class"] = icons.crop_file.map(P.pred_class)
    icons["p1_name"] = icons.crop_file.map(P.pred_name)
    icons["p1_ratio"] = icons.crop_file.map(P.ratio)
    icons["tier"] = icons.crop_file.map(P.glyph_tint).map(TIER)
    icons["label"] = np.where(icons.slot_type == "augment", icons.p1_class + "|" + icons.tier.fillna(""), icons.p1_class)
    icons.loc[icons.is_empty == 1, "label"] = icons.slot_type + ":empty"
    assert icons.label.notna().all()
    a.out.mkdir(parents=True, exist_ok=True)
    icons.to_csv(a.out / "clean_labels.csv", index=False)
    print("clean labels:", icons.groupby("slot_type").label.nunique().to_dict(),
          "| unsure Pipeline 1 matches (ratio > 0.8):", int((icons.p1_ratio > 0.8).sum()))

    nums = pd.read_csv(a.numbers); nums = nums[nums.field.isin(["kda", "gold"])]
    rows, p1_index = [], []
    pc = a.out / "photo_crops"
    for ph in sorted(a.aligned.glob("game_*.png")):
        gid = "g" + ph.stem.split("_")[1]
        img = Image.open(ph).convert("RGB")
        (pc / ph.stem).mkdir(parents=True, exist_ok=True)
        for r in icons[icons.game_id == gid].itertuples():
            w, h = Image.open(a.crops / r.crop_file).size
            crop = img.crop((r.x0, r.y0, r.x1, r.y1)).resize((w, h), Image.LANCZOS)
            f = f"{ph.stem}/{Path(r.crop_file).name}"; crop.save(pc / f)
            rows.append(dict(photo=ph.stem, game_id=gid, kind="icon", slot_type=r.slot_type, crop_file=f,
                             clean_file=r.crop_file, label=r.label))
            arr = np.asarray(crop)
            # Pipeline 1's own rules, unchanged, run on the photo crop
            fpx = layout["augment_frame_px"]
            empty, spread = cs.is_empty(arr, layout["empty_std_threshold"], inset=fpx if r.slot_type == "augment" else 0)
            fc, frgb = cs.frame_color(arr, fpx, layout["frame_colors"]) if r.slot_type == "augment" else ("", (0, 0, 0))
            p1_index.append(dict(game_id=ph.stem, team=r.team, row=r.row, slot_type=r.slot_type,
                                 slot_index=r.slot_index, crop_file=f, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1,
                                 is_empty=int(empty), spread=round(spread, 1), frame_color=fc,
                                 frame_rgb="%d,%d,%d" % frgb if r.slot_type == "augment" else "", is_me=r.is_me, is_ally=r.is_ally))
        for r in nums[nums.game_id == gid].itertuples():
            crop = img.crop((r.x0, r.y0, r.x1, r.y1))
            f = f"{ph.stem}/{Path(r.crop_file).name}"; crop.save(pc / f)
            rows.append(dict(photo=ph.stem, game_id=gid, kind=r.field, slot_type=r.field, crop_file=f,
                             clean_file=r.crop_file, label=r.value))
    pd.DataFrame(rows).to_csv(a.out / "photo_crops.csv", index=False)
    pd.DataFrame(p1_index).to_csv(pc / "index.csv", index=False)
    print("photo crops:", pd.DataFrame(rows).kind.value_counts().to_dict())

if __name__ == "__main__":
    main()
