"""Draw every official icon the way the client draws it, in full color, at crop size.

This is Pipeline 1's condition 2 renderer taken one step further. Pipeline 1 compared
icons inside a circle or inset, and augments in gray. Pipeline 2's models see whole crops in
color, so the reference has to look like a whole crop.

    champion  icon scaled to 72 px, middle 65 px kept, inside a circle of radius 28,
              pasted onto the ring and background the client draws around portraits
    spell     icon scaled to 26 px inside a 1 px border
    item      icon scaled to 46 px inside a 2 px border
    augment   the official icon is gray line art. The client multiplies it by a tier color
              (beige for gold, blue gray for silver, lilac for prismatic), paints it on a
              dark background and draws a gray or purple frame. One reference per tier.
    empty     the median empty slot

The ring, borders, frames, backgrounds and tier colors are measured on the clean
screenshots of games 1 to 4 only, pooled over every icon, so they carry no information
about which icon sits in any test slot. Every reference comes from Riot's art.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

TEMPLATE_GAMES = {"g01", "g02", "g03", "g04"}
SIZES = {"champion": 65, "spell": 26, "item": 46, "augment": 48}
SCALE = {"champion": 72, "spell": 26, "item": 46, "augment": 48}
TIERS = {"silver": ("gray", "blue"), "gold": ("gray", "beige"), "prismatic": ("purple", "purple")}
TINT_TO_TIER = {"blue": "silver", "beige": "gold", "purple": "prismatic"}

def rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)

def scaled(img: np.ndarray, s: int) -> np.ndarray:
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return np.asarray(pil.resize((s, s), Image.LANCZOS), dtype=np.float32)

def center(img: np.ndarray, n: int) -> np.ndarray:
    o = (img.shape[0] - n) // 2
    return img[o:o + n, o:o + n] if o >= 0 else np.pad(img, ((-o, n - img.shape[0] + o), (-o, n - img.shape[1] + o), (0, 0)))

def median_crop(files, root: Path) -> np.ndarray:
    return np.median(np.stack([np.asarray(Image.open(root / f).convert("RGB"), np.float32) for f in files]), axis=0)

def templates(index: pd.DataFrame, preds: pd.DataFrame, crops: Path) -> dict:
    t = {}
    idx = index[index.game_id.isin(TEMPLATE_GAMES)]
    for st in SIZES:
        sub = idx[idx.slot_type == st]
        t[f"{st}:frame"] = median_crop(sub[sub.is_empty == 0].crop_file, crops)
        t[f"{st}:empty"] = median_crop(sub[sub.is_empty == 1].crop_file, crops) if (sub.is_empty == 1).any() else None
    aug = idx[(idx.slot_type == "augment") & (idx.is_empty == 0)].merge(
        preds[["crop_file", "glyph_tint"]], on="crop_file", how="left")
    for tier, (frame, tint) in TIERS.items():
        files = aug[aug.glyph_tint == tint].crop_file
        stack = np.stack([np.asarray(Image.open(crops / f).convert("RGB"), np.float32) for f in files])
        t[f"augment:{tier}:frame"] = np.median(stack, axis=0)
        inner = stack[:, 2:-2, 2:-2].reshape(-1, 3)
        lum = inner @ np.array([0.299, 0.587, 0.114], np.float32)
        t[f"augment:{tier}:glyph"] = inner[lum >= np.percentile(lum, 97)].mean(0)        # line art color
        t[f"augment:{tier}:bg"] = np.median(stack[:, 4:10, 4:10].reshape(-1, 3), axis=0)  # dark background
        t[f"augment:{tier}:n"] = len(files)
    return t

def draw(slot: str, icon: np.ndarray, T: dict, tier: str | None = None) -> np.ndarray:
    n = SIZES[slot]
    art = center(scaled(icon, SCALE[slot]), n)
    rgb, a = art[..., :3], art[..., 3:4] / 255.0
    if slot == "champion":
        out = T["champion:frame"].copy()
        yy, xx = np.mgrid[:n, :n]
        inside = (yy - (n - 1) / 2) ** 2 + (xx - (n - 1) / 2) ** 2 <= 28 ** 2
        out[inside] = (rgb * a + out * (1 - a))[inside]
        return out
    if slot in ("item", "spell"):
        k = 2 if slot == "item" else 1
        out = T[f"{slot}:frame"].copy()
        body = rgb * a + out * (1 - a)
        out[k:n - k, k:n - k] = body[k:n - k, k:n - k]
        return out
    # augment: multiply the gray line art by the tier color, paint on the dark background
    frame = T[f"augment:{tier}:frame"].copy()
    bg, glyph = T[f"augment:{tier}:bg"], T[f"augment:{tier}:glyph"]
    lum = (rgb @ np.array([0.299, 0.587, 0.114], np.float32))[..., None] / 255.0
    # the client draws the brightest strokes at full tier color, so scale the art's own
    # brightest strokes (99th percentile where it is opaque) up to 1
    solid = a[..., 0] > 0.5
    top = np.percentile(lum[..., 0][solid], 99) if solid.any() else 1.0
    lum = np.clip(lum / max(top, 0.3), 0, 1)
    inner = bg + a * lum * (glyph - bg)
    frame[2:n - 2, 2:n - 2] = center(inner, n)[2:n - 2, 2:n - 2]
    return frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, required=True)     # clean crops + index.csv
    ap.add_argument("--preds", type=Path, required=True)     # Pipeline 1 predictions folder
    ap.add_argument("--refs", type=Path, required=True)      # Pipeline 1 reference icons
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    index = pd.read_csv(a.crops / "index.csv")
    P = pd.read_csv(a.preds / "predictions.csv"); P = P[P.condition == "rendered"]
    C = pd.read_csv(a.preds / "classes.csv")
    T = templates(index, P, a.crops)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for c in C.itertuples():
        icon = rgba(a.refs / c.ref_files.split("|")[0])
        if c.kind == "augment":
            # every picture in every tier: the tier is decided by color alone, and a picture's
            # members can be any tier (CommunityDragon reuses art across tiers)
            for tier in sorted(TIERS):
                f = f"images/{c.class_id.replace(':', '_')}_{tier}.png"
                Image.fromarray(np.clip(draw("augment", icon, T, tier), 0, 255).astype(np.uint8)).save(a.out / f)
                rows.append(dict(label=f"{c.class_id}|{tier}", slot_type="augment", file=f, name=c.name_en))
        else:
            f = f"images/{c.class_id.replace(':', '_')}.png"
            Image.fromarray(np.clip(draw(c.kind, icon, T), 0, 255).astype(np.uint8)).save(a.out / f)
            rows.append(dict(label=c.class_id, slot_type=c.kind, file=f, name=c.name_en))
    for st in SIZES:
        if T[f"{st}:empty"] is not None:
            f = f"images/{st}_empty.png"
            Image.fromarray(np.clip(T[f"{st}:empty"], 0, 255).astype(np.uint8)).save(a.out / f)
            rows.append(dict(label=f"{st}:empty", slot_type=st, file=f, name="empty"))
    R = pd.DataFrame(rows); R.to_csv(a.out / "references.csv", index=False)
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) and v.ndim == 1 else v) for k, v in T.items()
            if not isinstance(v, np.ndarray) or v.ndim == 1}
    json.dump(meta, open(a.out / "template_colors.json", "w"), indent=1, default=float)
    print(R.slot_type.value_counts().to_dict())

if __name__ == "__main__":
    main()
