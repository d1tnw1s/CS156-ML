"""Turn a printed copy of the wiki's ARAM Mayhem augment page into the Mayhem pool for match.py.

The League of Legends Wiki page "ARAM: Mayhem/Augments" lists every augment in the current
Mayhem pool with its tier and its in game icon. Save that page as a PDF from the browser, then

    python src/wiki_augments.py "path/to/ARAM_ Mayhem_Augments _ League of Legends Wiki.pdf"

What it does
1. Reads every table row (augment name, effect, tier) with pdfplumber and flags augments the
   page marks as disabled. match.py leaves those out of the pool.
2. Pulls each row's icon out of the PDF (the embedded 160 px image plus its alpha mask).
3. Links each wiki icon to the closest CommunityDragon icon, drawn the way match.py draws
   augments. match.py goes by CommunityDragon's icon under the augment's name, which is the
   client's own data, and only uses this link when CommunityDragon has no icon under that
   name. The script also lists augments whose wiki icon looks different from CommunityDragon's.
4. Checks the tint of each wiki icon against its tier (silver is blue gray, gold is beige),
   the same cue condition 3 reads from your screenshots.

Output
    data/refs/mayhem_pool.csv     name, tier, disabled, picture_ref_id (CommunityDragon icon), link_corr
    data/refs/wiki_icons/         the icons, for figures
"""

from __future__ import annotations

import argparse
import colorsys
import re
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

import match

REPO_DIR = Path(__file__).resolve().parent.parent
TIERS = ("Silver", "Gold", "Prismatic")


def decode_icon(img) -> np.ndarray | None:
    """RGBA array from a pdfplumber image object (RGB stream plus its soft mask)."""
    from pdfminer.pdftypes import resolve1
    stream = img["stream"]
    w, h = img["srcsize"]
    data = stream.get_data()
    if len(data) != w * h * 3:
        return None
    rgb = np.frombuffer(data, np.uint8).reshape(h, w, 3)
    alpha = np.full((h, w), 255, np.uint8)
    mask = stream.attrs.get("SMask")
    if mask is not None:
        raw = resolve1(mask).get_data()
        if len(raw) == w * h:
            alpha = np.frombuffer(raw, np.uint8).reshape(h, w)
    return np.dstack([rgb, alpha])


DISABLED = r"currently\s+disabled|appears\s+to\s+be\s+disabled"


def read_rows(pdf_path: Path) -> list[dict]:
    """Every augment row: name, tier, disabled flag and icon.

    The wiki marks a disabled augment with a note in its effect text, worded two ways ("This
    augment is currently disabled", "exists in the internal augment data but appears to be
    disabled"). A note belongs to the row it sits in. A note above the first row of a page sits
    in the tail of a row that started on the page before.
    """
    import pdfplumber
    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            first = len(rows)
            icons = [im for im in page.images if im["width"] > 40 and im["x0"] < 260]
            notes = [m["top"] for m in page.search(DISABLED, regex=True, case=False)]
            for table in page.find_tables():
                for r in table.rows:
                    texts = []
                    for c in r.cells:
                        if c is None:
                            texts.append("")
                            continue
                        x0, y0, x1, y1 = c
                        box = (max(x0, 0), max(y0, 0), min(x1, float(page.width)), min(y1, float(page.height)))
                        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                            texts.append("")
                            continue
                        texts.append((page.crop(box).extract_text() or "").strip())
                    filled = [t for t in texts if t]
                    if len(filled) < 3:
                        continue
                    name, tier_text = re.sub(r"\s+", " ", filled[0]), filled[2]
                    tier = next((t for t in TIERS if re.search(rf"\b{t}\b", tier_text)), "")
                    if not tier or name == "Augment":
                        continue
                    y_top, y_bottom = r.bbox[1], r.bbox[3]
                    icon = next((im for im in icons if im["top"] >= y_top - 2 and im["bottom"] <= y_bottom + 2), None)
                    rows.append({"name": name, "tier": tier, "disabled": False, "top": y_top, "bottom": y_bottom,
                                 "icon": decode_icon(icon) if icon is not None else None})
            for y in notes:
                owner = next((r for r in rows[first:] if r["top"] - 1 <= y <= r["bottom"] + 1), None)
                if owner is None and first > 0 and all(y < r["top"] for r in rows[first:]):
                    owner = rows[first - 1]
                if owner is not None:
                    owner["disabled"] = True
    return rows


def glyph_tier(rgba: np.ndarray) -> str:
    """Tier suggested by the color of an icon's brightest pixels."""
    rgb, alpha = rgba[..., :3].astype(float), rgba[..., 3]
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    solid = alpha > 200
    if not solid.any():
        return ""
    bright = solid & (lum >= np.percentile(lum[solid], 85))
    h, s, _ = colorsys.rgb_to_hsv(*(rgb[bright].mean(axis=0) / 255))
    if s < 0.08:
        return "Prismatic"   # the wiki draws prismatic line art near white
    return "Gold" if 10 <= h * 360 <= 70 else "Silver" if 170 <= h * 360 <= 250 else ""


def main() -> None:
    """Command line entry point. See the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--refs", type=Path, default=REPO_DIR / "data" / "refs")
    args = ap.parse_args()

    rows = read_rows(args.pdf)
    manifest = [r for r in match.read_csv(args.refs / "manifest.csv") if r["kind"] == "augment" and r["ok"] == "1"]
    cd_names = {match.pool_key(r["name_en"]): match.clean_name(r["name_en"]) for r in manifest}

    # names that wrapped across a page break come out cut short: complete them from CommunityDragon
    for r in rows:
        key = match.pool_key(r["name"])
        if key not in cd_names:
            longer = [n for k, n in cd_names.items() if k.startswith(key)]
            if len(longer) == 1:
                r["name"] = longer[0]

    rend = match.Renderer("augment", (3.0, 10.0, 18.0))
    scale = 48
    R = np.stack([rend.ref_vector(match.load_rgba(args.refs / r["file"]), scale) for r in manifest])
    by_name = match.names_index(manifest)
    icon_dir = args.refs / "wiki_icons"
    icon_dir.mkdir(parents=True, exist_ok=True)
    out, agree, checked, differs, unnamed = [], 0, 0, [], []
    for r in rows:
        row = {"name": r["name"], "tier": r["tier"], "disabled": int(r["disabled"]), "picture_ref_id": "",
               "picture_name": "", "link_corr": 0.0, "icon_tint": "", "wiki_icon": "",
               "source": f"League of Legends Wiki print, {date.today().isoformat()}"}
        named = match.icons_named(match.pool_key(r["name"]), by_name, manifest)
        if not named and not r["disabled"]:
            unnamed.append(r["name"])
        if r["icon"] is not None:
            sim = R @ rend.ref_vector(r["icon"], scale)
            j = int(sim.argmax())
            fn = re.sub(r"[^0-9A-Za-z]+", "_", r["name"]).strip("_") + ".png"
            Image.fromarray(r["icon"], "RGBA").save(icon_dir / fn)
            tint = glyph_tier(r["icon"])
            if tint and r["tier"] != "Prismatic" and not r["disabled"]:
                checked += 1
                agree += tint == r["tier"]
            if named and not r["disabled"] and max(float(sim[k]) for k in named) < match.LINK_MIN:
                differs.append(r["name"])
            row.update(picture_ref_id=manifest[j]["ref_id"], picture_name=match.clean_name(manifest[j]["name_en"]),
                       link_corr=round(float(sim[j]), 4), icon_tint=tint, wiki_icon=fn)
        out.append(row)
    dest = args.refs / "mayhem_pool.csv"
    match.write_csv(dest, out)
    enabled = [o for o in out if not o["disabled"]]
    print(f"{len(out)} augments read, {len(enabled)} enabled, written to {dest}")
    print(f"Disabled, left out of the pool: {', '.join(o['name'] for o in out if o['disabled']) or 'none'}")
    print(f"Icon tint agrees with the listed tier for {agree} of {checked} enabled silver and gold augments")
    print(f"No CommunityDragon icon under the name, so match.py uses the wiki's icon: {', '.join(unnamed) or 'none'}")
    print(f"The wiki's icon looks different from CommunityDragon's icon with the same name (correlation under "
          f"{match.LINK_MIN}), match.py goes by CommunityDragon: {', '.join(differs) or 'none'}")


if __name__ == "__main__":
    main()
