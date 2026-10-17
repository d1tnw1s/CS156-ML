"""Build sample/, the copy of the data that can go in a public repo.

The screenshots show other players' Riot IDs, so data/ never leaves your computer. The icon
crops don't: a champion portrait or an item icon says nothing about who played. This script
copies only what the notebook needs to rerun every result.

    sample/crops/<game>/*.png     icon crops only (champion, spells, augments, items)
    sample/crops/index.csv        one row per icon crop
    sample/crops/games.csv        alignment checks, one row per scoreboard
    sample/refs/                  the reference icons you matched against, manifest, versions, Mayhem pool
    sample/labels.csv             your review labels, if data/labels.csv exists
    sample/augment_names.csv      your hover checked augment names, if data/augment_names.csv exists
    sample/example_overlay.png    one redacted scoreboard with the crop boxes, cut to the table

Text crops (level, KDA, gold), the header crop, the screenshots and the redacted screenshots
stay out. Look at example_overlay.png before you commit it.

    python src/make_sample.py
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

REPO_DIR = Path(__file__).resolve().parent.parent
ICON_TYPES = ("champion", "spell", "augment", "item")
MARKER = ".made_by_make_sample"
BOX_COLORS = {"spell": (0, 220, 255), "champion": (255, 0, 255), "augment": (0, 255, 0), "item": (255, 140, 0)}


def read_csv(path: Path) -> list[dict]:
    """All rows of a CSV file as dicts."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write dict rows with the first row's keys as columns."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fresh_dir(out: Path) -> None:
    """Empty out, but only if this script made it. Refuses to wipe any other folder."""
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} exists and wasn't made by this script. Pick another --out.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("sample/ is rebuilt by src/make_sample.py\n", encoding="utf-8")


def copy_crops(data: Path, out: Path) -> list[dict]:
    """Copy icon crops and their index rows. Returns the rows."""
    rows = [r for r in read_csv(data / "crops" / "index.csv") if r["slot_type"] in ICON_TYPES]
    for r in rows:
        dest = out / "crops" / r["crop_file"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(data / "crops" / r["crop_file"], dest)
    write_csv(out / "crops" / "index.csv", rows)
    if (data / "crops" / "games.csv").exists():
        shutil.copy2(data / "crops" / "games.csv", out / "crops" / "games.csv")
    return rows


def copy_refs(data: Path, out: Path) -> int:
    """Copy every downloaded reference icon plus manifest.csv, meta.json and mayhem_pool.csv."""
    src, dest = data / "refs", out / "refs"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(src / "manifest.csv")
    n = 0
    for r in manifest:
        if r["ok"] == "1":
            (dest / r["file"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / r["file"], dest / r["file"])
            n += 1
    for name in ("manifest.csv", "meta.json", "mayhem_pool.csv"):
        if (src / name).exists():
            shutil.copy2(src / name, dest / name)
    return n


def example_overlay(data: Path, rows: list[dict], out: Path, game_id: str | None) -> Path | None:
    """Draw the icon boxes on one redacted scoreboard and cut the image to the table.

    Cutting to the boxes drops the rest of the client window, which can show your own
    name or your friends list.
    """
    games = list(dict.fromkeys(r["game_id"] for r in rows))
    if game_id is None:  # the first game that has a redacted screenshot
        game_id = next((g for g in games if (data / "redacted" / f"{g}_score.png").exists()), None)
    shot = data / "redacted" / f"{game_id}_score.png"
    if game_id is None or not shot.exists():
        print(f"No redacted screenshot in {data / 'redacted'} for {game_id or 'any game'}, skipping the example overlay")
        return None
    boxes = [r for r in rows if r["game_id"] == game_id]
    img = Image.open(shot).convert("RGB")
    draw = ImageDraw.Draw(img)
    for r in boxes:
        draw.rectangle([int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"])], outline=BOX_COLORS[r["slot_type"]], width=2)
    pad = 12
    left = max(min(int(r["x0"]) for r in boxes) - pad, 0)
    top = max(min(int(r["y0"]) for r in boxes) - pad, 0)
    right = min(max(int(r["x1"]) for r in boxes) + pad, img.width)
    bottom = min(max(int(r["y1"]) for r in boxes) + pad, img.height)
    dest = out / "example_overlay.png"
    img.crop((left, top, right, bottom)).save(dest)
    return dest


def main() -> None:
    """Command line entry point. See the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO_DIR / "data")
    ap.add_argument("--out", type=Path, default=REPO_DIR / "sample")
    ap.add_argument("--example-game", default=None, help="game for example_overlay.png (default: the first one)")
    args = ap.parse_args()

    fresh_dir(args.out)
    rows = copy_crops(args.data, args.out)
    n_refs = copy_refs(args.data, args.out)
    for name in ("labels.csv", "augment_names.csv"):
        if (args.data / name).exists():
            shutil.copy2(args.data / name, args.out / name)
        else:
            print(f"No {args.data / name} yet, the notebook skips the parts that need it")
    overlay = example_overlay(args.data, rows, args.out, args.example_game)
    games = sorted({r["game_id"] for r in rows})
    print(f"{len(rows)} icon crops from {len(games)} games and {n_refs} reference icons copied to {args.out}")
    if overlay:
        print(f"Check {overlay} before you commit it")


if __name__ == "__main__":
    main()
