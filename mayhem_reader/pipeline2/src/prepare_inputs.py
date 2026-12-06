"""Copy your screenshots and phone photos into the working layout with game numbers.

screenshots   sorted by file name (macOS names them by time, so earliest first) -> g01 ... g20
phone photos  sorted by file name (IMG_7519, IMG_7520, ...), 5 per game in order -> game_01_1 ...
The photo order is checked later by align_photos.py, which matches every photo against
every screenshot.
"""
from __future__ import annotations
import argparse, shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True, help="the 'Second Pipeline Images' folder")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--per-game", type=int, default=5)
    a = ap.parse_args()
    shots = sorted(p for p in (a.images / "screenshots").iterdir() if p.suffix.lower() == ".png")
    photos = sorted(p for p in (a.images / "phone photos").iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    assert len(photos) == a.per_game * len(shots), (len(shots), len(photos))
    (a.work / "data/screenshots").mkdir(parents=True, exist_ok=True); (a.work / "raw/photos").mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(shots, 1):
        shutil.copy(s, a.work / "data/screenshots" / f"g{i:02d} score.png")
    for j, p in enumerate(photos):
        shutil.copy(p, a.work / "raw/photos" / f"game_{j // a.per_game + 1:02d}_{j % a.per_game + 1}.jpeg")
    print(f"{len(shots)} screenshots, {len(photos)} photos copied into {a.work}")

if __name__ == "__main__":
    main()
