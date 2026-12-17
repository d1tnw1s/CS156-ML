"""Copy Mayhem screenshots into data/mayhem_raw in capture order.

Screenshots are taken as pairs, 점수판 first and then 개요, so capture order
keeps each pair together. File names don't sort in capture order on macOS
("2.50 pm" comes before "5.14 am"), so files are ordered by modification
time, which is when the screenshot was taken. They're numbered f01, f02, ...,
and a file already copied with the same size is skipped.

Usage, from mayhem_reader/pipeline3:
    python3 src/collect_shots.py ~/Documents/pipeline3photos
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collect(src: Path, dst: Path = ROOT / "data" / "mayhem_raw") -> int:
    files = sorted((p for p in src.iterdir() if p.suffix.lower() == ".png"), key=lambda p: p.stat().st_mtime)
    if len(files) % 2:
        raise SystemExit(f"{len(files)} screenshots: expected pairs of 점수판 + 개요")
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for i, p in enumerate(files, 1):
        out = dst / f"f{i:02d}.png"
        if out.exists() and out.stat().st_size == p.stat().st_size:
            continue
        shutil.copyfile(p, out)
        copied += 1
    print(f"{len(files) // 2} games, {copied} files copied to {dst}")
    return copied


if __name__ == "__main__":
    collect(Path(sys.argv[1]).expanduser())
