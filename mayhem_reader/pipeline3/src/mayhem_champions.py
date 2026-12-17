"""Name the ten champions in each Mayhem scoreboard, with pipeline 1's code.

Pipeline 1's cropper (../src/crop_scoreboard.py) cuts the champion portraits
out of each 점수판 screenshot, and its rendered matcher (../src/match.py,
condition 2) names them against Data Dragon's icons in ../data/refs. The
scoreboard lists my team first, and games.csv from mayhem_gold.py says which
side that was, so each champion gets a side (100 blue, 200 red).

Checks: every game must show ten different champions, and each match's
distance ratio (best over second best) is kept. Pipeline 1's worst champion
ratio on clean screenshots was 0.35.

Writes data/mayhem/players.csv: game, side, team_on_scoreboard, row,
champion, ratio.

Usage, from mayhem_reader/pipeline3, after mayhem_gold.py:
    python3 src/mayhem_champions.py
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT.parent  # mayhem_reader


def main(raw: Path = ROOT / "data" / "mayhem_raw", p1: Path = P1, out: Path = ROOT / "data" / "mayhem" / "players.csv"):
    sys.path.insert(0, str(p1 / "src"))
    import crop_scoreboard  # noqa: F401  (pipeline 1)
    import match  # pipeline 1

    games = {int(r["game"]): r for r in csv.DictReader((out.parent / "games.csv").open())}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shots, crops = tmp / "shots", tmp / "crops"
        shots.mkdir()
        for g, r in games.items():
            shutil.copyfile(raw / r["scoreboard"], shots / f"g{g:02d}_score.png")
        # pipeline 1's cropper is a script: run its main with our folders
        argv = sys.argv
        sys.argv = ["crop_scoreboard.py", "--input", str(shots), "--out", str(crops),
                    "--debug-dir", str(tmp / "debug"), "--no-redact"]
        try:
            crop_scoreboard.main()
        finally:
            sys.argv = argv
        res = match.run(crops, p1 / "data" / "refs", slots=("champion",))
    slug = {f"champion:{r['ref_id']}": r["slug"]
            for r in csv.DictReader((p1 / "data" / "refs" / "manifest.csv").open(encoding="utf-8")) if r["kind"] == "champion"}
    rows = []
    for p in res.preds:
        if p["condition"] != "rendered":
            continue
        g, team = int(p["game_id"][1:]), int(p["team"])
        mine = int(games[g]["my_side"])
        rows.append({"game": g, "side": mine if team == 1 else 300 - mine, "team_on_scoreboard": team,
                     "row": int(p["row"]), "champion": slug[p["pred_class"]], "ratio": p["ratio"]})
    rows.sort(key=lambda r: (r["game"], r["team_on_scoreboard"], r["row"]))
    problems = []
    for g in games:
        champs = [r["champion"] for r in rows if r["game"] == g]
        if len(champs) != 10 or len(set(champs)) != 10:
            problems.append(f"game {g}: {champs}")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    worst = max(r["ratio"] for r in rows)
    print(f"{len(rows)} champions in {len(games)} games -> {out}; worst ratio {worst:.3f}")
    for p in problems:
        print("  problem:", p)
    return rows, problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "mayhem_raw")
    ap.add_argument("--p1", type=Path, default=P1)
    a = ap.parse_args()
    main(a.raw, a.p1)
