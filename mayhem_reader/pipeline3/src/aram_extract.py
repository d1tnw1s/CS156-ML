"""Turn raw ARAM games into four anonymized tables.

Reads data/aram_raw/*.json.gz from riot_crawl.py and writes data/aram/:
    games.csv    one row per game: patch, length, winning team
    players.csv  one row per player: champion, team, result, end of game stats
    gold.csv     one row per game minute: each team's total gold and the lead
    kills.csv    one row per champion kill: time, map position, champions

No names, Riot IDs or PUUIDs survive. Games get a short hash in place of
the match ID. These tables are safe to commit; the raw files are not.

Usage, from mayhem_reader/pipeline3:
    python src/aram_extract.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "aram_raw"
OUT = ROOT / "data" / "aram"

PLAYER_STATS = {
    "level": "champLevel",
    "kills": "kills",
    "deaths": "deaths",
    "assists": "assists",
    "damage_to_champions": "totalDamageDealtToChampions",
    "damage_taken": "totalDamageTaken",
    "healing": "totalHeal",
    "shielding": "totalDamageShieldedOnTeammates",
    "cc_time": "timeCCingOthers",
    "gold_earned": "goldEarned",
}


def game_key(match_id: str) -> str:
    return hashlib.sha256(match_id.encode()).hexdigest()[:10]


def patch(version: str) -> str:
    return ".".join(version.split(".")[:2])


def extract_game(game: dict) -> dict:
    match, timeline = game["match"], game["timeline"]
    info = match["info"]
    key = game_key(match["metadata"]["matchId"])
    team_of, champ_of = {}, {}
    players = []
    winner = None
    for p in info["participants"]:
        pid = p["participantId"]
        team_of[pid], champ_of[pid] = p["teamId"], p["championName"]
        if p["win"]:
            winner = p["teamId"]
        row = {"game": key, "team": p["teamId"], "win": int(p["win"]),
               "champion": p["championName"], "champion_id": p["championId"]}
        row.update({name: p.get(field, "") for name, field in PLAYER_STATS.items()})
        players.append(row)

    gold, kills = [], []
    for frame in timeline["info"]["frames"]:
        totals = {100: 0, 200: 0}
        for pid, pf in frame["participantFrames"].items():
            totals[team_of[int(pid)]] += pf["totalGold"]
        gold.append({"game": key, "minute": round(frame["timestamp"] / 60000, 2),
                     "gold_100": totals[100], "gold_200": totals[200],
                     "lead_100": totals[100] - totals[200]})
        for ev in frame.get("events", []):
            if ev.get("type") != "CHAMPION_KILL":
                continue
            victim, killer = ev["victimId"], ev.get("killerId", 0)
            pos = ev.get("position", {})
            kills.append({"game": key, "t_s": round(ev["timestamp"] / 1000, 1),
                          "x": pos.get("x", ""), "y": pos.get("y", ""),
                          "victim_team": team_of[victim], "victim": champ_of[victim],
                          "killer": champ_of.get(killer, "none"),
                          "assists": len(ev.get("assistingParticipantIds", []))})

    games = {"game": key, "patch": patch(info["gameVersion"]),
             "duration_s": info["gameDuration"], "winner": winner,
             "map_id": info.get("mapId", "")}
    return {"games": [games], "players": players, "gold": gold, "kills": kills}


def write(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(raw: Path = RAW, out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tables = {"games": [], "players": [], "gold": [], "kills": []}
    files = sorted(raw.glob("*.json.gz"))
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            part = extract_game(json.load(f))
        for name, rows in part.items():
            tables[name].extend(rows)
    for name, rows in tables.items():
        write(rows, out / f"{name}.csv")
    counts = {name: len(rows) for name, rows in tables.items()}
    print(f"{len(files)} raw games -> {counts} in {out}")
    return counts


if __name__ == "__main__":
    main()
