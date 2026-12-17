"""Champion class table from the wiki's subclass lists.

Source: data/subclass_lists.txt, the League wiki's per subclass champion
lists as of 2026-12-17. 20 champions appear in two subclasses (Jhin is a
Catcher and a Marksman, Taric an Enchanter and a Warden). Each champion counts
as one, split evenly over its subclasses, so Jhin is half Controller and half
Marksman.

The 13 subclasses roll up into the wiki's 7 classes:
    Controller  Enchanter, Catcher
    Fighter     Juggernaut, Diver
    Mage        Burst, Battlemage, Artillery
    Marksman    Marksman
    Slayer      Assassin, Skirmisher
    Tank        Vanguard, Warden
    Specialist  Specialist

Writes data/champion_classes.csv: champion (the API's championName),
wiki_name, subclasses, and one weight column per class.

Usage, from mayhem_reader/pipeline3:
    python3 src/champion_classes.py
"""

from __future__ import annotations

import collections
import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "data" / "subclass_lists.txt"
OUT = ROOT / "data" / "champion_classes.csv"
PLAYERS = ROOT / "data" / "aram" / "players.csv"

CLASS_OF = {
    "Enchanter": "Controller", "Catcher": "Controller",
    "Juggernaut": "Fighter", "Diver": "Fighter",
    "Burst": "Mage", "Battlemage": "Mage", "Artillery": "Mage",
    "Marksman": "Marksman",
    "Assassin": "Slayer", "Skirmisher": "Slayer",
    "Vanguard": "Tank", "Warden": "Tank",
    "Specialist": "Specialist",
}
CLASSES = ["Controller", "Fighter", "Mage", "Marksman", "Slayer", "Tank", "Specialist"]
ALIAS = {"wukong": "monkeyking", "renataglasc": "renata", "nunuwillump": "nunu"}


def key(name: str) -> str:
    """Letters only, lower case: 'Kai'Sa', 'Kaisa' and 'KaiSa' all become 'kaisa'."""
    k = re.sub(r"[^a-z]", "", name.lower())
    return ALIAS.get(k, k)


def read_lists(path: Path = LISTS) -> dict[str, list[str]]:
    members, current = collections.defaultdict(list), None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            current = line.strip("[]")
            if current not in CLASS_OF:
                raise ValueError(f"unknown subclass {current}")
            continue
        for name in line.split(","):
            members[name.strip()].append(current)
    return members


def build(lists: Path = LISTS, players: Path = PLAYERS, out: Path = OUT) -> list[dict]:
    members = read_lists(lists)
    api = sorted({r["champion"] for r in csv.DictReader(players.open(encoding="utf-8"))}) if players.exists() else []
    by_key = {key(a): a for a in api}
    rows = []
    for wiki_name, subs in members.items():
        champ = by_key.get(key(wiki_name), re.sub(r"[^A-Za-z]", "", wiki_name))
        w = collections.Counter()
        for s in subs:
            w[CLASS_OF[s]] += 1 / len(subs)
        rows.append({"champion": champ, "wiki_name": wiki_name, "subclasses": "+".join(subs),
                     **{c: round(w[c], 4) for c in CLASSES}})
    missing = sorted(set(api) - {r["champion"] for r in rows})
    if missing:
        raise ValueError(f"champions in the games with no class: {missing}")
    rows.sort(key=lambda r: r["champion"])
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} champions -> {out}; {sum('+' in r['subclasses'] for r in rows)} in two subclasses")
    return rows


def class_weights(path: Path = OUT) -> dict[str, np.ndarray]:
    """key(champion) -> weight vector over CLASSES."""
    return {key(r["champion"]): np.array([float(r[c]) for c in CLASSES])
            for r in csv.DictReader(Path(path).open(encoding="utf-8"))}


def team_difference(blue: list[str], red: list[str], weights: dict[str, np.ndarray]) -> np.ndarray:
    """Blue's class counts minus red's (sums to zero)."""
    return sum(weights[key(c)] for c in blue) - sum(weights[key(c)] for c in red)


if __name__ == "__main__":
    build()
