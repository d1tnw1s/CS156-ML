"""Load gold lead curves from both datasets as per minute changes.

x_t = (lead_t - lead_{t-1}) / (minutes between the two points), in thousands
of gold per minute, from blue side's point of view. Both datasets have one
point per minute plus a last point at the end of the game. A last interval
shorter than 20 seconds is dropped, since its rate is mostly noise. The first
minute is dropped too: both teams hold only starting gold, so the change is
often exactly zero (36% of ARAM games), which a Gaussian state would fit as a
spike of near zero width.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_LAST = 1 / 3  # minutes


def curves(path: Path) -> dict:
    """game -> (minutes, lead_100) arrays."""
    df = pd.read_csv(path).sort_values(["game", "minute"])
    return {g: (d["minute"].to_numpy(float), d["lead_100"].to_numpy(float)) for g, d in df.groupby("game", sort=False)}


def rates(minutes: np.ndarray, lead: np.ndarray) -> np.ndarray:
    dt = np.diff(minutes)
    with np.errstate(divide="ignore", invalid="ignore"):  # a zero-length last step gets dropped below
        x = np.diff(lead) / dt / 1000
    if len(dt) and dt[-1] < MIN_LAST:
        x = x[:-1]
    return x[1:]


def load(name: str) -> tuple[list, list[np.ndarray], dict]:
    """ids, rate sequences and raw curves for 'aram' or 'mayhem'."""
    c = curves(ROOT / "data" / name / "gold.csv")
    ids = list(c)
    return ids, [rates(*c[g]) for g in ids], c


def both_sides(seqs: list[np.ndarray]) -> list[np.ndarray]:
    """Each game from blue's and from red's point of view."""
    return list(seqs) + [-s for s in seqs]


def class_diffs(name: str, ids) -> np.ndarray:
    """Blue's class counts minus red's for each game, shape (N, 6).

    Classes come from champion_classes.py (7 classes, champions in two
    subclasses split evenly). The difference sums to zero over the 7, so
    Specialist is dropped as the reference.
    """
    import champion_classes as cc
    W = cc.class_weights(ROOT / "data" / "champion_classes.csv")
    p = pd.read_csv(ROOT / "data" / name / "players.csv")
    side = "team" if name == "aram" else "side"
    out = []
    for g in ids:
        d = p[p.game == g]
        blue = d.loc[d[side] == 100, "champion"].tolist()
        red = d.loc[d[side] == 200, "champion"].tolist()
        if len(blue) != 5 or len(red) != 5:
            raise ValueError(f"{name} game {g}: {len(blue)} blue and {len(red)} red champions")
        out.append(cc.team_difference(blue, red, W)[:6])
    return np.array(out)


CLASS_COLS = ["Controller", "Fighter", "Mage", "Marksman", "Slayer", "Tank"]  # Specialist is the reference


def both_sides_covs(covs: np.ndarray) -> np.ndarray:
    return np.vstack([covs, -covs])
