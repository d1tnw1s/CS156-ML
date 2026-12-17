"""Read the 챔피언 골드 graph off a Mayhem 개요 screenshot.

The graph plots blue side's gold minus red side's, with one dot per minute
and a last dot at the end of the game. That is the same quantity as
lead_100 in the API tables, so the two datasets line up.

Steps
1. Gridlines are the rows that run brighter than the background across the
   plot. The zero line is the brightest.
2. Tesseract reads each gridline's label (6K, 1.5K, 500). Labels below zero
   are negative. A straight line fitted through (row, value) turns pixels
   into gold. The scale changes from game to game, so this runs per image.
3. Dots are found by colour (blue, red, and the beige start dot). An opening
   with a disk wider than the connecting line keeps the dots and drops the
   line.
4. Dot k sits at minute k, and the last dot at the game's length, which
   Tesseract reads from the header (25:46). The dot spacing gives a second
   estimate of the length, and the two must agree.

Usage, from mayhem_reader/pipeline3:
    python3 src/mayhem_gold.py            # all pairs in data/mayhem_raw
"""

from __future__ import annotations

import csv
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "mayhem_raw"
OUT = ROOT / "data" / "mayhem"
CHECK = ROOT / "data" / "mayhem_check"

# Layout at the 2546 x 1424 capture size, scaled for other sizes.
REF_W = 2546
PLOT_X = (125, 1395)       # columns the gridlines span
LABEL_X = (40, 128)        # y axis labels
DOT_X = (100, 1400)
HEADER = (180, 236, 1100, 280)  # the line with map, mode, length and date

TEMPLATES = ROOT / "data" / "templates"
RESULT_BOX = (180, 185, 300, 245)      # 승리 / 패배
TEAM_GOLD = {1: (930, 462, 1080, 508), 2: (930, 898, 1080, 944)}  # team gold totals on 점수판
MY_NAME = {1: (560, 850), 2: (990, 1280)}  # rows of each team block; your name is gold

# Anchors: where each template sits in the 2546 x 1424 reference capture.
# Other capture sizes (a window capture with the client's top bar, say) are
# found at their own scale and warped onto the reference frame first.
ANCHORS = {"overview": ("gold_title.png", (62, 452)), "scoreboard": ("team1_label.png", (60, 468))}

DOT_COLORS = {  # BGR fill colours sampled from the client
    "blue": (178, 134, 87),
    "red": (72, 57, 211),
    "start": (150, 191, 202),
}


def tesseract(img: np.ndarray, psm: int = 7, whitelist: str = "0123456789.K") -> str:
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        cv2.imwrite(f.name, gray)
        out = subprocess.run(["tesseract", f.name, "-", "--psm", str(psm),
                              "-c", f"tessedit_char_whitelist={whitelist}"],
                             capture_output=True, text=True).stdout
    return out.strip()


def label_value(text: str) -> float | None:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(K?)", text.replace(" ", ""))
    if not m:
        return None
    return float(m.group(1)) * (1000 if m.group(2) else 1)


def normalize(im: np.ndarray, kind: str) -> np.ndarray:
    """Find the anchor at any scale and warp the capture onto the reference layout."""
    name, (rx, ry) = ANCHORS[kind]
    tpl = cv2.cvtColor(cv2.imread(str(TEMPLATES / name)), cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gray = gray[: gray.shape[0] * 3 // 4, : gray.shape[1] // 2]  # both anchors sit in the top left

    def search(img, scales, f):
        best = (-1, 1.0, 0, 0)
        for scale in scales:
            t = cv2.resize(tpl, None, fx=scale * f, fy=scale * f, interpolation=cv2.INTER_AREA)
            if t.shape[0] < 8 or t.shape[0] >= img.shape[0] or t.shape[1] >= img.shape[1]:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED))
            if score > best[0]:
                best = (score, scale, x / f, y / f)
        return best

    # coarse at quarter size, then fine at full size near the coarse answer
    f = 0.25
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    _, s0, _, _ = search(small, np.arange(0.45, 1.50, 0.03), f)
    best = search(gray, np.arange(s0 - 0.03, s0 + 0.031, 0.005), 1.0)
    score, scale, x, y = best
    if score < 0.7:
        raise ValueError(f"can't find the {kind} layout (best match {score:.2f})")
    m = np.float32([[1 / scale, 0, rx - x / scale], [0, 1 / scale, ry - y / scale]])
    return cv2.warpAffine(im, m, (REF_W, 1424), flags=cv2.INTER_CUBIC)


def gridlines(im: np.ndarray, s: float) -> list[int]:
    x0, x1 = int(PLOT_X[0] * s), int(PLOT_X[1] * s)
    band = im[:, x0:x1].astype(float).mean(axis=2)
    # a gridline row is brighter than the rows 4 px above and below over most of the width
    up, dn = np.roll(band, 4, axis=0), np.roll(band, -4, axis=0)
    frac = ((band > up + 12) & (band > dn + 12)).mean(axis=1)
    rows = [y for y in range(int(450 * s), int(1150 * s)) if frac[y] > 0.5]
    merged = []
    for y in rows:
        if merged and y - merged[-1][-1] <= 2:
            merged[-1].append(y)
        else:
            merged.append([y])
    return [int(round(np.mean(g))) for g in merged]


def scale(im: np.ndarray, s: float):
    """Fit gold = a + b * row from the labelled gridlines."""
    lines = gridlines(im, s)
    if len(lines) < 3:
        raise ValueError(f"found {len(lines)} gridlines")
    x0, x1 = int(LABEL_X[0] * s), int(LABEL_X[1] * s)
    bright = [im[y - 1:y + 2, int(PLOT_X[0] * s):int(PLOT_X[1] * s)].mean() for y in lines]
    zero = lines[int(np.argmax(bright))]
    pts, texts = [], []
    for y in lines:
        text = tesseract(im[y - int(18 * s):y + int(18 * s), x0:x1])
        v = label_value(text)
        texts.append(text)
        if v is None:
            continue
        pts.append((y, v if y <= zero else -v))
    pts = np.array(pts, float)
    if len(pts) < 3:
        raise ValueError(f"read only {len(pts)} labels: {texts}")
    b, a = np.polyfit(pts[:, 0], pts[:, 1], 1)
    resid = pts[:, 1] - (a + b * pts[:, 0])
    step = np.median(np.abs(np.diff(pts[:, 1])))
    bad = np.abs(resid) > 0.2 * step
    if bad.any():  # one misread label: drop it and refit
        keep = ~bad
        if keep.sum() < 3:
            raise ValueError(f"labels don't line up: {texts}")
        b, a = np.polyfit(pts[keep, 0], pts[keep, 1], 1)
    return a, b, zero, lines, texts


def dots(im: np.ndarray, s: float, top: int, bottom: int):
    x0, x1 = int(DOT_X[0] * s), int(DOT_X[1] * s)
    roi = im[top - int(70 * s):bottom + int(70 * s), x0:x1].astype(int)
    found = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(9 * s)),) * 2)
    for name, bgr in DOT_COLORS.items():
        dist = np.abs(roi - np.array(bgr)).sum(axis=2)
        mask = (dist < 60).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= 20 * s * s:
                cx, cy = cent[i]
                found.append((cx + x0, cy + top - int(70 * s), name))
    found.sort()
    merged = []
    for d in found:  # a dot split in two by antialiasing
        if merged and abs(d[0] - merged[-1][0]) < 6 * s:
            continue
        merged.append(d)
    return merged


def game_length(im: np.ndarray, s: float, near: int | None = None) -> int | None:
    x0, y0, x1, y1 = (int(v * s) for v in HEADER)
    text = tesseract(im[y0:y1, x0:x1], whitelist="0123456789:/")
    # Korean text around the length reads as stray digits, so take the
    # mm:ss that sits right before the date (2026/12/13)
    m = re.search(r"(\d{1,2}):(\d{2})(?=\d{0,4}\s?20\d\d/)", text)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def read_graph(path: Path, check_dir: Path | None = None) -> dict:
    im = normalize(cv2.imread(str(path)), "overview")
    s = 1.0
    a, b, zero, lines, labels = scale(im, s)
    pts = dots(im, s, lines[0], lines[-1])
    if len(pts) < 3 or pts[0][2] != "start":
        raise ValueError(f"{path.name}: start dot not found ({len(pts)} dots)")
    xs = np.array([p[0] for p in pts])
    gaps = np.diff(xs)
    minute_px = np.median(gaps[:-1])
    if np.abs(gaps[:-1] - minute_px).max() > 0.15 * minute_px:
        raise ValueError(f"{path.name}: uneven dot spacing {gaps.round(1).tolist()}")
    length_from_dots = round((len(pts) - 2) * 60 + 60 * gaps[-1] / minute_px)
    # The dot spacing gives the length to a second or two. The header's mm:ss
    # is a soft check only: Tesseract often reads the separators as digits.
    length = length_from_dots
    header = game_length(im, s)
    header_ok = header is not None and abs(header - length) <= 5
    times = [60 * k for k in range(len(pts) - 1)] + [length]
    if times[-1] <= times[-2]:  # game ended right on a minute
        times[-1] = times[-2] + 1
    lead = [round(a + b * p[1]) for p in pts]
    lead[0] = 0
    if check_dir is not None:
        check_dir.mkdir(parents=True, exist_ok=True)
        vis = im.copy()
        for y in lines:
            cv2.line(vis, (int(PLOT_X[0] * s), y), (int(PLOT_X[1] * s), y), (0, 255, 255) if y == zero else (0, 160, 255), 1)
        for (x, y, _), v in zip(pts, lead):
            cv2.circle(vis, (int(x), int(y)), int(11 * s), (0, 255, 0), 2)
            cv2.putText(vis, f"{v / 1000:.1f}", (int(x) - 20, int(y) - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (0, 255, 0), 1)
        cv2.imwrite(str(check_dir / f"{path.stem}_gold.jpg"), vis[int(420 * s):int(1160 * s), :int(1420 * s)])
    return {"length_s": length, "header_ok": header_ok, "labels": labels, "minutes": times, "lead_100": lead,
            "step": float(np.median(np.abs(np.diff([label_value(t) or 0 for t in labels])))) if labels else None}


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(float) - a.mean(), b.astype(float) - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def read_scoreboard(path: Path) -> dict:
    """Team gold totals, which block your gold name is in, and 승리 or 패배."""
    im = normalize(cv2.imread(str(path)), "scoreboard")
    gold = {}
    for team, (x0, y0, x1, y1) in TEAM_GOLD.items():
        text = tesseract(im[y0:y1, x0:x1], whitelist="0123456789,").replace(",", "")
        if not text.isdigit():
            raise ValueError(f"{path.name}: team {team} gold read as {text!r}")
        gold[team] = int(text)
    yellow = {}
    for team, (y0, y1) in MY_NAME.items():
        r = im[y0:y1, 290:520].astype(int)
        yellow[team] = int(((r[:, :, 2] > 170) & (r[:, :, 1] > 130) & (r[:, :, 0] < 110)).sum())
    if yellow[1] < 200 or yellow[2] > 50:
        raise ValueError(f"{path.name}: can't find your name in team 1 ({yellow})")
    x0, y0, x1, y1 = RESULT_BOX
    head = im[y0:y1, x0:x1]
    win = _corr(head, cv2.imread(str(TEMPLATES / "result_win.png")))
    loss = _corr(head, cv2.imread(str(TEMPLATES / "result_loss.png")))
    if max(win, loss) < 0.5 or abs(win - loss) < 0.15:
        raise ValueError(f"{path.name}: header matches neither 승리 nor 패배 ({win:.2f}, {loss:.2f})")
    return {"my_team_gold": gold[1], "their_team_gold": gold[2], "my_result": "win" if win > loss else "loss"}


def pairs(raw: Path = RAW):
    files = sorted(raw.glob("*.png"))
    if len(files) % 2:
        raise ValueError(f"{len(files)} screenshots, expected pairs of scoreboard + 개요")
    return [(i // 2 + 1, files[i], files[i + 1]) for i in range(0, len(files), 2)]


def main(raw: Path = RAW, out: Path = OUT, check: Path = CHECK):
    out.mkdir(parents=True, exist_ok=True)
    rows, games, problems = [], [], []
    for game, score_png, overview_png in pairs(raw):
        try:
            g = read_graph(overview_png, check)
        except ValueError as e:
            problems.append(f"game {game}: {e}")
            continue
        try:
            sb = read_scoreboard(score_png)
        except ValueError as e:
            problems.append(f"game {game}: {e}")
            continue
        # The scoreboard lists your team first; the graph is blue minus red.
        mine = sb["my_team_gold"] - sb["their_team_gold"]
        final = g["lead_100"][-1]
        if abs(abs(final) - abs(mine)) > max(60, 0.02 * abs(mine)) or abs(mine) < 30:
            problems.append(f"game {game}: graph ends at {final}, scoreboard gap is {mine}")
            continue
        my_side = 100 if (final > 0) == (mine > 0) else 200
        winner = my_side if sb["my_result"] == "win" else 300 - my_side
        games.append({"game": game, "scoreboard": score_png.name, "overview": overview_png.name,
                      "length_s": g["length_s"], "header_length_ok": int(g["header_ok"]), "points": len(g["minutes"]),
                      "final_lead_100": final, "scoreboard_gap": abs(mine), "my_side": my_side,
                      "my_result": sb["my_result"], "winner": winner})
        rows += [{"game": game, "t_s": t, "minute": round(t / 60, 2), "lead_100": v}
                 for t, v in zip(g["minutes"], g["lead_100"])]
    for name, data in (("gold", rows), ("games", games)):
        if data:
            with (out / f"{name}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print(f"{len(games)} games read, {len(rows)} gold points -> {out}")
    for p in problems:
        print("  problem:", p)
    return games, problems


if __name__ == "__main__":
    main()
