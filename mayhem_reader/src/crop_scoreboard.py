"""Cut ARAM Mayhem post game scoreboards into icon crops.

Input:  every screenshot in data/screenshots. File names don't matter. The script reads
        which tab is open, crops the 점수판 (scoreboard) shots and skips the stats shots.
        The game ID comes from the file name, so "game 3-1.png" becomes game_3.
Output: for every game
    data/crops/<game_id>/t<team>_r<row>_<slot>.png   140 icon crops + text crops
    data/crops/index.csv                               one row per crop
    data/crops/games.csv                               one row per scoreboard screenshot
    debug/<game_id>_overlay.png                        every box drawn on the screenshot
    debug/<game_id>_sheet.png                          all icon crops in one grid
    data/redacted/<game_id>_score.png                  copy with player names pixelated

How it works
1. Find the tab bar (a fixed piece of UI) with template matching. Its position and
   scale tell us how this screenshot differs from the calibration screenshot.
2. Read which tab is open from the bright underline under it.
3. Map every box in layout.json into the screenshot and cut it out. Crops are
   resized back to calibration size, so every crop of a slot type has the same shape.
4. Cheap pixel rules add metadata the matcher will need later:
     empty slot      -> low pixel spread inside the slot
     augment frame   -> median color of the 2 px frame (gray or purple so far)
     which row is me -> share of gold colored pixels in the name and level text
5. Sanity check: the item strip's left border has one flat color in every row.
   If those pixels drift from it, alignment failed and the script says so.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
ICON_TYPES = ("spell", "champion", "augment", "item")
BOX_COLORS = {"spell": (0, 220, 255), "champion": (255, 0, 255), "augment": (0, 255, 0),
              "item": (255, 140, 0), "text": (255, 255, 255), "anchor": (255, 255, 0)}


# ---------------------------------------------------------------- alignment

@dataclass
class Alignment:
    score: float   # normalized cross correlation of the anchor match, 1.0 is perfect
    scale: float   # screenshot pixels per calibration pixel
    ax: int        # top left corner of the anchor in this screenshot
    ay: int
    cal_ax: int    # top left corner of the anchor in the calibration screenshot
    cal_ay: int

    def box(self, x0: float, y0: float, w: float, h: float) -> tuple[int, int, int, int]:
        """Map a calibration box to (x0, y0, x1, y1) in this screenshot."""
        nx0 = self.ax + self.scale * (x0 - self.cal_ax)
        ny0 = self.ay + self.scale * (y0 - self.cal_ay)
        return (int(round(nx0)), int(round(ny0)),
                int(round(nx0 + self.scale * w)), int(round(ny0 + self.scale * h)))


def _match(gray: np.ndarray, template: np.ndarray, scale: float):
    """Normalized cross correlation of the (rescaled) template over the screenshot.

    Both images get a light blur first, so small rendering differences at other
    capture sizes don't sink the score.
    """
    t = template if scale == 1.0 else cv2.resize(
        template, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if t.shape[0] >= gray.shape[0] or t.shape[1] >= gray.shape[1]:
        return -1.0, (0, 0)
    res = cv2.matchTemplate(cv2.GaussianBlur(gray, (3, 3), 0), cv2.GaussianBlur(t, (3, 3), 0),
                            cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return float(score), loc


def find_anchor(gray: np.ndarray, template: np.ndarray, layout: dict) -> Alignment:
    """Locate the tab bar. Try the calibration scale first, then search other scales."""
    cal_ax, cal_ay = layout["anchor"]["box"][:2]
    score, loc = _match(gray, template, 1.0)
    best = (score, 1.0, loc)
    if score < 0.9:  # different capture size, search coarse then fine
        for s in np.arange(0.40, 2.51, 0.05):
            cand = _match(gray, template, round(float(s), 3))
            if cand[0] > best[0]:
                best = (cand[0], round(float(s), 3), cand[1])
        for s in np.arange(best[1] - 0.04, best[1] + 0.041, 0.01):
            cand = _match(gray, template, round(float(s), 3))
            if cand[0] > best[0]:
                best = (cand[0], round(float(s), 3), cand[1])
    score, scale, (ax, ay) = best
    return Alignment(score, scale, ax, ay, cal_ax, cal_ay)


def active_tab(rgb: np.ndarray, al: Alignment, layout: dict) -> str:
    """The open tab has a bright underline. Return the tab whose underline is brightest."""
    tabs = layout["tabs"]
    y, h = tabs["underline_y"], tabs["underline_h"]
    brightness = {}
    for name, (x0, x1) in tabs["spans"].items():
        bx = al.box(x0, y, x1 - x0, h)
        brightness[name] = float(rgb[bx[1]:max(bx[3], bx[1] + 1), bx[0]:bx[2]].mean())
    return max(brightness, key=brightness.get)


@dataclass
class Shot:
    path: Path
    rgb: np.ndarray
    al: Alignment
    tab: str | None   # None when the tab bar wasn't found


def inspect(path: Path, template: np.ndarray, layout: dict) -> Shot:
    """Load a screenshot, align it to the calibration layout and read the open tab."""
    rgb = np.array(Image.open(path).convert("RGB"))
    al = find_anchor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), template, layout)
    tab = active_tab(rgb, al, layout) if al.score >= layout["anchor"]["min_score"] else None
    return Shot(path, rgb, al, tab)


# ---------------------------------------------------------------- naming

_WORD_SUFFIX = re.compile(r"[\s_\-]*(score|scoreboard|stats([\s_\-]*(top|bottom))?)$", re.IGNORECASE)
_NUM_SUFFIX = re.compile(r"[\s_\-]+\d+$")


def game_id_from(stem: str) -> str:
    """'game 3-1' -> 'game_3', '20261007a_score' -> '20261007a', 'game12' -> 'game12'."""
    base = _WORD_SUFFIX.sub("", stem)
    if base == stem:
        base = _NUM_SUFFIX.sub("", stem)
    gid = re.sub(r"[^0-9A-Za-z]+", "_", base or stem).strip("_").lower()
    return gid or "game"


def natural_key(path: Path):
    """Sort 'game 2' before 'game 10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


# ---------------------------------------------------------------- pixel rules

def gold_fraction(rgb: np.ndarray) -> float:
    """Share of pixels with the client's gold text color (your own row is drawn in gold)."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return float(((r > 170) & (g > 120) & (b < 120) & (r - b > 80)).mean())


def frame_color(crop: np.ndarray, px: int, palette: dict) -> tuple[str, tuple[int, int, int]]:
    """Median color of the augment frame, named by the closest known frame color.

    Colors are compared as chromaticity (each channel divided by the channel sum), so a
    frame that got darker from resizing still matches its hue.
    """
    ring = np.concatenate([crop[:px].reshape(-1, 3), crop[-px:].reshape(-1, 3),
                           crop[:, :px].reshape(-1, 3), crop[:, -px:].reshape(-1, 3)]).astype(float)
    med = np.median(ring, axis=0)

    def chroma(c):
        c = np.asarray(c, dtype=float)
        return c / max(c.sum(), 1.0)

    name, dist = min(((n, float(np.linalg.norm(chroma(med) - chroma(c)))) for n, c in palette.items()),
                     key=lambda t: t[1])
    return (name if dist < 0.06 else "other"), tuple(int(v) for v in med)


def is_empty(crop: np.ndarray, threshold: float, inset: int = 0) -> tuple[bool, float]:
    """An empty slot is nearly flat. Returns (empty, pixel standard deviation)."""
    inner = crop[inset:crop.shape[0] - inset, inset:crop.shape[1] - inset]
    spread = float(inner.std())
    return spread < threshold, spread


# ---------------------------------------------------------------- main work

def cut(rgb: np.ndarray, box: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    """Cut a box and resize it to the calibration size (w, h)."""
    x0, y0, x1, y1 = box
    h_img, w_img = rgb.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > w_img or y1 > h_img:
        raise ValueError(f"box {box} falls outside the screenshot ({w_img}x{h_img}). "
                         "Was the scoreboard cut off when you captured it?")
    crop = rgb[y0:y1, x0:x1]
    if crop.shape[1] != size[0] or crop.shape[0] != size[1]:
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    return crop


def slot_boxes(layout: dict) -> list[tuple[str, list[list[int]]]]:
    """Every box cut from one player row: icon slots first, then the text fields."""
    return list(layout["slots"].items()) + [(k, [v]) for k, v in layout["text"].items()]


def crop_record(game_id: str, team: str, r: int, slot_type: str, i: int, name: str,
                sbox: tuple[int, int, int, int], crop: np.ndarray, layout: dict) -> dict:
    """One index.csv row, with the cheap pixel rules for empty slots and augment frames."""
    fpx = layout["augment_frame_px"]
    rec = {"game_id": game_id, "team": int(team), "row": r + 1,
           "slot_type": slot_type, "slot_index": i, "crop_file": f"{game_id}/{name}",
           "x0": sbox[0], "y0": sbox[1], "x1": sbox[2], "y1": sbox[3],
           "is_empty": "", "spread": "", "frame_color": "", "frame_rgb": ""}
    if slot_type in ICON_TYPES:
        empty, spread = is_empty(crop, layout["empty_std_threshold"], inset=fpx if slot_type == "augment" else 0)
        rec["is_empty"], rec["spread"] = int(empty), round(spread, 1)
    if slot_type == "augment":
        fname, frgb = frame_color(crop, fpx, layout["frame_colors"])
        rec["frame_color"], rec["frame_rgb"] = fname, "%d,%d,%d" % frgb
    return rec


def row_gold(rgb: np.ndarray, al: Alignment, layout: dict, top: int) -> float:
    """Gold text share in a row's name and level boxes. Your own row is drawn in gold."""
    nb, lb = layout["name_box"], layout["text"]["level"]
    return max(gold_fraction(cut(rgb, al.box(nb[0], top + nb[1], nb[2], nb[3]), (nb[2], nb[3]))),
               gold_fraction(cut(rgb, al.box(lb[0], top + lb[1], lb[2], lb[3]), (lb[2], lb[3]))))


def border_error(rgb: np.ndarray, al: Alignment, layout: dict, top: int) -> float:
    """Mean color distance between the item strip's left border and its known flat color."""
    bx = layout["item_border"]["x"]
    ib = cut(rgb, al.box(bx[0], top + 8, bx[1] - bx[0] + 1, 32), (bx[1] - bx[0] + 1, 32))
    return float(np.abs(ib.reshape(-1, 3).mean(0) - layout["item_border"]["color"]).mean())


def crop_player_row(rgb: np.ndarray, al: Alignment, layout: dict, game_id: str, team: str, r: int,
                    game_dir: Path, draw: ImageDraw.ImageDraw) -> list[dict]:
    """Cut and save every box of one player row, draw the boxes on the overlay, return index rows."""
    top = layout["team_row_tops"][team] + r * layout["row_pitch"]
    tag = f"t{team}_r{r + 1}"
    records = []
    for slot_type, boxes in slot_boxes(layout):
        for i, (x0, dy, w, h) in enumerate(boxes, start=1):
            sbox = al.box(x0, top + dy, w, h)
            crop = cut(rgb, sbox, (w, h))
            name = f"{tag}_{slot_type}{i}.png" if len(boxes) > 1 else f"{tag}_{slot_type}.png"
            Image.fromarray(crop).save(game_dir / name)
            records.append(crop_record(game_id, team, r, slot_type, i, name, sbox, crop, layout))
            draw.rectangle(sbox, outline=BOX_COLORS.get(slot_type, BOX_COLORS["text"]), width=2)
    return records


def mark_me(rows: list[dict], gold_by_row: dict[str, float], layout: dict) -> tuple[str, float]:
    """Set is_me and is_ally on every row. You are the row with the most gold text, if it clears the bar.

    Returns your row tag ("" when not found) and its gold share.
    """
    me_tag, me_gold = max(gold_by_row.items(), key=lambda t: t[1])
    if me_gold < layout["me_gold_threshold"]:
        me_tag = ""
    me_team = int(me_tag[1]) if me_tag else None
    for rec in rows:
        rec["is_me"] = int(bool(me_tag) and f"t{rec['team']}_r{rec['row']}" == me_tag)
        rec["is_ally"] = "" if me_team is None else int(rec["team"] == me_team)
    return me_tag, me_gold


def game_summary(shot: Shot, game_id: str, rows: list[dict], border_err: list[float],
                 me_tag: str, me_gold: float) -> dict:
    """One games.csv row: alignment, the border check, your row and slot counts."""
    al = shot.al
    icons = [r for r in rows if r["slot_type"] in ICON_TYPES]
    return {"game_id": game_id, "screenshot": shot.path.name, "anchor_score": round(al.score, 3),
            "scale": al.scale, "anchor_x": al.ax, "anchor_y": al.ay,
            "border_err": round(max(border_err), 1), "me": me_tag, "me_gold": round(me_gold, 3),
            "n_icon_slots": len(icons),
            "n_empty": sum(int(r["is_empty"]) for r in icons),
            "n_purple_frames": sum(r["frame_color"] == "purple" for r in icons),
            "n_other_frames": sum(r["frame_color"] == "other" for r in icons)}


def process(shot: Shot, game_id: str, layout: dict, out_dir: Path,
            debug_dir: Path, redact_dir: Path | None) -> tuple[dict, list[dict]]:
    """Crop one scoreboard screenshot. Returns a games.csv row and the index.csv rows."""
    rgb, al = shot.rgb, shot.al
    game_dir = out_dir / game_id
    game_dir.mkdir(parents=True, exist_ok=True)
    overlay = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(al.box(*layout["anchor"]["box"]), outline=BOX_COLORS["anchor"], width=3)

    rows, border_err, gold_by_row = [], [], {}
    for team, top0 in layout["team_row_tops"].items():
        for r in range(layout["rows_per_team"]):
            top = top0 + r * layout["row_pitch"]
            gold_by_row[f"t{team}_r{r + 1}"] = row_gold(rgb, al, layout, top)
            border_err.append(border_error(rgb, al, layout, top))
            rows += crop_player_row(rgb, al, layout, game_id, team, r, game_dir, draw)
    me_tag, me_gold = mark_me(rows, gold_by_row, layout)

    # header (result, map, mode, duration, date) for OCR in pipeline 2
    hb = layout["header_box"]
    Image.fromarray(cut(rgb, al.box(*hb), (hb[2], hb[3]))).save(game_dir / "header.png")

    debug_dir.mkdir(parents=True, exist_ok=True)
    overlay.save(debug_dir / f"{game_id}_overlay.png")
    contact_sheet(rows, out_dir, debug_dir / f"{game_id}_sheet.png")
    if redact_dir is not None:
        redact(rgb, al, layout).save(redact_dir / f"{game_id}_score.png")
    return game_summary(shot, game_id, rows, border_err, me_tag, me_gold), rows


def contact_sheet(rows: list[dict], out_dir: Path, dest: Path, zoom: int = 2) -> None:
    """One line per player: spells, champion, augments, items. Gold bar marks you, red X marks empty."""
    icons = [r for r in rows if r["slot_type"] in ICON_TYPES]
    players = sorted({(r["team"], r["row"]) for r in icons})
    cell, pad = 66 * zoom, 6
    per_row = max(sum(1 for r in icons if (r["team"], r["row"]) == p) for p in players)
    sheet = Image.new("RGB", (per_row * (cell + pad) + 20, len(players) * (cell + pad) + pad), (20, 20, 28))
    d = ImageDraw.Draw(sheet)
    for pi, p in enumerate(players):
        y = pad + pi * (cell + pad)
        mine = [r for r in icons if (r["team"], r["row"]) == p]
        if mine and mine[0].get("is_me"):
            d.rectangle((0, y, 8, y + cell), fill=(240, 190, 60))
        for ci, rec in enumerate(mine):
            im = Image.open(out_dir / rec["crop_file"])
            im = im.resize((im.width * zoom, im.height * zoom), Image.NEAREST)
            x = 20 + ci * (cell + pad)
            sheet.paste(im, (x, y))
            if rec["is_empty"] == 1:
                d.line((x, y, x + im.width, y + im.height), fill=(230, 60, 60), width=3)
                d.line((x, y + im.height, x + im.width, y), fill=(230, 60, 60), width=3)
    sheet.save(dest)


def redact(rgb: np.ndarray, al: Alignment, layout: dict) -> Image.Image:
    """Pixelate every player name so the screenshot can go in a public repo."""
    out = rgb.copy()
    nb = layout["name_box"]
    for top0 in layout["team_row_tops"].values():
        for r in range(layout["rows_per_team"]):
            x0, y0, x1, y1 = al.box(nb[0], top0 + r * layout["row_pitch"] + nb[1], nb[2], nb[3])
            block = out[y0:y1, x0:x1]
            small = cv2.resize(block, (max(1, block.shape[1] // 14), max(1, block.shape[0] // 14)),
                               interpolation=cv2.INTER_AREA)
            out[y0:y1, x0:x1] = cv2.resize(small, (block.shape[1], block.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)
    return Image.fromarray(out)


def write_csv(path: Path, records: list[dict]) -> None:
    """Write dict rows to CSV with the first row's keys as columns. Skips empty lists."""
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def load_layout() -> tuple[dict, np.ndarray]:
    """The calibration layout (src/layout.json) and the tab bar template as grayscale."""
    layout = json.loads((SRC_DIR / "layout.json").read_text(encoding="utf-8"))
    template = cv2.cvtColor(np.array(Image.open(SRC_DIR / layout["anchor"]["file"]).convert("RGB")),
                            cv2.COLOR_RGB2GRAY)
    return layout, template


def unique_game_id(path: Path, used_ids: set[str]) -> str:
    """Game ID from the file name, with a suffix when two scoreboards map to the same name."""
    game_id = base = game_id_from(path.stem)
    n = 2
    while game_id in used_ids:
        game_id, n = f"{base}_{n}", n + 1
    used_ids.add(game_id)
    return game_id


def warnings_for(path: Path, game: dict) -> list[str]:
    """Plain language problems with one cropped scoreboard."""
    warn = []
    if path.suffix.lower() != ".png":
        warn.append("JPG changes pixels, PNG works best")
    if game["scale"] < 0.75:
        warn.append(f"small capture (scale {game['scale']}), thin frames blur, full size works best")
    if game["border_err"] > 20:
        warn.append("border check failed, open the overlay and make sure the boxes sit on the icons")
    if not game["me"]:
        warn.append("could not find your gold row")
    if game["n_other_frames"]:
        warn.append(f"{game['n_other_frames']} augment frames have a new color")
    return warn


def main() -> None:
    """Command line entry point. See the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=REPO_DIR / "data" / "screenshots")
    ap.add_argument("--out", type=Path, default=REPO_DIR / "data" / "crops")
    ap.add_argument("--debug-dir", type=Path, default=REPO_DIR / "debug")
    ap.add_argument("--redact-dir", type=Path, default=REPO_DIR / "data" / "redacted")
    ap.add_argument("--no-redact", action="store_true")
    args = ap.parse_args()

    layout, template = load_layout()
    files = sorted((p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
    if not files:
        raise SystemExit(f"No screenshots found in {args.input}")
    args.out.mkdir(parents=True, exist_ok=True)
    redact_dir = None if args.no_redact else args.redact_dir
    if redact_dir is not None:
        redact_dir.mkdir(parents=True, exist_ok=True)

    games, all_rows, failed, other_tabs, used_ids = [], [], [], {}, set()
    for path in files:
        try:
            shot = inspect(path, template, layout)
        except Exception as exc:  # unreadable file
            failed.append((path.name, f"could not read the image ({exc})"))
            continue
        if shot.tab is None:
            failed.append((path.name, f"tab bar not found (score {shot.al.score:.2f}). "
                                      "Is it a post game screen from the Korean client?"))
            continue
        if shot.tab != "scoreboard":
            other_tabs[shot.tab] = other_tabs.get(shot.tab, 0) + 1
            continue

        game_id = unique_game_id(path, used_ids)
        try:
            game, rows = process(shot, game_id, layout, args.out, args.debug_dir, redact_dir)
        except Exception as exc:  # keep going, report at the end
            failed.append((path.name, str(exc)))
            continue
        games.append(game)
        all_rows.extend(rows)
        warn = warnings_for(path, game)
        print(f"{path.name} -> {game_id}: anchor {game['anchor_score']:.2f} scale {game['scale']} "
              f"empty {game['n_empty']}/{game['n_icon_slots']} me {game['me'] or '?'}"
              + (" | " + "; ".join(warn) if warn else ""))

    write_csv(args.out / "index.csv", all_rows)
    write_csv(args.out / "games.csv", games)
    print(f"\n{len(games)} scoreboards cropped, {len(all_rows)} crops written to {args.out}")
    if other_tabs:
        print("Skipped (not the scoreboard tab): "
              + ", ".join(f"{n} {tab}" for tab, n in sorted(other_tabs.items())))
    for name, err in failed:
        print(f"FAILED {name}: {err}")


if __name__ == "__main__":
    main()
