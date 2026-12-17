"""Match every icon crop to a reference icon. Pipeline 1, conditions 1 to 3.

Condition 1, naive
    Resize the official icon to the crop size and compare raw RGB pixels (Euclidean distance).

Condition 2, rendered
    First draw the official icon the way the client draws it, then compare like with like.
        champion  scale the square icon, keep the middle 65 px, compare inside a circle
        item      scale to the slot, compare inside a 2 px inset (skips the slot border)
        spell     same idea at 26 px with a 1 px inset
        augment   paint the icon onto the slot's dark background, scale it into the 44 px
                  area inside the frame, compare in grayscale (the client tints the line art)
    Every view is standardized (subtract its mean, divide by its length), so the squared
    Euclidean distance becomes 2 - 2 * correlation. Brightness and contrast stop mattering.
    The drawing scale is chosen without labels: for each candidate scale we take every crop's
    best correlation and keep the scale where the average is highest.

Condition 3, rendered plus context (augments only)
    Riot reuses one picture for several augments, so condition 2 can find the right picture
    and still not know which augment it is. Condition 3 keeps condition 2's picture and picks
    the augment with two facts the picture can't give:
        pool    keep augments that are in Mayhem right now, from data/refs/mayhem_pool.csv
                (the League wiki's list with tiers, built by wiki_augments.py, disabled
                augments left out). Without that file, fall back to CommunityDragon ids,
                which number Arena augments below 1000 and Mayhem augments from 1000 up
        rarity  the client tints the augment's line art by tier: purple for prismatic, beige
                for gold, blue gray for silver. Keep the augments whose tier matches the color.
                If none does, the crop gets no name, because no augment on the list has this
                picture at this tier. evaluate.py tests the names on augments you check by hand.
    The pool step only narrows the list if some candidate survives it. The script records how
    many augment names are still possible after each step.

Classes
    Official icons that are pixel identical or share a name are merged into one class, so
    duplicates never compete. For augments, icons that look identical once drawn at the
    calibrated scale (correlation 0.995 or more) are merged too, and so are icons with the same
    outline in another tint (alpha channels correlated 0.995 or more), since the client redraws
    the line art in the tier color anyway. Augments skip the name merge, because an Arena and a
    Mayhem augment can share a name but not a picture. A class is then "one picture", and the
    class remembers every augment that uses it.

For each crop the script keeps the five closest classes, the distances to the two closest
(d1 <= d2), and the ratio d1 / d2, Lowe's ratio test. Near 0 means one clear winner,
near 1 means two different pictures look alike.

Outputs
    data/predictions/predictions.csv    one row per crop per condition
    data/predictions/classes.csv        every reference class, with its member augments
    data/predictions/calibration.csv    match strength at each candidate scale
    debug/review.html                   predictions grouped into grids, for making labels
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import review_page

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
SLOT_TYPES = ("champion", "spell", "augment", "item")
TOP_K = 5
UNSURE = 0.8          # ratio above this counts as unsure
LOOKALIKE = 0.995     # augment icons this correlated at the calibrated scale count as one picture
MAYHEM_MIN_ID = 1000  # CommunityDragon ids from here up are Mayhem augments, below are Arena

# Condition 2 settings. Scales are candidate drawing sizes in pixels, picked by calibration.
RENDER = {
    "champion": {"crop": (65, 65), "view": (65, 65), "scales": [64, 66, 68, 70, 72, 74, 76, 78], "circle": 26},
    "item":     {"crop": (46, 46), "view": (46, 46), "scales": [42, 44, 46, 48, 50], "inset": 2},
    "spell":    {"crop": (26, 26), "view": (26, 26), "scales": [22, 24, 26, 28, 30], "inset": 1},
    "augment":  {"crop": (48, 48), "view": (44, 44), "scales": [32, 36, 40, 44, 48, 52], "frame": 2, "gray": True},
}


# ---------------------------------------------------------------- loading

def read_csv(path: Path) -> list[dict]:
    """All rows of a CSV file as dicts."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_rgba(path: Path) -> np.ndarray:
    """An image as an RGBA uint8 array (reference icons keep their transparency)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def load_rgb(path: Path) -> np.ndarray:
    """An image as an RGB float32 array (crops)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def clean_name(name: str) -> str:
    """Drop the markup tags some CommunityDragon names carry."""
    return re.sub(r"<[^>]+>", "", name or "").strip()


# ---------------------------------------------------------------- classes

def id_order(ref: dict):
    """Sort key for references: Data Dragon first, then the smallest numeric id."""
    rid = ref["ref_id"]
    return (0 if ref["source"] == "ddragon" else 1, int(rid) if rid.isdigit() else 10**9, rid)


class UnionFind:
    """Disjoint sets with path halving. Merging is transitive: a~b and b~c puts a, b, c together."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        """The representative of i's set."""
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        """Put a and b in the same set."""
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> list[list[int]]:
        """Every set as a list of members."""
        members: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            members[self.find(i)].append(i)
        return list(members.values())


def class_record(kind: str, group_refs: list[dict]) -> dict:
    """One classes.csv row for references sorted by id_order. The first one names the class."""
    rep = group_refs[0]
    names = list(dict.fromkeys(clean_name(r["name_en"]) for r in group_refs if clean_name(r["name_en"])))
    names_ko = list(dict.fromkeys(clean_name(r["name_ko"]) for r in group_refs if clean_name(r["name_ko"])))
    extras = [review_page.parse_extra(r["extra"]) for r in group_refs]
    label = " / ".join(names[:3]) + (f" +{len(names) - 3} more" if len(names) > 3 else "")
    return {"class_id": f"{kind}:{rep['ref_id']}", "kind": kind,
            "name_en": label or f"{kind} {rep['ref_id']}",
            "name_ko": " / ".join(names_ko[:3]) + (f" +{len(names_ko) - 3}" if len(names_ko) > 3 else ""),
            "n_names": len(names) or 1,
            "rarity": " ".join(sorted({e.get("rarity", "") for e in extras if e.get("rarity")})),
            "icon_set": " ".join(sorted({e.get("icon_set", "") for e in extras if e.get("icon_set")})),
            "ref_files": "|".join(r["file"] for r in group_refs),
            "ref_ids": "|".join(r["ref_id"] for r in group_refs),
            "members": json.dumps([{"id": r["ref_id"], "name": clean_name(r["name_en"]),
                                    "name_ko": clean_name(r["name_ko"]), "rarity": e.get("rarity", ""),
                                    "icon_set": e.get("icon_set", "")}
                                   for r, e in zip(group_refs, extras)], ensure_ascii=False)}


def build_classes(kind: str, refs: list[dict], images: list[np.ndarray],
                  extra_pairs=(), merge_names: bool = True) -> tuple[list[dict], list[int]]:
    """Merge references that are pixel identical, share a name, or are listed in extra_pairs.

    Augments skip the name merge (merge_names=False): an Arena and a Mayhem augment can share a
    name but not a picture, and a class has to stay one picture.
    Returns the classes and the class index of every reference.
    """
    sets = UnionFind(len(refs))
    seen: dict[tuple, int] = {}
    for i, (ref, img) in enumerate(zip(refs, images)):
        keys = [("pixels", hashlib.sha1(img.tobytes() + str(img.shape).encode()).hexdigest())]
        name = clean_name(ref["name_en"]).lower()
        if name and merge_names:
            keys.append(("name", name))
        for key in keys:
            if key in seen:
                sets.union(i, seen[key])
            else:
                seen[key] = i
    for a, b in extra_pairs:
        sets.union(int(a), int(b))

    classes, ref_class = [], [0] * len(refs)
    for group in sorted(sets.groups(), key=lambda g: id_order(min((refs[i] for i in g), key=id_order))):
        for i in group:
            ref_class[i] = len(classes)
        classes.append(class_record(kind, sorted((refs[i] for i in group), key=id_order)))
    return classes, ref_class


def lookalike_pairs(vectors: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Pairs of references whose drawn views correlate at or above the threshold."""
    sim = vectors @ vectors.T
    a, b = np.nonzero(np.triu(sim >= threshold, 1))
    return list(zip(a.tolist(), b.tolist()))


def shape_pairs(images: list[np.ndarray], scale: int, threshold: float) -> list[tuple[int, int]]:
    """Pairs of augment icons with the same outline (alpha channel), whatever their colors.

    The client redraws an augment's line art in its tier color, so two icons that differ only
    in their baked in tint are one picture on screen. Riot's flame placeholder, for example,
    comes as a silver, a gold and a prismatic icon. Icons that are almost fully opaque have no
    outline to compare and stay out.
    """
    keep, vecs = [], []
    for i, img in enumerate(images):
        alpha = img[..., 3].astype(np.float32)
        if (alpha > 250).mean() > 0.9:
            continue
        keep.append(i)
        vecs.append(standardize(resize(np.dstack([alpha] * 3), (scale, scale))[..., 0]))
    if len(vecs) < 2:
        return []
    return [(keep[a], keep[b]) for a, b in lookalike_pairs(np.stack(vecs), threshold)]


# ---------------------------------------------------------------- drawing

def composite(rgba: np.ndarray, bg) -> np.ndarray:
    """Paint an RGBA icon onto a solid background. Returns float RGB."""
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    return rgba[..., :3].astype(np.float32) * alpha + np.asarray(bg, np.float32) * (1 - alpha)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Luminance with the ITU-R BT.601 weights."""
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def center_fit(img: np.ndarray, h: int, w: int, pad: float) -> np.ndarray:
    """Center crop or pad an image to h x w."""
    ih, iw = img.shape[:2]
    out = np.full((h, w) + img.shape[2:], pad, np.float32)
    sy, sx = max(0, (ih - h) // 2), max(0, (iw - w) // 2)
    dy, dx = max(0, (h - ih) // 2), max(0, (w - iw) // 2)
    ny, nx = min(ih, h), min(iw, w)
    out[dy:dy + ny, dx:dx + nx] = img[sy:sy + ny, sx:sx + nx]
    return out


def resize(img: np.ndarray, size: tuple[int, int], method=Image.LANCZOS) -> np.ndarray:
    """Resize with Pillow (Lanczos by default) and return float32."""
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return np.asarray(pil.resize(size, method), dtype=np.float32)


def standardize(v: np.ndarray) -> np.ndarray:
    """Flatten, subtract the mean, divide by the length. Dot products become correlations."""
    v = v.astype(np.float32).ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


class Renderer:
    """Turns crops and reference icons into comparable vectors for condition 2."""

    def __init__(self, slot: str, bg_rgb=(0, 0, 0)):
        self.slot, self.cfg, self.bg = slot, RENDER[slot], bg_rgb
        h, w = self.cfg["view"]
        self.mask = None
        if "circle" in self.cfg:
            yy, xx = np.mgrid[:h, :w]
            cy, cx = (h - 1) / 2, (w - 1) / 2
            self.mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= self.cfg["circle"] ** 2

    def _pixels(self, img: np.ndarray) -> np.ndarray:
        """The pixels that get compared, inside the circle or the inset, as one flat vector."""
        if self.mask is not None:
            return img[self.mask].astype(np.float32).ravel()
        k = self.cfg.get("inset", 0)
        if k:
            img = img[k:img.shape[0] - k, k:img.shape[1] - k]
        return img.astype(np.float32).ravel()

    def crop_image(self, crop: np.ndarray) -> np.ndarray:
        """A crop as condition 2 sees it, as an image. Augments drop the frame and go gray."""
        if self.slot == "augment":
            f = self.cfg["frame"]
            crop = to_gray(crop[f:crop.shape[0] - f, f:crop.shape[1] - f])
        return crop

    def ref_image(self, rgba: np.ndarray, scale: int) -> np.ndarray:
        """A reference icon drawn the way the client draws it, at scale px, as an image of the view size."""
        h, w = self.cfg["view"]
        rgb = composite(rgba, self.bg)
        drawn = resize(rgb, (scale, scale))
        if self.cfg.get("gray"):
            drawn, pad = to_gray(drawn), float(to_gray(np.asarray(self.bg, np.float32)[None, None])[0, 0])
        else:
            pad = 0.0
        return center_fit(drawn, h, w, pad)

    def crop_view(self, crop: np.ndarray) -> np.ndarray:
        """A crop's compared pixels before standardizing."""
        return self._pixels(self.crop_image(crop))

    def ref_view(self, rgba: np.ndarray, scale: int) -> np.ndarray:
        """A drawn reference icon's compared pixels before standardizing."""
        return self._pixels(self.ref_image(rgba, scale))

    def crop_vector(self, crop: np.ndarray) -> np.ndarray:
        """A crop as a standardized vector."""
        return standardize(self.crop_view(crop))

    def ref_vector(self, rgba: np.ndarray, scale: int) -> np.ndarray:
        """A drawn reference icon as a standardized vector."""
        return standardize(self.ref_view(rgba, scale))


def glyph_tint(crop: np.ndarray, frame: str, frame_px: int = 2) -> str:
    """Color of the brightest pixels inside an augment slot: purple, blue or beige."""
    if frame == "purple":
        return "purple"
    inner = crop[frame_px:crop.shape[0] - frame_px, frame_px:crop.shape[1] - frame_px].reshape(-1, 3)
    lum = inner @ np.array([0.299, 0.587, 0.114], np.float32)
    r, _, b = inner[lum >= np.percentile(lum, 88)].mean(axis=0)
    return "blue" if b > r else "beige"


# ---------------------------------------------------------------- matching

def class_scores(dist: np.ndarray, ref_class: np.ndarray, n_classes: int) -> np.ndarray:
    """Smallest distance from each crop to any reference of each class."""
    order = np.argsort(ref_class, kind="stable")
    sorted_classes = ref_class[order]
    starts = np.flatnonzero(np.r_[True, sorted_classes[1:] != sorted_classes[:-1]])
    reduced = np.minimum.reduceat(dist[:, order], starts, axis=1)
    out = np.full((dist.shape[0], n_classes), np.inf, np.float32)
    out[:, sorted_classes[starts]] = reduced
    return out


def euclidean(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Every pairwise Euclidean distance between rows of X and rows of R, via one matrix product."""
    d2 = (X ** 2).sum(1)[:, None] + (R ** 2).sum(1)[None, :] - 2.0 * X @ R.T
    return np.sqrt(np.maximum(d2, 0.0))


def rank(cdist: np.ndarray) -> list[tuple[list[int], float, float]]:
    """Top classes per crop with d1 and d2."""
    k = min(TOP_K, cdist.shape[1])
    part = np.argpartition(cdist, k - 1, axis=1)[:, :k]
    out = []
    for row, cand in zip(cdist, part):
        top = cand[np.argsort(row[cand])].tolist()
        d1 = float(row[top[0]])
        d2 = float(row[top[1]]) if len(top) > 1 else float("inf")
        out.append((top, d1, d2))
    return out


def background_color(crops: list[np.ndarray], frame: int) -> tuple[float, float, float]:
    """Median of the corner pixels inside the frame: the slot's background color."""
    samples = []
    for c in crops:
        inner = c[frame:c.shape[0] - frame, frame:c.shape[1] - frame]
        corners = np.concatenate([inner[:3, :3].reshape(-1, 3), inner[:3, -3:].reshape(-1, 3),
                                  inner[-3:, :3].reshape(-1, 3), inner[-3:, -3:].reshape(-1, 3)])
        samples.append(np.median(corners, axis=0))
    return tuple(float(v) for v in np.median(samples, axis=0)) if samples else (0.0, 0.0, 0.0)


def distinct_names(refs: list[dict], idxs) -> int:
    """How many different augment names the references at idxs carry."""
    return len({clean_name(refs[j]["name_en"]).lower() or refs[j]["ref_id"] for j in idxs})


TINT_RARITY = {"purple": "kPrismatic", "beige": "kGold", "blue": "kSilver"}
TIER_RARITY = {"silver": "kSilver", "gold": "kGold", "prismatic": "kPrismatic"}


def pool_key(name: str) -> str:
    """Name key that survives the spelling differences between sources (Can't / Cant, Pandora's Box / PandorasBox)."""
    return re.sub(r"[^0-9a-z]+", "", (name or "").lower())


LINK_MIN = 0.93  # a wiki icon this close to a CommunityDragon icon counts as drawn with that picture


def load_pool(path: Path) -> list[dict]:
    """The current Mayhem augment list. Empty if the file is missing.

    Each row has a name and a tier. Rows written by wiki_augments.py also name the
    CommunityDragon icon the augment is drawn with in game (picture_ref_id) and how close the
    wiki's icon was to it (link_corr).
    """
    if not path.exists():
        return []
    return [{"name": clean_name(r["name"]), "key": pool_key(r["name"]),
             "rarity": TIER_RARITY.get(r.get("tier", "").strip().lower(), ""),
             "picture_ref_id": r.get("picture_ref_id", ""),
             "link_corr": float(r.get("link_corr") or 0)}
            for r in read_csv(path)
            if r.get("name") and (r.get("disabled") or "0").strip().lower() not in ("1", "true", "yes")]


def names_index(refs: list[dict]) -> dict[str, list[int]]:
    """Name key -> positions of the references with that name."""
    by_name = defaultdict(list)
    for j, r in enumerate(refs):
        by_name[pool_key(r["name_en"])].append(j)
    return by_name


def icons_named(key: str, by_name: dict[str, list[int]], refs: list[dict]) -> list[int]:
    """CommunityDragon icons for a pool name: Mayhem icons (id 1000 and up) if any, else Arena ones.

    The wiki writes "Quest: Urf's Champion", CommunityDragon's Mayhem copy is "Urf's Champion".
    """
    keys = [key] + ([key[5:]] if key.startswith("quest") and len(key) > 5 else [])
    same = [j for k in keys for j in by_name.get(k, [])]
    mayhem = [j for j in same if refs[j]["ref_id"].isdigit() and int(refs[j]["ref_id"]) >= MAYHEM_MIN_ID]
    return mayhem or same


def pool_by_class(pool: list[dict], refs: list[dict], ref_class) -> dict[int, list[tuple[str, str]]]:
    """Which Mayhem augments are drawn with each picture class: (name, rarity) pairs.

    An augment's picture is CommunityDragon's icon under its name, a Mayhem icon (id 1000 and
    up) before an Arena icon with the same name. That is the client's own data. The wiki's icon
    disagrees for a handful of augments (wiki_augments.py lists them), and where the screenshots
    can test it they side with CommunityDragon (Twin Fire, Zealot, the gold flame placeholder).
    So the wiki's icon (picture_ref_id, linked by wiki_augments.py) only counts when
    CommunityDragon has no icon under that name, and only at LINK_MIN or more: unrelated augment
    pictures already correlate around 0.92, because they share the same frame swirls.
    """
    index_of_id = {r["ref_id"]: j for j, r in enumerate(refs)}
    by_name = names_index(refs)
    out: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for p in pool:
        targets = {int(ref_class[k]) for k in icons_named(p["key"], by_name, refs)}
        j = index_of_id.get(p["picture_ref_id"])
        if not targets and j is not None and p["link_corr"] >= LINK_MIN:
            targets = {int(ref_class[j])}
        for k in sorted(targets):
            if (p["name"], p["rarity"]) not in out[k]:
                out[k].append((p["name"], p["rarity"]))
    return out


def context_choice(members: list[int], sims: np.ndarray, refs: list[dict], extras: list[dict], tint: str,
                   pool_cands: list[tuple[str, str]] | None = None):
    """Condition 3. Narrow one picture's augments to the Mayhem pool, then to the rarity the glyph color shows.

    pool_cands are the (name, rarity) pairs of Mayhem augments drawn with this picture, from
    the pool list. None means there is no pool list: keep CommunityDragon members with ids of
    1000 and up, with CommunityDragon's rarities. The pool step only applies if at least one
    candidate survives it. The rarity step can leave nothing, and then the final pick is "".
    Returns the pick after the pool step, the final pick, how many augment names were possible
    before and after each step, and the names left at the end.
    """
    own: dict[str, tuple[str, float, int]] = {}
    for j in sorted(members, key=lambda j: -float(sims[j])):
        own.setdefault(clean_name(refs[j]["name_en"]), (extras[j].get("rarity", ""), float(sims[j]), j))

    def count(names) -> int:
        return len({pool_key(n) for n in names})

    def pick(cands) -> str:
        # one picture, so no visual preference: closest same name icon first, then alphabetical
        return sorted(cands, key=lambda nr: (-own.get(nr[0], ("", -1.0, 0))[1], nr[0]))[0][0]

    every = list(dict.fromkeys((clean_name(refs[j]["name_en"]), extras[j].get("rarity", "")) for j in members))
    left = [count(set(own) | {n for n, _ in (pool_cands or [])})]
    if pool_cands is None:
        cand = list(dict.fromkeys((clean_name(refs[j]["name_en"]), extras[j].get("rarity", "")) for j in members
                                  if refs[j]["ref_id"].isdigit() and int(refs[j]["ref_id"]) >= MAYHEM_MIN_ID))
    else:
        cand = list(pool_cands)
    cand = cand or every
    left.append(count(n for n, _ in cand))
    pool_pick = pick(cand)
    shown = TINT_RARITY.get(tint, "")
    if shown and any(r for _, r in cand):
        # Keep the tier the color shows (and candidates with no known tier). If nothing is
        # left, no augment on the list has this picture at this tier, and the crop gets no name.
        cand = [c for c in cand if c[1] in (shown, "")]
    left.append(count(n for n, _ in cand))
    return pool_pick, pick(cand) if cand else "", left, sorted({n for n, _ in cand})


@dataclass
class Fit:
    """Condition 2 for one slot type, at the drawing size calibration picked."""
    renderer: Renderer
    scale: int
    strength: float            # mean best correlation at that scale
    crop_vectors: np.ndarray   # X, one standardized row per crop
    ref_vectors: np.ndarray    # R, one standardized row per reference icon
    sim: np.ndarray            # X @ R.T, every crop against every reference


@dataclass
class SlotResult:
    """Everything one slot type produced. The notebook reads these for its checks."""
    slot: str
    preds: list[dict]
    classes: list[dict]
    ref_class: np.ndarray      # class index of every reference icon
    refs: list[dict]
    images: list[np.ndarray]   # reference icons, RGBA
    crops: list[np.ndarray]    # crops, RGB float
    fit: Fit | None            # None when there were no crops


def calibrate(slot: str, crops: list[np.ndarray], images: list[np.ndarray], calibration: list[dict]) -> Fit:
    """Pick the drawing size without labels.

    For each candidate size, draw every reference icon at that size, take every crop's best
    correlation, and keep the size where the average is highest. Appends one row per size
    to calibration and marks the chosen one.
    """
    bg = background_color(crops, RENDER[slot].get("frame", 0)) if slot == "augment" else (0, 0, 0)
    rend = Renderer(slot, bg)
    X = np.stack([rend.crop_vector(c) for c in crops])
    best = None
    for scale in RENDER[slot]["scales"]:
        R = np.stack([rend.ref_vector(img, scale) for img in images])
        sim = X @ R.T
        strength = float(sim.max(axis=1).mean())
        calibration.append({"slot_type": slot, "scale": scale, "mean_best_corr": round(strength, 4), "chosen": 0})
        if best is None or strength > best.strength:
            best = Fit(rend, scale, strength, X, R, sim)
    for row in calibration:
        if row["slot_type"] == slot and row["scale"] == best.scale:
            row["chosen"] = 1
    return best


def naive_vectors(slot: str, crops: list[np.ndarray], images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Condition 1's raw RGB vectors: crops as they are, official icons resized to the crop size."""
    cw, ch = RENDER[slot]["crop"]
    X = np.stack([c.ravel() for c in crops])
    R = np.stack([resize(img[..., :3].astype(np.float32), (cw, ch), Image.BILINEAR).ravel() for img in images])
    return X, R


def naive_distances(slot: str, crops: list[np.ndarray], images: list[np.ndarray]) -> np.ndarray:
    """Condition 1. Euclidean distance between raw RGB pixels, official icon resized to the crop size."""
    return euclidean(*naive_vectors(slot, crops, images))


def rendered_distances(fit: Fit) -> np.ndarray:
    """Condition 2. Euclidean distance between standardized vectors, which is sqrt(2 - 2 * correlation)."""
    return np.sqrt(np.maximum(2.0 - 2.0 * fit.sim, 0.0))


def base_row(cond: str, slot: str, crop_row: dict, tint: str, ranked: tuple, classes: list[dict]) -> dict:
    """One predictions.csv row: the top class, d1, d2, the ratio test and the top five."""
    top, d1, d2 = ranked
    c = classes[top[0]]
    return {"condition": cond, "crop_file": crop_row["crop_file"], "game_id": crop_row["game_id"],
            "team": crop_row["team"], "row": crop_row["row"], "slot_type": slot,
            "slot_index": crop_row["slot_index"], "is_me": crop_row.get("is_me", ""),
            "frame_color": crop_row.get("frame_color", ""), "glyph_tint": tint,
            "pred_class": c["class_id"], "pred_name": c["name_en"], "pred_name_ko": c["name_ko"],
            "pred_rarity": c["rarity"], "d1": round(d1, 4),
            "d2": round(d2, 4) if np.isfinite(d2) else "",
            "ratio": round(d1 / d2, 4) if d2 > 0 and np.isfinite(d2) else 1.0,
            "top5": "|".join(classes[k]["class_id"] for k in top),
            "pred_member": "", "pred_member_name": "", "names_left": ""}


def augment_rows(row: dict, members: list[int], sims: np.ndarray, refs: list[dict], extras: list[dict],
                 tint: str, pool_cands: list[tuple[str, str]] | None) -> list[dict]:
    """Condition 2's row with the closest member augment filled in, then condition 3's row."""
    pick = max(members, key=lambda j: (round(float(sims[j]), 3), -id_order(refs[j])[1]))
    row = {**row, "pred_member": refs[pick]["ref_id"], "pred_member_name": clean_name(refs[pick]["name_en"]),
           "names_left": distinct_names(refs, members)}
    pool_pick, ctx_pick, left, names = context_choice(members, sims, refs, extras, tint, pool_cands)
    context = {**row, "condition": "context", "pred_member": "", "pred_member_name": ctx_pick,
               "pool_member_name": pool_pick, "names_left": left[-1],
               "names_left_steps": "|".join(map(str, left)), "names_left_list": " | ".join(names)}
    return [row, context]


def fit_slot(slot: str, crop_rows: list[dict], crops_dir: Path, refs: list[dict], refs_dir: Path,
             calibration: list[dict], pool: list[dict] | None = None, merge_outlines: bool = True) -> SlotResult:
    """Run every condition for one slot type and keep the intermediate arrays.

    merge_outlines=False skips merging augment icons that share an outline in another tint,
    which shows what condition 3 does without that step.
    """
    images = [load_rgba(refs_dir / r["file"]) for r in refs]
    crops = [load_rgb(crops_dir / r["crop_file"]) for r in crop_rows]
    merge_names = slot != "augment"
    if not crops:
        classes, ref_class = build_classes(slot, refs, images, merge_names=merge_names)
        return SlotResult(slot, [], classes, np.asarray(ref_class), refs, images, crops, None)

    fit = calibrate(slot, crops, images, calibration)
    # classes: augments that look identical at this scale, or share an outline, become one picture
    pairs = []
    if slot == "augment":
        pairs = lookalike_pairs(fit.ref_vectors, LOOKALIKE)
        if merge_outlines:
            pairs += shape_pairs(images, fit.scale, LOOKALIKE)
    classes, ref_class = build_classes(slot, refs, images, pairs, merge_names=merge_names)
    ref_class = np.asarray(ref_class)
    ranked = {"naive": rank(class_scores(naive_distances(slot, crops, images), ref_class, len(classes))),
              "rendered": rank(class_scores(rendered_distances(fit), ref_class, len(classes)))}

    tints = [glyph_tint(c, r.get("frame_color", "")) if slot == "augment" else "" for r, c in zip(crop_rows, crops)]
    extras = [review_page.parse_extra(r["extra"]) for r in refs]
    members_of = defaultdict(list)
    for j, k in enumerate(ref_class):
        members_of[int(k)].append(j)
    pool_cls = pool_by_class(pool, refs, ref_class) if (pool and slot == "augment") else None

    preds = []
    for cond, rows in ranked.items():
        for i, (crop_row, r) in enumerate(zip(crop_rows, rows)):
            row = base_row(cond, slot, crop_row, tints[i], r, classes)
            if slot == "augment" and cond == "rendered":
                pool_cands = pool_cls.get(r[0][0], []) if pool_cls is not None else None
                preds += augment_rows(row, members_of[r[0][0]], fit.sim[i], refs, extras, tints[i], pool_cands)
            else:
                preds.append(row)
    print(f"{slot:<9} {len(crops):>4} crops vs {len(classes):>4} classes | rendered scale {fit.scale}px, "
          f"mean best correlation {fit.strength:.3f}")
    return SlotResult(slot, preds, classes, ref_class, refs, images, crops, fit)


def match_slot(slot: str, crop_rows: list[dict], crops_dir: Path, refs: list[dict], refs_dir: Path,
               calibration: list[dict], pool: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Run every condition for one slot type. Returns prediction rows and the classes."""
    result = fit_slot(slot, crop_rows, crops_dir, refs, refs_dir, calibration, pool)
    return result.preds, result.classes


@dataclass
class Run:
    """One full matching run: predictions, classes and calibration, plus every slot's arrays."""
    preds: list[dict]
    classes: list[dict]
    calibration: list[dict]
    slots: dict[str, SlotResult]
    pool: list[dict]
    index: list[dict]


def run(crops_dir: Path, refs_dir: Path, pool_path: Path | None = None,
        slots: tuple[str, ...] = SLOT_TYPES, merge_outlines: bool = True) -> Run:
    """Match every non empty crop in crops_dir/index.csv against the icons in refs_dir.

    pool_path defaults to refs_dir/mayhem_pool.csv. Pass a path that doesn't exist to run
    condition 3 without the wiki list.
    """
    pool_path = pool_path or refs_dir / "mayhem_pool.csv"
    pool = load_pool(pool_path)
    print(f"Mayhem pool: {len(pool)} augments from {pool_path.name}" if pool
          else "Mayhem pool: no list found, using CommunityDragon ids of 1000 and up")
    index = read_csv(crops_dir / "index.csv")
    refs_by_kind = defaultdict(list)
    for r in read_csv(refs_dir / "manifest.csv"):
        if r["ok"] == "1":
            refs_by_kind[r["kind"]].append(r)

    out = Run([], [], [], {}, pool, index)
    for slot in slots:
        rows = [r for r in index if r["slot_type"] == slot and r["is_empty"] == "0"]
        refs = refs_by_kind.get(slot, [])
        if not refs:
            print(f"{slot:<9} no reference icons found, skipped")
            continue
        result = fit_slot(slot, rows, crops_dir, refs, refs_dir, out.calibration, pool, merge_outlines)
        out.slots[slot] = result
        out.preds += result.preds
        out.classes += result.classes
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write dict rows to CSV, with the union of all keys as columns. Skips empty lists."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def write_name_template(path: Path, preds: list[dict]) -> None:
    """Your own augments with condition 3's guess, and an empty true_name column.

    Hover each augment in the client's match history and type the name you see in true_name.
    Those names are the ground truth for condition 3, since the guesses come from the model.
    Never overwrites a sheet that already exists, so your typing is safe when you rerun.
    """
    if path.exists():
        return
    rows = []
    for p in preds:
        if p["condition"] == "context" and p["is_me"] == "1":
            n = int(p["names_left"] or 0)
            rows.append({"crop_file": p["crop_file"], "game": p["game_id"].replace("_", " "),
                         "augment_slot": p["slot_index"], "symbol_color": p["glyph_tint"],
                         "my_guess": p["pred_member_name"],
                         "how_sure": ("only possible name" if n == 1 else f"{n} names possible" if n > 1
                                      else "no augment on the list has this picture in this color"),
                         "still_possible": p["names_left_list"], "true_name": ""})
    rows.sort(key=lambda r: (int(re.sub(r"\D", "", r["game"]) or 0), r["game"], int(r["augment_slot"])))
    write_csv(path, rows)


def summarize(preds: list[dict], classes: list[dict]) -> None:
    """Print agreement, ratio test and augment name statistics for a run."""
    print("\nslot      crops  agree  median ratio (naive, rendered)  unsure (rendered)")
    by = defaultdict(dict)
    for p in preds:
        by[p["slot_type"]].setdefault(p["condition"], []).append(p)
    for slot in SLOT_TYPES:
        if "rendered" not in by[slot]:
            continue
        n, r = by[slot]["naive"], by[slot]["rendered"]
        agree = sum(a["pred_class"] == b["pred_class"] for a, b in zip(n, r))
        med = lambda rows: float(np.median([float(x["ratio"]) for x in rows]))
        unsure = sum(float(x["ratio"]) > UNSURE for x in r)
        print(f"{slot:<9} {len(r):>5}  {agree / len(r):>5.0%}  {med(n):>12.2f} {med(r):>9.2f}  {unsure:>10}")

    aug_classes = [c for c in classes if c["kind"] == "augment"]
    ctx = by["augment"].get("context", [])
    if aug_classes:
        n_refs = sum(len(c["ref_ids"].split("|")) for c in aug_classes)
        shared = Counter(int(c["n_names"]) for c in aug_classes)
        print(f"\nAugments: {n_refs} official icons collapse into {len(aug_classes)} distinct pictures. "
              f"{shared.get(1, 0)} pictures belong to a single augment, the busiest one to {max(shared)}.")
    if ctx:
        steps = np.array([[int(s) for s in p["names_left_steps"].split("|")] for p in ctx])
        print("Augment names still possible per crop (mean): picture only %.1f, Mayhem pool %.1f, plus rarity from tint %.1f"
              % tuple(steps.mean(axis=0)))
        print("Crops narrowed to exactly one augment: %d of %d" % (int((steps[:, -1] == 1).sum()), len(ctx)))
        none = int((steps[:, -1] == 0).sum())
        if none:
            print(f"Crops left with no name (no augment on the list has that picture in that color): {none}")


def main() -> None:
    """Command line entry point. See the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", type=Path, default=REPO_DIR / "data" / "crops")
    ap.add_argument("--refs", type=Path, default=REPO_DIR / "data" / "refs")
    ap.add_argument("--out", type=Path, default=REPO_DIR / "data" / "predictions")
    ap.add_argument("--review", type=Path, default=REPO_DIR / "debug" / "review.html")
    ap.add_argument("--pool", type=Path, default=None,
                    help="current Mayhem augment list with tiers, used by condition 3 (default: mayhem_pool.csv in --refs)")
    args = ap.parse_args()

    result = run(args.crops, args.refs, args.pool)
    save(result, args.out)
    write_name_template(args.out.parent / "augment_names.csv", result.preds)
    summarize(result.preds, result.classes)
    review_page.write(args.review, result.preds, result.classes, result.index, args.crops, args.refs)
    print(f"\nPredictions in {args.out}\nReview page: {args.review}")


def save(result: Run, out_dir: Path) -> None:
    """Write predictions.csv, classes.csv and calibration.csv."""
    write_csv(out_dir / "predictions.csv", result.preds)
    write_csv(out_dir / "classes.csv", result.classes)
    write_csv(out_dir / "calibration.csv", result.calibration)


if __name__ == "__main__":
    main()
