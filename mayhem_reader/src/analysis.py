"""Checks and statistics behind the numbers in the notebook.

Everything here works on the outputs of match.run (predictions and per slot arrays) and on
the files in the data folder, so every number the writeup quotes comes from code you can rerun.

    duplicate_checks     game rules the predictions must obey, no labels needed
    sklearn_check        condition 2 against scikit-learn's 1 nearest neighbor classifier
    multi_tint_pictures  pictures that come in several tints (Riot's flame placeholder)
    fig_tint_versions    figure of one such picture, icons per rarity and crops per color
    wiki_disagreements   augments whose wiki icon is a different picture than CommunityDragon's
    tint_check           crops whose symbol color matches the tier of some possible name
    names_left_summary   how many augment names each step of condition 3 leaves
    ratio_summary        the ratio test value per icon type, median, max and a count above 0.5
    step_predictions     expected right single picks after each step of condition 3
    expected_single_pick accuracy of the single pick if ties between identical icons are coin flips
    beta_lower_bound     Bayesian lower bound on accuracy, next to Wilson's interval
    domain_gap_examples  one labeled crop per icon type, for fig_domain_gap
    fig_domain_gap       the official icon, the crop and the drawn icon side by side

The four derivations in the notebook each get a numeric check here.

    distance_identity    1. distance between standardized vectors against sqrt(2 - 2 * correlation)
    gain_offset_fit      2. least squares gain and offset in closed form (gain_offset_lstsq solves it numerically)
    naive_split          2. naive's squared distance as shape + contrast + brightness
    naive_failures       2. that split for every crop naive gets wrong
    gain_offset_ablation 2. drawing and gain/offset fitting switched on and off, a 2 x 2 table
    bayes_posterior      3. Bayes rule over the whole pool for every crop, against condition 3's names left
    hits_distribution    3. Poisson binomial distribution of right single picks
    hits_p_value         3. how surprising a measured number of right picks is under that distribution
    zero_error_bounds    4. every lower bound on accuracy after n right out of n, in closed form
    accuracy_bounds      4. the same bounds for any x right out of n, from the Beta and normal quantiles
    icon_level           4. accuracy counted once per distinct icon, the n for the cautious bound
"""

from __future__ import annotations

import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

import evaluate
import match
import review_page


# ---------------------------------------------------------------- game rules

def duplicate_checks(preds: list[dict]) -> dict:
    """Rules every real game obeys, checked on the predictions alone.

    In ARAM no champion appears twice in a game, a player can't take the same summoner spell
    twice, and a player can't hold the same augment twice. A broken rule points at a wrong
    prediction without any labels. For augments only crops with exactly one possible name
    count, since two different augments can share a picture.
    """
    rendered = [p for p in preds if p["condition"] == "rendered"]
    champs, spells, augs = defaultdict(list), defaultdict(list), defaultdict(list)
    for p in rendered:
        player = (p["game_id"], p["team"], p["row"])
        if p["slot_type"] == "champion":
            champs[p["game_id"]].append(p["pred_class"])
        elif p["slot_type"] == "spell":
            spells[player].append(p["pred_class"])
    for p in preds:
        if p["condition"] == "context" and str(p["names_left"]) == "1":
            augs[(p["game_id"], p["team"], p["row"])].append(p["pred_member_name"])

    def repeats(groups: dict) -> list:
        return [(key, [v for v, n in Counter(vals).items() if n > 1])
                for key, vals in groups.items() if len(set(vals)) < len(vals)]

    return {"games_checked": len(champs), "champion_repeats": repeats(champs),
            "players_checked": len(spells), "spell_repeats": repeats(spells),
            "augment_players_checked": len(augs), "augment_repeats": repeats(augs)}


# ---------------------------------------------------------------- scikit-learn

@dataclass
class SklearnCheck:
    slot: str
    n_crops: int
    n_refs: int
    dims: int                # length of one standardized vector
    agree: int
    seconds_numpy: float     # one matrix product and an argmax
    seconds_sklearn: float   # KNeighborsClassifier fit and predict


def sklearn_check(result: match.SlotResult) -> SklearnCheck:
    """Rerun condition 2 with scikit-learn's KNeighborsClassifier and compare.

    Training points are the drawn reference icons, labeled with their class. The correlation
    metric is 1 minus Pearson correlation. On standardized vectors that ranks references
    exactly like the pipeline's Euclidean distance, sqrt(2 - 2 * correlation), so both should
    pick the same class for every crop.
    """
    from sklearn.neighbors import KNeighborsClassifier

    fit = result.fit
    index_of = {c["class_id"]: k for k, c in enumerate(result.classes)}
    ours = np.array([index_of[p["pred_class"]] for p in result.preds if p["condition"] == "rendered"])

    t0 = time.perf_counter()
    sim = fit.crop_vectors @ fit.ref_vectors.T
    fast = result.ref_class[sim.argmax(axis=1)]
    t1 = time.perf_counter()
    knn = KNeighborsClassifier(n_neighbors=1, metric="correlation", algorithm="brute")
    with warnings.catch_warnings():
        # one official icon per class is the whole point here, so most classes have one example
        warnings.filterwarnings("ignore", message="The number of unique classes", category=UserWarning)
        knn.fit(fit.ref_vectors, result.ref_class)
    theirs = knn.predict(fit.crop_vectors)
    t2 = time.perf_counter()
    assert (fast == ours).all(), "argmax of one matrix product should equal the pipeline's own pick"
    n_refs, dims = fit.ref_vectors.shape
    return SklearnCheck(result.slot, len(ours), n_refs, dims, int((theirs == ours).sum()), t1 - t0, t2 - t1)


# ---------------------------------------------------------------- augment pictures

def multi_tint_pictures(result: match.SlotResult, pool: list[dict]) -> list[dict]:
    """Augment pictures that only merged because they share an outline in different tints.

    Rebuilds the classes without the outline rule and reports every final class that holds
    more than one of those. For each one: the reference icons per rarity, the enabled pool
    augments that use it per tier, and the crops that show it per symbol color.
    """
    looks = match.lookalike_pairs(result.fit.ref_vectors, match.LOOKALIKE)
    _, by_look = match.build_classes("augment", result.refs, result.images, looks, merge_names=False)
    pool_cls = match.pool_by_class(pool, result.refs, result.ref_class)
    extras = [review_page.parse_extra(r["extra"]) for r in result.refs]
    shown = [p for p in result.preds if p["condition"] == "rendered"]

    out = []
    for k, cls in enumerate(result.classes):
        members = np.flatnonzero(result.ref_class == k)
        if len({by_look[j] for j in members}) < 2:
            continue
        out.append({"class_id": cls["class_id"],
                    "versions": len({by_look[j] for j in members}),
                    "icons_by_rarity": dict(Counter(extras[j].get("rarity", "") for j in members)),
                    "enabled_by_tier": dict(Counter(r for _, r in pool_cls.get(k, []))),
                    "enabled_names": sorted(n for n, _ in pool_cls.get(k, [])),
                    "crops_by_color": dict(Counter(p["glyph_tint"] for p in shown if p["pred_class"] == cls["class_id"]))})
    return out


def fig_tint_versions(plt, result: match.SlotResult, class_id: str, dest, per_color: int = 5) -> None:
    """One picture in every tint. Top row, the reference icon for each rarity. Below, crops per symbol color."""
    k = next(i for i, c in enumerate(result.classes) if c["class_id"] == class_id)
    by_rarity = {}
    for j in np.flatnonzero(result.ref_class == k):
        by_rarity.setdefault(review_page.parse_extra(result.refs[j]["extra"]).get("rarity", ""), j)
    rarities = [r for r in ("kSilver", "kGold", "kPrismatic") if r in by_rarity]
    rendered = [p for p in result.preds if p["condition"] == "rendered"]
    colors = [c for c in ("blue", "beige", "purple")
              if any(p["pred_class"] == class_id and p["glyph_tint"] == c for p in rendered)]
    crops = {c: [crop for p, crop in zip(rendered, result.crops)
                 if p["pred_class"] == class_id and p["glyph_tint"] == c] for c in colors}

    ncols = max(len(rarities), per_color)
    fig, axes = plt.subplots(1 + len(colors), ncols, figsize=(1.2 * ncols, 1.5 * (1 + len(colors))))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for col, r in enumerate(rarities):
        icon = match.composite(result.images[by_rarity[r]], result.fit.renderer.bg)
        axes[0, col].imshow(np.clip(icon, 0, 255).astype(np.uint8))
        axes[0, col].set_title(f"{r[1:].lower()} icon", fontsize=8)
    for row, c in enumerate(colors, start=1):
        for col, crop in enumerate(crops[c][:per_color]):
            axes[row, col].imshow(crop.astype(np.uint8))
        axes[row, 0].set_title(f"{c} crops ({len(crops[c])})", fontsize=8, loc="left")
    fig.suptitle("One picture, three tints", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def wiki_disagreements(result: match.SlotResult, pool: list[dict]) -> list[dict]:
    """Enabled augments whose wiki icon is closest to a different picture than CommunityDragon's.

    wiki_augments.py stored, for every wiki icon, the closest CommunityDragon icon and the
    correlation (link_corr). Here that icon's picture class is compared with the class of
    CommunityDragon's own icon under the augment's name.
    """
    refs, ref_class, classes = result.refs, result.ref_class, result.classes
    by_name = match.names_index(refs)
    index_of_id = {r["ref_id"]: j for j, r in enumerate(refs)}
    rendered = _rendered_rows(result)
    out = []
    for p in pool:
        named = match.icons_named(p["key"], by_name, refs)
        j = index_of_id.get(p["picture_ref_id"])
        if not named or j is None:
            continue
        name_classes = {int(ref_class[k]) for k in named}
        if int(ref_class[j]) in name_classes:
            continue
        ids = {classes[c]["class_id"] for c in name_classes}
        tint = {v: k for k, v in match.TINT_RARITY.items()}.get(p["rarity"], "")
        crops = [q for q in rendered if q["pred_class"] in ids]
        out.append({"augment": p["name"], "tier": p["rarity"].removeprefix("k"),
                    "wiki_icon_looks_like": classes[int(ref_class[j])]["name_en"],
                    "link_corr": p["link_corr"],
                    "communitydragon_picture": " / ".join(sorted({classes[c]["name_en"] for c in name_classes})),
                    "crops_with_that_picture": len(crops),
                    "crops_in_its_tier_color": sum(q["glyph_tint"] == tint for q in crops)})
    return out


# ---------------------------------------------------------------- condition 3

def tint_check(preds: list[dict]) -> tuple[int, int]:
    """Crops where some still possible augment has the tier the symbol color shows, and all crops.

    Condition 3 keeps only the shown tier, so a crop has a match exactly when names are left.
    """
    ctx = [p for p in preds if p["condition"] == "context"]
    return sum(int(p["names_left"]) > 0 for p in ctx), len(ctx)


def names_left_summary(preds: list[dict], mine_only: bool = False) -> dict:
    """Mean names left after each step of condition 3, and how many crops end on one or zero."""
    ctx = [p for p in preds if p["condition"] == "context" and (not mine_only or str(p["is_me"]) == "1")]
    steps = np.array([[int(s) for s in p["names_left_steps"].split("|")] for p in ctx])
    return {"crops": len(ctx), "picture_only": round(float(steps[:, 0].mean()), 2),
            "after_pool": round(float(steps[:, 1].mean()), 2), "after_color": round(float(steps[:, 2].mean()), 2),
            "one_name": int((steps[:, 2] == 1).sum()), "no_name": int((steps[:, 2] == 0).sum()),
            "distribution": dict(sorted(Counter(steps[:, 2].tolist()).items()))}


def ratio_summary(preds: list[dict], condition: str = "rendered") -> dict[str, dict]:
    """Confidence per icon type. The ratio test value D1/D2 for every crop, as median, max and a count above 0.5."""
    out = {}
    for slot in ("champion", "spell", "augment", "item"):
        r = np.array([float(p["ratio"]) for p in preds if p["condition"] == condition and p["slot_type"] == slot])
        if len(r):
            out[slot] = {"crops": len(r), "median": round(float(np.median(r)), 3), "max": round(float(r.max()), 3),
                         "above_0.5": int((r > 0.5).sum())}
    return out


def step_predictions(context_rows: list[dict]) -> dict[str, float]:
    """Expected right single picks after each step of condition 3, from the flat posterior of each step.

    A step that leaves k names is right with probability 1 / k, the same rule as derivation 3.
    """
    steps = np.array([[int(s) for s in p["names_left_steps"].split("|")] for p in context_rows])
    names = ("picture only", "plus Mayhem list", "plus symbol color")
    return {name: float(sum(1.0 / k for k in steps[:, j] if k > 0)) for j, name in enumerate(names)}


def expected_single_pick(names_left: list[int]) -> float:
    """Expected accuracy of one pick when the true name is uniform over the names left.

    With a flat prior over the pool and a tint likelihood that is all or nothing, Bayes rule
    leaves a flat posterior over the k names still possible, so the pick is right with
    probability 1 / k. Crops with no name left count as wrong.
    """
    ks = [int(k) for k in names_left]
    return sum(1.0 / k for k in ks if k > 0) / len(ks)


# ---------------------------------------------------------------- uncertainty

def beta_lower_bound(successes: int, n: int, conf: float = 0.95, prior: tuple[float, float] = (1.0, 1.0)) -> float:
    """One sided Bayesian lower bound on accuracy with a Beta prior (flat by default).

    The posterior is Beta(a + successes, b + n - successes). With no errors and a flat prior
    the bound has the closed form (1 - conf) ** (1 / (n + 1)), close to 1 - 3 / n, the rule of three.
    """
    from scipy.stats import beta
    a, b = prior
    return float(beta.ppf(1.0 - conf, a + successes, b + n - successes))


def icon_level(records: list[dict]) -> dict[str, tuple[int, int]]:
    """Accuracy counted once per distinct icon instead of once per crop.

    The same icon shows up in many crops, and a matcher that gets an icon wrong gets every copy
    of it wrong. So an icon counts as right only if every crop of it is right. records are
    evaluate's per crop records for one condition. Returns icon type -> (icons right, icons),
    plus "all".
    """
    by_icon = defaultdict(list)
    for r in records:
        by_icon[(r["slot_type"], r["label"])].append(bool(r["correct"]))
    out = defaultdict(lambda: [0, 0])
    for (slot, _), oks in by_icon.items():
        for key in (slot, "all"):
            out[key][0] += all(oks)
            out[key][1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


# ---------------------------------------------------------------- the domain gap

def domain_gap_examples(results: dict[str, match.SlotResult], truth: dict[str, str]) -> list[dict]:
    """One labeled crop per icon type for the domain gap figure.

    Among crops naive gets wrong and condition 2 gets right, it takes the one with the median
    rendered correlation. Icon types where naive never fails get their median crop instead.
    Each example carries the correlation of the crop with the right icon in raw RGB (what naive
    sees) and after drawing (what condition 2 sees).
    """
    out = []
    for slot, res in results.items():
        if res.fit is None:
            continue
        X, R = (a.astype(np.float64) for a in match.naive_vectors(slot, res.crops, res.images))
        naive = {p["crop_file"]: p["pred_class"] for p in res.preds if p["condition"] == "naive"}
        index_of = {c["class_id"]: k for k, c in enumerate(res.classes)}
        rows = []
        for i, p in enumerate(_rendered_rows(res)):
            right = truth.get(p["crop_file"])
            if right not in index_of:
                continue
            members = np.flatnonzero(res.ref_class == index_of[right])
            j = int(members[res.fit.sim[i, members].argmax()])
            rows.append({"slot": slot, "crop_index": i, "ref": j, "crop_file": p["crop_file"],
                         "naive_right": naive.get(p["crop_file"]) == right, "rendered_right": p["pred_class"] == right,
                         "raw_rho": float(np.corrcoef(X[i], R[j])[0, 1]), "drawn_rho": float(res.fit.sim[i, j])})
        gap = [r for r in rows if not r["naive_right"] and r["rendered_right"]]
        pool = sorted(gap or rows, key=lambda r: r["drawn_rho"])
        if pool:
            out.append({**pool[len(pool) // 2], "naive_errors": len(gap)})
    return out


def fig_domain_gap(plt, results: dict[str, match.SlotResult], examples: list[dict], dest) -> None:
    """The official icon, the crop and the icon drawn the client's way, one column per icon type."""
    fig, axes = plt.subplots(3, len(examples), figsize=(1.6 * len(examples) + 0.6, 5.2))
    axes = np.atleast_2d(axes).reshape(3, len(examples))
    for col, ex in enumerate(examples):
        res = results[ex["slot"]]
        rend = res.fit.renderer
        official = match.composite(res.images[ex["ref"]], rend.bg)
        crop = res.crops[ex["crop_index"]]
        drawn = rend.ref_image(res.images[ex["ref"]], res.fit.scale)
        if rend.mask is not None:  # champions are compared inside a circle, so dim the rest
            drawn = drawn.copy()
            drawn[~rend.mask] *= 0.3
        panels = [(official, f"raw RGB ρ {ex['raw_rho']:.2f}"),
                  (crop, "naive gets it right" if ex["naive_right"] else "naive gets it wrong"),
                  (drawn, f"drawn ρ {ex['drawn_rho']:.3f}")]
        for row, (img, note) in enumerate(panels):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(False)
            if img.ndim == 2:
                ax.imshow(np.clip(img, 0, 255).astype(np.uint8), cmap="gray", vmin=0, vmax=255,
                          interpolation="nearest")
            else:
                ax.imshow(np.clip(img, 0, 255).astype(np.uint8), interpolation="nearest")
            ax.text(0.5, -0.06, note, transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#0b0b0b")
        axes[0, col].set_title(f"{ex['slot']}\ns = {res.fit.scale} px", fontsize=9, fontweight="normal",
                               color="#52514e")
    for row, label in enumerate(("official icon", "my crop", "drawn like the client")):
        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, ha="right",
                          va="center", fontsize=9, color="#52514e")
    fig.suptitle("The domain gap, one crop per icon type", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- derivation 1

def _best_time(fn, repeats: int = 3):
    """Run fn a few times, return its result and the fastest time."""
    best, out = float("inf"), None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return out, best


def distance_identity(result: match.SlotResult, max_crops: int = 150, seed: int = 0) -> dict:
    """Derivation 1 on real vectors. Distances computed pair by pair against sqrt(2 - 2 * correlation).

    Uses a fixed random sample of up to max_crops crops against every reference icon, checks
    that the nearest icon and the most correlated icon belong to the same class, and times
    both ways (fastest of three runs).
    """
    from scipy.spatial.distance import cdist

    X = result.fit.crop_vectors.astype(np.float64)
    R = result.fit.ref_vectors.astype(np.float64)
    if len(X) > max_crops:
        X = X[np.sort(np.random.default_rng(seed).choice(len(X), max_crops, replace=False))]
    direct, t_pairs = _best_time(lambda: cdist(X, R))
    S, t_matrix = _best_time(lambda: X @ R.T)
    via_corr = np.sqrt(np.maximum(2.0 - 2.0 * S, 0.0))
    same = result.ref_class[direct.argmin(axis=1)] == result.ref_class[S.argmax(axis=1)]
    return {"slot": result.slot, "crops": len(X), "references": len(R), "dims": R.shape[1],
            "max_abs_difference": float(np.abs(direct - via_corr).max()), "same_class": float(same.mean()),
            "seconds_pair_by_pair": t_pairs, "seconds_matrix_product": t_matrix}


# ---------------------------------------------------------------- derivation 2

@dataclass
class GainOffsetFit:
    gain: float       # a*, the contrast factor
    offset: float     # b*, the brightness shift
    rho: float        # Pearson correlation of crop and reference
    residual: float   # L* = total * (1 - rho^2)
    total: float      # the crop's total squared deviation from its own mean


def _flat(v) -> np.ndarray:
    return np.asarray(v, np.float64).ravel()


def gain_offset_fit(x, r) -> GainOffsetFit:
    """Derivation 2. Least squares gain a and offset b for x = a * r + b, from the closed form.

    b* = mean(x) - a* mean(r), a* = r_c . x_c / |r_c|^2, and the leftover error is
    |x_c|^2 (1 - rho^2), where x_c and r_c are x and r minus their means.
    """
    x, r = _flat(x), _flat(r)
    xc, rc = x - x.mean(), r - r.mean()
    gain = float(rc @ xc / (rc @ rc))
    rho = float(rc @ xc / (np.linalg.norm(rc) * np.linalg.norm(xc)))
    total = float(xc @ xc)
    return GainOffsetFit(gain, float(x.mean() - gain * r.mean()), rho, total * (1.0 - rho ** 2), total)


def gain_offset_lstsq(x, r) -> tuple[float, float, float]:
    """The same fit solved numerically, numpy's lstsq on the design matrix [r, 1]. Returns a, b, residual."""
    x, r = _flat(x), _flat(r)
    A = np.column_stack([r, np.ones_like(r)])
    (a, b), *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(a), float(b), float(np.sum((x - A @ np.array([a, b])) ** 2))


def naive_split(x, r) -> dict:
    """Derivation 2. Naive's squared distance, split exactly into shape, contrast and brightness.

    |x - r|^2 = |x_c|^2 (1 - rho^2) + (a* - 1)^2 |r_c|^2 + d (mean(x) - mean(r))^2
    """
    x, r = _flat(x), _flat(r)
    fit = gain_offset_fit(x, r)
    rc = r - r.mean()
    return {"shape": fit.residual, "contrast": (fit.gain - 1.0) ** 2 * float(rc @ rc),
            "brightness": x.size * float(x.mean() - r.mean()) ** 2,
            "distance_squared": float(np.sum((x - r) ** 2)), "gain": fit.gain, "rho": fit.rho}


def _rendered_rows(result: match.SlotResult) -> list[dict]:
    """Condition 2's prediction rows, one per crop, in crop order."""
    return [p for p in result.preds if p["condition"] == "rendered"]


def naive_failures(result: match.SlotResult, truth: dict[str, str]) -> list[dict]:
    """Naive's distance split for every labeled crop it gets wrong, for the right icon and for naive's pick.

    truth maps crop_file to the true class. The right class's member closest under naive's
    distance stands for the right icon.
    """
    X, R = (a.astype(np.float64) for a in match.naive_vectors(result.slot, result.crops, result.images))
    d2 = match.euclidean(X, R) ** 2
    pick = d2.argmin(axis=1)
    index_of = {c["class_id"]: k for k, c in enumerate(result.classes)}
    rows = []
    for i, p in enumerate(_rendered_rows(result)):
        right = index_of.get(truth.get(p["crop_file"], ""))
        if right is None or result.ref_class[pick[i]] == right:
            continue
        members = np.flatnonzero(result.ref_class == right)
        good = members[d2[i, members].argmin()]
        a, b = naive_split(X[i], R[good]), naive_split(X[i], R[pick[i]])
        rows.append({"crop_file": p["crop_file"], "crop_index": i, "right_ref": int(good), "pick_ref": int(pick[i]),
                     **{f"right_{k}": a[k] for k in ("shape", "contrast", "brightness", "gain", "rho")},
                     **{f"pick_{k}": b[k] for k in ("shape", "contrast", "brightness", "gain", "rho")}})
    return rows


def _standardize_rows(A: np.ndarray) -> np.ndarray:
    A = A - A.mean(axis=1, keepdims=True)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def gain_offset_ablation(result: match.SlotResult, truth: dict[str, str]) -> dict:
    """Accuracy with the drawing step and the gain/offset fit each switched on or off.

    raw, fixed            condition 1, raw pixels with gain 1 and offset 0
    raw, best fit         raw pixels, standardized, which by derivation 2 fits the best gain and offset per pair
    drawn, fixed          the client style drawing of condition 2, compared without standardizing
    drawn, best fit       condition 2

    The two corner cells come from the prediction rows, so they match the accuracy table.
    """
    X, R = (a.astype(np.float64) for a in match.naive_vectors(result.slot, result.crops, result.images))
    raw_fit = result.ref_class[(_standardize_rows(X) @ _standardize_rows(R).T).argmax(axis=1)]
    rend = result.fit.renderer
    Xd = np.stack([rend.crop_view(c) for c in result.crops]).astype(np.float64)
    Rd = np.stack([rend.ref_view(img, result.fit.scale) for img in result.images]).astype(np.float64)
    drawn_fixed = result.ref_class[match.euclidean(Xd, Rd).argmin(axis=1)]

    index_of = {c["class_id"]: k for k, c in enumerate(result.classes)}
    naive = {p["crop_file"]: p["pred_class"] for p in result.preds if p["condition"] == "naive"}
    rendered = _rendered_rows(result)
    keep = [i for i, p in enumerate(rendered) if truth.get(p["crop_file"]) in index_of]
    files = [rendered[i]["crop_file"] for i in keep]
    right = np.array([index_of[truth[f]] for f in files])

    def share(pred) -> float:
        return float(np.mean(np.asarray(pred) == right)) if keep else float("nan")

    return {"slot": result.slot, "crops": len(keep),
            "raw, fixed": share([index_of[naive[f]] for f in files]),
            "raw, best fit": share(raw_fit[keep]),
            "drawn, fixed": share(drawn_fixed[keep]),
            "drawn, best fit": share([index_of[rendered[i]["pred_class"]] for i in keep])}


def fig_naive_split(plt, rows: list[dict], dest, slot: str = "augment", colors=("#eb6834", "#2a78d6")) -> None:
    """Median shape, contrast and brightness parts of naive's distance, right icon against naive's pick."""
    parts = ["shape", "contrast", "brightness"]
    right = [float(np.median([r[f"right_{k}"] for r in rows])) / 1e6 for k in parts]
    pick = [float(np.median([r[f"pick_{k}"] for r in rows])) / 1e6 for k in parts]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    y = np.arange(len(parts))
    h = 0.32
    for vals, off, color, label in ((right, -h / 2 - 0.02, colors[0], "the right icon"),
                                    (pick, h / 2 + 0.02, colors[1], "naive's pick")):
        ax.barh(y + off, vals, height=h, color=color, label=label, zorder=2)
        for yy, v in zip(y, vals):
            ax.annotate(f"{v:.1f}", (v, yy + off), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#0b0b0b")
    ax.set_yticks(y)
    ax.set_yticklabels([r"shape  $\Vert x_c\Vert^2(1-\rho^2)$", r"contrast  $(a^*-1)^2\Vert r_c\Vert^2$",
                        r"brightness  $d\,(\bar{x}-\bar{r})^2$"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(right + pick) * 1.15)
    ax.set_xlabel("median over the crops naive gets wrong, millions")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Why naive picks the wrong {slot} ({len(rows)} crops)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- derivation 3

def bayes_posterior(result: match.SlotResult, pool: list[dict]) -> list[dict]:
    """Derivation 3 the long way. Bayes rule over every enabled augment in the pool, for every crop.

    prior       1 / N for each of the N enabled augments on the wiki list
    likelihood  1 if the augment is drawn with the crop's picture class (condition 2's pick) and
                its tier matches the symbol color, else 0
    posterior   prior times likelihood, divided by their sum (the evidence)

    Returns one row per crop with the evidence, the posterior's support and its largest value,
    next to the names condition 3 left. When no augment fits, the evidence is 0 and Bayes rule
    has nothing to normalize.
    """
    index_of = {c["class_id"]: k for k, c in enumerate(result.classes)}
    classes_of = defaultdict(set)
    for k, pairs in match.pool_by_class(pool, result.refs, result.ref_class).items():
        for pair in pairs:
            classes_of[pair].add(k)
    hypotheses = list(dict.fromkeys((p["name"], p["rarity"]) for p in pool))
    prior = np.full(len(hypotheses), 1.0 / len(hypotheses))
    rows = []
    for p in result.preds:
        if p["condition"] != "context":
            continue
        k, shown = index_of[p["pred_class"]], match.TINT_RARITY.get(p["glyph_tint"], "")
        likelihood = np.array([float(k in classes_of[(name, rarity)] and rarity in (shown, ""))
                               for name, rarity in hypotheses])
        evidence = float(likelihood @ prior)
        posterior = likelihood * prior / evidence if evidence > 0 else np.zeros_like(prior)
        support = {match.pool_key(name) for (name, _), q in zip(hypotheses, posterior) if q > 0}
        listed = {match.pool_key(n) for n in p.get("names_left_list", "").split("|") if n.strip()}
        rows.append({"crop_file": p["crop_file"], "evidence": evidence, "support": len(support),
                     "max_posterior": float(posterior.max()), "names_left": int(p["names_left"]),
                     "same_names": support == listed})
    return rows


def hits_distribution(names_left: list[int]) -> dict:
    """Derivation 3. How many single picks come out right if every crop is a coin with p = 1 / names left.

    A sum of independent Bernoulli variables with different p follows a Poisson binomial
    distribution. Its pmf comes from convolving the crops in one at a time. Crops with no
    name left can't be right.
    """
    ps = np.array([1.0 / int(k) if int(k) > 0 else 0.0 for k in names_left])
    pmf = np.array([1.0])
    for p in ps:
        pmf = np.convolve(pmf, [1.0 - p, p])
    cdf = np.cumsum(pmf)
    return {"crops": len(ps), "mean": float(ps.sum()), "sd": float(np.sqrt(np.sum(ps * (1 - ps)))),
            "low": int(np.searchsorted(cdf, 0.025)), "high": int(np.searchsorted(cdf, 0.975)), "pmf": pmf}


def hits_p_value(dist: dict, measured: int) -> float:
    """Two sided p value of a measured count under hits_distribution: twice the smaller tail, at most 1."""
    pmf = dist["pmf"]
    lower, upper = float(pmf[:measured + 1].sum()), float(pmf[measured:].sum())
    return min(1.0, 2.0 * min(lower, upper))


def fig_hits_prediction(plt, dist: dict, dest, measured: int | None = None, color: str = "#1baf7a") -> None:
    """The predicted distribution of right single picks, its 95% range, and the measured count if there is one."""
    from matplotlib.ticker import MaxNLocator
    pmf, n = dist["pmf"], dist["crops"]
    lo_plot = max(0, int(dist["mean"] - 4 * dist["sd"]))
    hi_plot = min(n, int(np.ceil(dist["mean"] + 4 * dist["sd"])))
    if measured is not None:
        lo_plot, hi_plot = max(0, min(lo_plot, measured - 1)), min(n, max(hi_plot, measured + 1))
    k = np.arange(lo_plot, hi_plot + 1)
    inside = (k >= dist["low"]) & (k <= dist["high"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(k[inside], pmf[k[inside]], width=0.7, color=color, zorder=2, label="inside the 95% range")
    ax.bar(k[~inside], pmf[k[~inside]], width=0.7, color=color, alpha=0.35, zorder=2, label="outside it")
    ax.axvline(dist["mean"], color="#52514e", linewidth=1, zorder=3, label=f"expected {dist['mean']:.1f}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if measured is not None:
        ax.plot([measured], [pmf[measured]], marker="o", markersize=9, color="#0b0b0b",
                markeredgecolor="#fcfcfb", markeredgewidth=2, zorder=4)
        ax.annotate(f"measured {measured}", (measured, pmf[measured]), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=8, color="#0b0b0b")
    ax.set_xlabel(f"right single picks out of {n}")
    ax.set_ylabel("probability")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"Predicted before hovering, 95% range {dist['low']} to {dist['high']}", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- derivation 4

def zero_error_bounds(n: int, conf: float = 0.95) -> dict:
    """Derivation 4. Lower bounds on accuracy after n right out of n, in closed form.

    exact one sided      (1 - conf) ** (1 / n), from P(no errors) = (1 - e) ** n
    flat prior Bayes     (1 - conf) ** (1 / (n + 1)), the Beta(n + 1, 1) posterior
    rule of three        1 - 3 / n, since ln 20 is about 3
    Wilson two sided     n / (n + z ** 2) with z for a two sided interval (1.96 at 95%)
    Wilson one sided     the same with the one sided z (1.645 at 95%)
    exact two sided      (alpha / 2) ** (1 / n), what Wilson two sided approximates
    """
    from scipy.stats import norm
    alpha = 1.0 - conf
    z_two, z_one = float(norm.ppf(1 - alpha / 2)), float(norm.ppf(1 - alpha))
    return {"n": n, "exact one sided": alpha ** (1 / n), "flat prior Bayes": alpha ** (1 / (n + 1)),
            "rule of three": 1 - 3 / n, "Wilson two sided": n / (n + z_two ** 2),
            "Wilson one sided": n / (n + z_one ** 2), "exact two sided": (alpha / 2) ** (1 / n)}


def accuracy_bounds(x: int, n: int, conf: float = 0.95) -> dict:
    """Derivation 4 for any x right out of n. With x = n every entry equals zero_error_bounds.

    exact one sided      Clopper-Pearson, the conf quantile of Beta(x, n - x + 1) from below
    flat prior Bayes     the 1 - conf quantile of the posterior Beta(x + 1, n - x + 1)
    rule of three        only defined with no errors
    Wilson two sided     lower end of the 95% Wilson interval, z = 1.96
    Wilson one sided     the same with z = 1.645
    exact two sided      Clopper-Pearson with alpha / 2 in the lower tail
    """
    from scipy.stats import beta, norm
    alpha = 1.0 - conf
    exact = (lambda a: float(beta.ppf(a, x, n - x + 1))) if x > 0 else (lambda a: 0.0)
    return {"n": n, "right": x, "exact one sided": exact(alpha),
            "flat prior Bayes": float(beta.ppf(alpha, x + 1, n - x + 1)),
            "rule of three": 1 - 3 / n if x == n else float("nan"),
            "Wilson two sided": evaluate.wilson(x, n, float(norm.ppf(1 - alpha / 2)))[0],
            "Wilson one sided": evaluate.wilson(x, n, float(norm.ppf(1 - alpha)))[0],
            "exact two sided": exact(alpha / 2)}
