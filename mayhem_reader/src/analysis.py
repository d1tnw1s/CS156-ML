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
    expected_single_pick accuracy of the single pick if ties between identical icons are coin flips
    beta_lower_bound     Bayesian lower bound on accuracy, next to Wilson's interval
"""

from __future__ import annotations

import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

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
    out = []
    for p in pool:
        named = match.icons_named(p["key"], by_name, refs)
        j = index_of_id.get(p["picture_ref_id"])
        if not named or j is None:
            continue
        name_classes = {int(ref_class[k]) for k in named}
        if int(ref_class[j]) in name_classes:
            continue
        out.append({"augment": p["name"], "tier": p["rarity"].removeprefix("k"),
                    "wiki_icon_looks_like": classes[int(ref_class[j])]["name_en"],
                    "link_corr": p["link_corr"],
                    "communitydragon_picture": " / ".join(sorted({classes[c]["name_en"] for c in name_classes}))})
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
