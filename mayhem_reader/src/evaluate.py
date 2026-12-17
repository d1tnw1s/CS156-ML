"""Score the matcher against your labels and make the figures for the writeup.

Run after match.py, once labels.csv from the review page is saved as data/labels.csv.

Inputs
    data/labels.csv                     from the review page
    data/predictions/predictions.csv    from match.py
    data/predictions/classes.csv        from match.py
    data/predictions/calibration.csv    from match.py
    data/augment_names.csv              optional, true names you typed for your own augments

Outputs
    results/metrics.csv              accuracy per condition and icon type
    results/results.md               tables to paste into the writeup
    figures/calibration.png          match strength against drawing size, the label free fit
    figures/accuracy.png             accuracy per icon type and condition, with 95% intervals
    figures/hand_check.png           accuracy after hand checking the least confident crops
    figures/augment_pictures.png     how many augments share a picture, and what context removes
    figures/mistakes.png             crops the rendered condition got wrong (or was least sure of)

Definitions
    accuracy          share of reviewed crops whose top guess equals the label
    top 5 accuracy    share whose label is among the five closest classes
    Wilson interval   95% interval for a proportion. With x right out of n, p = x / n, z = 1.96:
                      (p + z^2/2n +- z * sqrt(p(1 - p)/n + z^2/4n^2)) / (1 + z^2/n)
    hand check budget sort crops by the ratio d1/d2, least confident first, and fix the first k
                      by hand. Accuracy afterwards is 1 - (errors left in the other N - k) / N.
                      The budget at a target is the smallest k / N that reaches it.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
SLOT_TYPES = ("champion", "spell", "augment", "item")
CONDITIONS = ("naive", "rendered")
COLORS = {"naive": "#2a78d6", "rendered": "#eb6834", "context": "#1baf7a"}  # validated categorical slots
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e2e1dc", "#fcfcfb"


# ---------------------------------------------------------------- loading

def read_csv(path: Path) -> list[dict]:
    """All rows of a CSV file as dicts."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm_name(s: str) -> str:
    """Comparison key for an augment name, in English or Korean.

    Drops spaces and punctuation, and a leading "Quest:" ("퀘스트:"), which the wiki writes and
    CommunityDragon's Mayhem copies leave out.
    """
    key = re.sub(r"[^0-9a-z가-힣]+", "", (s or "").lower())
    for prefix in ("quest", "퀘스트"):
        if key.startswith(prefix) and len(key) > len(prefix):
            key = key[len(prefix):]
    return key


def korean_names(refs_dir: Path | None) -> dict[str, str]:
    """Korean augment name key -> English name key, from the reference manifest.

    The Korean client's tooltips show Korean names, so you can type true names either way.
    """
    path = refs_dir / "manifest.csv" if refs_dir else None
    if not path or not path.exists():
        return {}
    return {norm_name(r["name_ko"]): norm_name(r["name_en"]) for r in read_csv(path)
            if r["kind"] == "augment" and r.get("name_ko", "").strip()}


def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for x successes in n trials (95% for z = 1.96).

    It inverts the normal test |p_hat - p| <= z * sqrt(p (1 - p) / n), so unlike the plain
    normal interval it stays inside [0, 1] and still has width when x = n.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def budget_curve(correct: np.ndarray, ratio: np.ndarray):
    """Accuracy after checking the k least confident crops by hand, for k = 0..N."""
    order = np.argsort(-ratio, kind="stable")       # least confident first
    wrong = (~correct[order]).astype(int)
    n = len(correct)
    errors_left = wrong.sum() - np.r_[0, np.cumsum(wrong)]
    return np.arange(n + 1) / n, 1 - errors_left / n


def budget_at(share: np.ndarray, acc: np.ndarray, target: float) -> float:
    """Smallest share of crops to check by hand before the table reaches the target accuracy."""
    ok = np.flatnonzero(acc >= target - 1e-12)
    return float(share[ok[0]]) if len(ok) else 1.0


# ---------------------------------------------------------------- scoring

def score(labels: list[dict], preds: list[dict], classes: list[dict] = ()):
    """Join labels with predictions. Returns per crop records for each condition.

    A class id is "kind:ref_id" of its first icon. When classes get regrouped (say, two augment
    icons merge into one picture), a label made on an older review page can name an id that no
    longer exists. It then counts as the class that now holds that icon.
    """
    current = {c["class_id"] for c in classes}
    holder = {f"{c['kind']}:{rid}": c["class_id"] for c in classes for rid in c["ref_ids"].split("|")}
    lab = {}
    unknown = Counter()
    for r in labels:
        if r.get("reviewed") != "1" or not r.get("label_class"):
            continue
        if r["status"] == "unknown" or r["label_class"] == "unknown":
            unknown[r["slot_type"]] += 1
            continue
        cid = r["label_class"]
        lab[r["crop_file"]] = cid if cid in current or not current else holder.get(cid, cid)
    recs = defaultdict(list)
    for p in preds:
        if p["condition"] not in CONDITIONS or p["crop_file"] not in lab:
            continue
        top = p["top5"].split("|")
        recs[p["condition"]].append({
            "crop_file": p["crop_file"], "slot_type": p["slot_type"], "label": lab[p["crop_file"]],
            "pred": p["pred_class"], "correct": p["pred_class"] == lab[p["crop_file"]],
            "top5": lab[p["crop_file"]] in top, "ratio": float(p["ratio"])})
    return recs, unknown


def metrics_table(recs) -> list[dict]:
    """Accuracy, Wilson interval, top 5 accuracy and hand check budgets per condition and icon type."""
    rows = []
    for cond in CONDITIONS:
        for slot in SLOT_TYPES + ("all",):
            r = [x for x in recs.get(cond, []) if slot == "all" or x["slot_type"] == slot]
            if not r:
                continue
            n, x = len(r), sum(e["correct"] for e in r)
            lo, hi = wilson(x, n)
            correct = np.array([e["correct"] for e in r])
            share, acc = budget_curve(correct, np.array([e["ratio"] for e in r]))
            rows.append({"condition": cond, "slot_type": slot, "n": n, "correct": x,
                         "accuracy": round(x / n, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "top5_accuracy": round(sum(e["top5"] for e in r) / n, 4),
                         "budget_99": round(budget_at(share, acc, 0.99), 4),
                         "budget_100": round(budget_at(share, acc, 1.0), 4)})
    return rows


def name_level(names_path: Path, preds: list[dict], refs_dir: Path | None = None) -> dict | None:
    """Augment names: picture only (any augment with the picture), plus pool, plus rarity cue.

    When several augments share one icon at one tier, condition 3's single pick among them is a
    guess. So the report also counts how often the true name is among the names still possible,
    and how many names that set holds on average.
    """
    if not names_path.exists():
        return None
    truth = {r["crop_file"]: r["true_name"] for r in read_csv(names_path) if r.get("true_name", "").strip()}
    if not truth:
        return None
    by = {(p["condition"], p["crop_file"]): p for p in preds if p["slot_type"] == "augment"}
    korean = korean_names(refs_dir)
    out = {"n": 0, "picture_has_name": 0, "picture_only": 0, "plus_pool": 0, "plus_rarity": 0, "no_name": 0,
           "in_set": 0, "set_size": 0, "ties": 0, "rows": []}
    for crop, name in truth.items():
        rend, ctx = by.get(("rendered", crop)), by.get(("context", crop))
        if not rend or not ctx:
            continue
        t = norm_name(name)
        t = korean.get(t, t)
        still = [n.strip() for n in ctx.get("names_left_list", "").split("|") if n.strip()]
        out["n"] += 1
        out["picture_only"] += norm_name(rend["pred_member_name"]) == t
        out["plus_pool"] += norm_name(ctx.get("pool_member_name", "")) == t
        out["plus_rarity"] += norm_name(ctx["pred_member_name"]) == t
        out["no_name"] += not ctx["pred_member_name"]
        out["in_set"] += t in {norm_name(n) for n in still}
        out["set_size"] += len(still)
        out["ties"] += len(still) > 1
        out["rows"].append({"crop_file": crop, "true": name, "picture_only": rend["pred_member_name"],
                            "plus_pool": ctx.get("pool_member_name", ""), "plus_rarity": ctx["pred_member_name"],
                            "still_possible": " | ".join(still), "tint": ctx.get("glyph_tint", "")})
    if not out["n"]:
        return None
    # names typed by copying the guesses would make condition 3 grade itself
    out["copied"] = out["plus_rarity"] == out["n"] and out["ties"] >= 3
    return out


# ---------------------------------------------------------------- figures

def setup_matplotlib():
    """Matplotlib with the project's plot style. Returns pyplot.

    Outside a notebook it switches to the headless Agg backend, since figures only get saved.
    """
    import matplotlib
    if "inline" not in matplotlib.get_backend():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})
    return plt


def fig_calibration(plt, calibration: list[dict], dest: Path) -> None:
    """Mean best correlation against drawing size, one panel per icon type, chosen size marked."""
    slots = [s for s in SLOT_TYPES if any(r["slot_type"] == s for r in calibration)]
    fig, axes = plt.subplots(1, len(slots), figsize=(2.15 * len(slots), 2.7), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, slot in zip(axes, slots):
        rows = [r for r in calibration if r["slot_type"] == slot]
        x = [int(r["scale"]) for r in rows]
        y = [float(r["mean_best_corr"]) for r in rows]
        ax.plot(x, y, color=COLORS["rendered"], linewidth=2, marker="o", markersize=5)
        chosen = [r for r in rows if str(r["chosen"]) == "1"][0]
        ax.plot([int(chosen["scale"])], [float(chosen["mean_best_corr"])], marker="o", markersize=9,
                color=COLORS["rendered"], markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(0.97, 0.05, f"chosen {chosen['scale']} px", transform=ax.transAxes, ha="right", va="bottom",
                color=INK, fontsize=9)
        ax.set_title(slot)
        ax.set_xlabel("drawing size (px)")
        ax.xaxis.set_major_locator(plt.matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    axes[0].set_ylabel("mean best correlation")
    fig.suptitle("The client's drawing size, found without labels", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def fig_accuracy(plt, table: list[dict], dest: Path) -> None:
    """Top 1 accuracy per icon type and condition, with 95% Wilson intervals as error bars."""
    slots = [s for s in SLOT_TYPES + ("all",) if any(r["slot_type"] == s for r in table)]
    width, gap = 0.36, 0.04
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    for i, cond in enumerate(CONDITIONS):
        for j, slot in enumerate(slots):
            r = next((t for t in table if t["condition"] == cond and t["slot_type"] == slot), None)
            if not r:
                continue
            x = j + (i - 0.5) * (width + gap)
            ax.bar(x, r["accuracy"], width, color=COLORS[cond], label=cond if j == 0 else None, zorder=2)
            ax.errorbar(x, r["accuracy"], yerr=[[r["accuracy"] - r["ci_low"]], [r["ci_high"] - r["accuracy"]]],
                        color=INK2, capsize=3, linewidth=1, zorder=3)
            label = "100%" if r["accuracy"] >= 0.9995 else f"{r['accuracy']:.1%}"
            ax.annotate(label, (x, r["ci_high"]), textcoords="offset points",
                        xytext=(0, 3), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(slots)))
    ax.set_xticklabels([f"{s}\n(n={next(t['n'] for t in table if t['slot_type'] == s)})" for s in slots])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("top 1 accuracy")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Accuracy by icon type, 95% Wilson intervals", loc="left")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def fig_hand_check(plt, recs, dest: Path, conditions=("naive",)) -> None:
    """Accuracy of the whole table after hand checking the least confident crops first, against random order.

    Shows naive only by default. Rendered makes no mistakes on these games, so its curve would be a
    flat line at 100%.
    """
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for cond in conditions:
        r = recs.get(cond, [])
        if not r:
            continue
        correct = np.array([e["correct"] for e in r])
        share, acc = budget_curve(correct, np.array([e["ratio"] for e in r]))
        ax.plot(share, acc, color=COLORS[cond], linewidth=2, label=f"{cond}, least confident first")
        ax.plot([0, 1], [acc[0], 1], color=COLORS[cond], linewidth=1.2, linestyle=(0, (3, 3)),
                label=f"{cond}, random order")
        b = budget_at(share, acc, 0.99)
        if 0 < b < 1:
            ax.plot([b], [0.99], marker="o", markersize=8, color=COLORS[cond], markeredgecolor=SURFACE,
                    markeredgewidth=2, zorder=4)
            ax.annotate(f"{b:.0%} checked", (b, 0.99), textcoords="offset points", xytext=(8, -14),
                        fontsize=8, color=INK)
    ax.axhline(0.99, color=INK2, linewidth=0.8, label="99% target", zorder=1)
    ax.set_xlabel("share of crops checked by hand")
    ax.set_ylabel("accuracy of the whole table")
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Hand check budget for naive, least confident crops first", loc="left")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def fig_augment_pictures(plt, classes: list[dict], preds: list[dict], dest: Path) -> dict:
    """How many augments share each picture, and how many names condition 3 leaves per crop.

    Returns the numbers behind the figure, or an empty dict when there are no augments.
    """
    aug = [c for c in classes if c["kind"] == "augment"]
    ctx = [p for p in preds if p["condition"] == "context"]
    if not aug:
        return {}
    shared = Counter(int(c["n_names"]) for c in aug)
    summary = {"pictures": len(aug), "icons": sum(len(c["ref_ids"].split("|")) for c in aug),
               "single": shared.get(1, 0), "max_shared": max(shared)}
    fig, axes = plt.subplots(1, 2 if ctx else 1, figsize=(8.4 if ctx else 4.6, 3.2))
    axes = np.atleast_1d(axes)
    ks = sorted(shared)
    axes[0].bar(ks, [shared[k] for k in ks], width=0.8, color=COLORS["rendered"], zorder=2)
    axes[0].set_xlabel("augments that use the same picture")
    axes[0].set_ylabel("pictures")
    axes[0].set_title(f"{summary['icons']} augment icons, {summary['pictures']} distinct pictures", loc="left")
    if ctx:
        steps = np.array([[int(s) for s in p["names_left_steps"].split("|")] for p in ctx])
        means = steps.mean(axis=0)
        labels = ["picture\nonly", "plus\nMayhem list", "plus\nsymbol color"]
        bars = axes[1].bar(range(3), means, width=0.6, color=COLORS["context"], zorder=2)
        for b, m in zip(bars, means):
            axes[1].annotate(f"{m:.1f}", (b.get_x() + b.get_width() / 2, m), textcoords="offset points",
                             xytext=(0, 3), ha="center", fontsize=9, color=INK)
        axes[1].set_xticks(range(3))
        axes[1].set_xticklabels(labels)
        axes[1].set_ylabel("names still possible")
        axes[1].set_ylim(0, means.max() * 1.25)
        n_one, n_none = int((steps[:, -1] == 1).sum()), int((steps[:, -1] == 0).sum())
        one, none = n_one / len(ctx), n_none / len(ctx)
        axes[1].set_title(f"Names still possible, mean of {len(ctx)} crops", loc="left")
        axes[1].text(0.98, 0.96, f"one name left for {n_one} crops\nno name left for {n_none} "
                     f"{'crop' if n_none == 1 else 'crops'}", transform=axes[1].transAxes, ha="right", va="top",
                     fontsize=8, color=INK2)
        summary.update(steps_mean=[round(float(m), 2) for m in means], narrowed_to_one=round(one, 4),
                       no_name=round(none, 4), crops=len(ctx))
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)
    return summary


def fig_mistakes(plt, recs, classes: list[dict], crops_dir: Path, refs_dir: Path, dest: Path) -> str:
    """Rendered condition mistakes as crop, guess and label side by side. Returns the figure title.

    With no mistakes it shows the 8 least confident crops instead.
    """
    from PIL import Image
    first_ref = {c["class_id"]: c["ref_files"].split("|")[0] for c in classes}
    name = {c["class_id"]: c["name_en"] for c in classes}
    r = recs.get("rendered", [])
    wrong = [e for e in r if not e["correct"]]
    title = "Rendered condition, mistakes"
    if not wrong:
        wrong = sorted(r, key=lambda e: -e["ratio"])[:8]
        title = "No mistakes. The 8 least confident crops instead"
    wrong = wrong[:12]
    if not wrong:
        return ""
    fig, axes = plt.subplots(len(wrong), 3, figsize=(5.4, 1.35 * len(wrong) + 0.6))
    axes = np.atleast_2d(axes)
    for row, e in zip(axes, wrong):
        imgs = [(crops_dir / e["crop_file"], "your crop"),
                (refs_dir / first_ref.get(e["pred"], ""), "guess " + name.get(e["pred"], e["pred"])),
                (refs_dir / first_ref.get(e["label"], ""), "label " + name.get(e["label"], e["label"]))]
        for ax, (path, caption) in zip(row, imgs):
            ax.axis("off")
            if path.is_file():
                icon = Image.open(path).convert("RGBA")
                slot_bg = Image.new("RGBA", icon.size, (3, 10, 18, 255))  # augment art is white on transparent
                slot_bg.alpha_composite(icon)
                ax.imshow(slot_bg.convert("RGB"))
            ax.set_title(caption[:34], fontsize=7, color=INK2, fontweight="normal")
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)
    plt.close(fig)
    return title


# ---------------------------------------------------------------- report

def pct(x: float) -> str:
    """A share as a percentage with one decimal, or n/a for NaN."""
    return "n/a" if x != x else f"{x:.1%}"


def write_report(path: Path, table, unknown, calibration, aug_summary, names, n_labels) -> None:
    """results.md, the tables in Markdown."""
    lines = ["# Results", "", f"Reviewed crops with a label: {n_labels}. "
             f"Crops marked as not in the reference set: {sum(unknown.values())} "
             f"({', '.join(f'{k} {v}' for k, v in unknown.items()) or 'none'}).", ""]
    lines += ["## Accuracy", "", "| condition | icon type | n | accuracy | 95% interval | top 5 | hand check for 99% |",
              "|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['condition']} | {r['slot_type']} | {r['n']} | {pct(r['accuracy'])} | "
                     f"{pct(r['ci_low'])} to {pct(r['ci_high'])} | {pct(r['top5_accuracy'])} | {pct(r['budget_99'])} |")
    lines += ["", "## Drawing size chosen without labels", "", "| icon type | size | mean best correlation |",
              "|---|---|---|"]
    for r in calibration:
        if r["chosen"] == "1":
            lines.append(f"| {r['slot_type']} | {r['scale']} px | {r['mean_best_corr']} |")
    if aug_summary:
        lines += ["", "## Augment pictures", "",
                  f"{aug_summary['icons']} official augment icons collapse into {aug_summary['pictures']} distinct "
                  f"pictures. {aug_summary['single']} pictures belong to one augment, the busiest to "
                  f"{aug_summary['max_shared']}."]
        if "steps_mean" in aug_summary:
            s = aug_summary["steps_mean"]
            lines.append(f"Per crop, augment names still possible: {s[0]} from the picture, {s[1]} after the "
                         f"Mayhem pool, {s[2]} after the rarity cue. Narrowed to exactly one augment: "
                         f"{pct(aug_summary['narrowed_to_one'])} of {aug_summary['crops']} crops. Left with no "
                         f"name, because no augment on the list has that picture in that color: "
                         f"{pct(aug_summary.get('no_name', 0.0))}.")
    if names:
        n = names["n"]
        lines += ["", "## Augment names (crops you named by hand)", "",
                  "| method | right name | share |", "|---|---|---|",
                  f"| picture only, first augment with that picture | {names['picture_only']} of {n} | {pct(names['picture_only'] / n)} |",
                  f"| plus Mayhem pool | {names['plus_pool']} of {n} | {pct(names['plus_pool'] / n)} |",
                  f"| plus rarity from tint | {names['plus_rarity']} of {n} | {pct(names['plus_rarity'] / n)} |",
                  f"| true name among the names still possible | {names['in_set']} of {n} | {pct(names['in_set'] / n)} |",
                  "", f"With the rarity cue, condition 3 gave no name for {names['no_name']} of {n} (counted as wrong). "
                      f"On average {names['set_size'] / n:.2f} names were still possible, and {names['ties']} crops "
                      f"had more than one, where the single pick is a guess between identical icons."]
        if names["copied"]:
            lines += ["", f"Warning. Every typed name equals condition 3's own pick, including {names['ties']} crops "
                          f"with several possible names. If true_name was copied from my_guess, this table "
                          f"measures the model against itself. Hover those augments in the client instead."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass
class Evaluation:
    """Everything one evaluation produces."""
    recs: dict              # per condition, one record per labeled crop
    unknown: Counter        # crops marked as not in the reference set, per icon type
    table: list[dict]       # metrics.csv rows
    names: dict | None      # augment name scores, when true names exist
    aug_summary: dict       # augment picture and names left statistics
    figures: dict           # figure name -> path
    n_labels: int


def write_table(path: Path, rows: list[dict]) -> None:
    """Write dict rows to CSV with the first row's keys as columns. Skips empty lists."""
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def draw_figures(recs, table, classes, preds, calibration, crops_dir: Path, refs_dir: Path,
                 figures_dir: Path) -> tuple[dict, dict]:
    """Draw every figure into figures_dir. Returns the figure paths and the augment summary."""
    plt = setup_matplotlib()
    paths = {"calibration": figures_dir / "calibration.png"}
    fig_calibration(plt, calibration, paths["calibration"])
    aug_summary = fig_augment_pictures(plt, classes, preds, figures_dir / "augment_pictures.png")
    if aug_summary:
        paths["augment_pictures"] = figures_dir / "augment_pictures.png"
    if table:
        paths.update(accuracy=figures_dir / "accuracy.png", hand_check=figures_dir / "hand_check.png",
                     mistakes=figures_dir / "mistakes.png")
        fig_accuracy(plt, table, paths["accuracy"])
        fig_hand_check(plt, recs, paths["hand_check"])
        fig_mistakes(plt, recs, classes, crops_dir, refs_dir, paths["mistakes"])
    return paths, aug_summary


def run(labels_path: Path, pred_dir: Path, names_path: Path, crops_dir: Path, refs_dir: Path,
        results_dir: Path, figures_dir: Path) -> Evaluation:
    """Score the predictions in pred_dir against your labels, write tables and figures."""
    if not labels_path.exists():
        raise SystemExit(f"No labels at {labels_path}. Download labels.csv from the review page and move it there.")
    labels = read_csv(labels_path)
    preds = read_csv(pred_dir / "predictions.csv")
    classes = read_csv(pred_dir / "classes.csv")
    calibration = read_csv(pred_dir / "calibration.csv")
    recs, unknown = score(labels, preds, classes)
    table = metrics_table(recs)
    names = name_level(names_path, preds, refs_dir)

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_table(results_dir / "metrics.csv", table)
    if names:
        write_table(results_dir / "augment_names_scored.csv", names["rows"])
    figures, aug_summary = draw_figures(recs, table, classes, preds, calibration, crops_dir, refs_dir, figures_dir)
    n_labels = len(recs.get("rendered", []))
    write_report(results_dir / "results.md", table, unknown, calibration, aug_summary, names, n_labels)
    return Evaluation(recs, unknown, table, names, aug_summary, figures, n_labels)


def print_summary(ev: Evaluation) -> None:
    """The accuracy table and the augment name scores, as plain text."""
    print(f"Scored {ev.n_labels} reviewed crops.\n")
    print(f"{'condition':<10} {'type':<9} {'n':>5} {'accuracy':>9} {'95% interval':>17} {'top 5':>7} {'check for 99%':>14}")
    for r in ev.table:
        print(f"{r['condition']:<10} {r['slot_type']:<9} {r['n']:>5} {pct(r['accuracy']):>9} "
              f"{pct(r['ci_low']):>8}-{pct(r['ci_high']):<8} {pct(r['top5_accuracy']):>7} {pct(r['budget_99']):>14}")
    names = ev.names
    if names:
        print(f"\nAugment names you typed ({names['n']}): picture only {names['picture_only']}, "
              f"plus pool {names['plus_pool']}, plus rarity {names['plus_rarity']}, "
              f"true name among those still possible {names['in_set']}")
        if names["copied"]:
            print(f"Warning. Every typed name equals condition 3's pick, including {names['ties']} ties between "
                  f"identical icons. Make sure true_name came from the client, not from my_guess.")


def main() -> None:
    """Command line entry point. See the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=REPO_DIR / "data" / "labels.csv")
    ap.add_argument("--pred", type=Path, default=REPO_DIR / "data" / "predictions")
    ap.add_argument("--names", type=Path, default=REPO_DIR / "data" / "augment_names.csv")
    ap.add_argument("--crops", type=Path, default=REPO_DIR / "data" / "crops")
    ap.add_argument("--refs", type=Path, default=REPO_DIR / "data" / "refs")
    ap.add_argument("--results", type=Path, default=REPO_DIR / "results")
    ap.add_argument("--figures", type=Path, default=REPO_DIR / "figures")
    args = ap.parse_args()
    ev = run(args.labels, args.pred, args.names, args.crops, args.refs, args.results, args.figures)
    print_summary(ev)
    print(f"\nTables: {args.results / 'results.md'}\nFigures: {args.figures}")


if __name__ == "__main__":
    main()
