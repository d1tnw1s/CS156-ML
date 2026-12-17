"""Unit tests for analysis.py on small synthetic inputs."""

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import analysis  # noqa: E402
import evaluate  # noqa: E402
import match  # noqa: E402


def pred(cond, slot, game, team, row, cls, **extra):
    return {"condition": cond, "slot_type": slot, "game_id": game, "team": team, "row": row,
            "pred_class": cls, "is_me": extra.pop("is_me", "0"), **extra}


class GameRuleTest(unittest.TestCase):
    def test_duplicates_are_found(self):
        preds = [pred("rendered", "champion", "g1", "1", "1", "champion:1"),
                 pred("rendered", "champion", "g1", "2", "1", "champion:1"),   # same champion twice
                 pred("rendered", "champion", "g2", "1", "1", "champion:1"),
                 pred("rendered", "spell", "g1", "1", "1", "spell:4"),
                 pred("rendered", "spell", "g1", "1", "1", "spell:14"),
                 pred("context", "augment", "g1", "1", "1", "augment:5", names_left="1", pred_member_name="A"),
                 pred("context", "augment", "g1", "1", "1", "augment:5", names_left="2", pred_member_name="A")]
        out = analysis.duplicate_checks(preds)
        self.assertEqual(out["champion_repeats"], [("g1", ["champion:1"])])
        self.assertEqual(out["spell_repeats"], [])
        self.assertEqual(out["augment_repeats"], [], "a tie with two names left doesn't count")


class ConditionThreeTest(unittest.TestCase):
    def test_expected_single_pick(self):
        self.assertAlmostEqual(analysis.expected_single_pick([1, 2, 4, 0]), (1 + 0.5 + 0.25) / 4)

    def test_tint_check_and_summary(self):
        preds = [{"condition": "context", "names_left": n, "names_left_steps": s, "is_me": me}
                 for n, s, me in ((1, "3|2|1", "1"), (2, "4|2|2", "0"), (0, "2|2|0", "0"))]
        self.assertEqual(analysis.tint_check(preds), (2, 3))
        summary = analysis.names_left_summary(preds)
        self.assertEqual((summary["one_name"], summary["no_name"], summary["after_color"]), (1, 1, 1.0))
        self.assertEqual(analysis.names_left_summary(preds, mine_only=True)["crops"], 1)


class ReportNumbersTest(unittest.TestCase):
    def test_ratio_summary(self):
        preds = [{"condition": "rendered", "slot_type": "item", "ratio": r} for r in ("0.1", "0.2", "0.6")]
        preds.append({"condition": "naive", "slot_type": "item", "ratio": "0.9"})
        self.assertEqual(analysis.ratio_summary(preds), {"item": {"crops": 3, "median": 0.2, "max": 0.6, "above_0.5": 1}})

    def test_step_predictions(self):
        rows = [{"names_left_steps": s} for s in ("4|2|1", "3|3|2", "2|1|0")]
        out = analysis.step_predictions(rows)
        self.assertAlmostEqual(out["picture only"], 1 / 4 + 1 / 3 + 1 / 2)
        self.assertAlmostEqual(out["plus Mayhem list"], 1 / 2 + 1 / 3 + 1)
        self.assertAlmostEqual(out["plus symbol color"], 1 + 1 / 2)


class UncertaintyTest(unittest.TestCase):
    def test_beta_bound_closed_form(self):
        n = 1270
        self.assertAlmostEqual(analysis.beta_lower_bound(n, n), 0.05 ** (1 / (n + 1)), places=10)
        self.assertLess(abs(analysis.beta_lower_bound(n, n) - (1 - 3 / n)), 1e-4, "rule of three")
        self.assertLess(analysis.beta_lower_bound(90, 100), 0.9, "a lower bound sits below the observed rate")


def slot_result(crop_vectors, ref_vectors, ref_class, classes, preds, refs=None, images=None):
    fit = match.Fit(renderer=None, scale=48, strength=1.0, crop_vectors=crop_vectors,
                    ref_vectors=ref_vectors, sim=crop_vectors @ ref_vectors.T)
    return match.SlotResult("augment", preds, classes, np.asarray(ref_class), refs or [], images or [], [], fit)


class SklearnTest(unittest.TestCase):
    def test_knn_with_correlation_agrees(self):
        rng = np.random.default_rng(0)
        refs = np.stack([match.standardize(rng.normal(size=50)) for _ in range(6)])
        crops = np.stack([match.standardize(refs[k] + 0.05 * rng.normal(size=50)) for k in (0, 3, 5, 5)])
        ref_class = np.array([0, 0, 1, 2, 2, 3])
        classes = [{"class_id": f"augment:{k}"} for k in range(4)]
        picks = ref_class[(crops @ refs.T).argmax(axis=1)]
        preds = [{"condition": "rendered", "pred_class": f"augment:{k}"} for k in picks]
        check = analysis.sklearn_check(slot_result(crops, refs, ref_class, classes, preds))
        self.assertEqual((check.n_crops, check.agree), (4, 4))
        self.assertEqual(picks.tolist(), [0, 2, 3, 3])


class WikiTest(unittest.TestCase):
    def test_disagreement_needs_a_different_class(self):
        refs = [{"ref_id": "1415", "name_en": "Twin Fire"}, {"ref_id": "2111", "name_en": "BONK!"}]
        classes = [{"class_id": "augment:1415", "name_en": "Twin Fire"}, {"class_id": "augment:2111", "name_en": "BONK!"}]
        pool = [{"name": "Twin Fire", "key": "twinfire", "rarity": "kSilver", "picture_ref_id": "2111", "link_corr": 1.0},
                {"name": "BONK!", "key": "bonk", "rarity": "kSilver", "picture_ref_id": "2111", "link_corr": 1.0}]
        vecs = np.eye(2)
        out = analysis.wiki_disagreements(slot_result(vecs, vecs, [0, 1], classes, [], refs), pool)
        self.assertEqual([d["augment"] for d in out], ["Twin Fire"])
        self.assertEqual(out[0]["wiki_icon_looks_like"], "BONK!")
        self.assertEqual(out[0]["tier"], "Silver")


# ---------------------------------------------------------------- the four derivations

class DistanceIdentityTest(unittest.TestCase):
    """Derivation 1. |x~ - r~|^2 = 2 - 2 rho, and one matrix product gives every rho."""

    def test_identity_on_random_vectors(self):
        rng = np.random.default_rng(1)
        refs = np.stack([match.standardize(rng.normal(size=300)) for _ in range(12)])
        crops = np.stack([match.standardize(refs[k] + 0.3 * rng.normal(size=300)) for k in range(12)])
        ref_class = np.arange(12) // 2
        classes = [{"class_id": f"augment:{k}"} for k in range(6)]
        out = analysis.distance_identity(slot_result(crops, refs, ref_class, classes, []))
        self.assertLess(out["max_abs_difference"], 1e-5)
        self.assertEqual(out["same_class"], 1.0)
        rho = np.corrcoef(crops[3].astype(np.float64), refs[7].astype(np.float64))[0, 1]
        self.assertAlmostEqual(float(crops[3] @ refs[7]), rho, places=5, msg="a standardized dot product is Pearson's r")


class GainOffsetTest(unittest.TestCase):
    """Derivation 2. Closed form least squares, its residual, and naive's three part split."""

    def setUp(self):
        rng = np.random.default_rng(2)
        self.r = rng.uniform(0, 255, size=500)
        self.x = 0.3 * self.r + 40 + rng.normal(0, 8, size=500)

    def test_closed_form_matches_lstsq(self):
        fit = analysis.gain_offset_fit(self.x, self.r)
        a, b, residual = analysis.gain_offset_lstsq(self.x, self.r)
        self.assertAlmostEqual(fit.gain, a, places=9)
        self.assertAlmostEqual(fit.offset, b, places=6)
        self.assertAlmostEqual(fit.residual / residual, 1.0, places=9)
        self.assertAlmostEqual(fit.residual, fit.total * (1 - fit.rho ** 2), places=4)

    def test_exact_copy_is_recovered(self):
        fit = analysis.gain_offset_fit(2.5 * self.r - 7, self.r)
        self.assertAlmostEqual(fit.gain, 2.5, places=9)
        self.assertAlmostEqual(fit.offset, -7, places=6)
        self.assertAlmostEqual(fit.rho, 1.0, places=12)
        self.assertLess(fit.residual, 1e-6)

    def test_split_adds_up(self):
        s = analysis.naive_split(self.x, self.r)
        self.assertAlmostEqual((s["shape"] + s["contrast"] + s["brightness"]) / s["distance_squared"], 1.0, places=10)
        self.assertTrue(min(s["shape"], s["contrast"], s["brightness"]) >= 0)

    def test_split_puts_each_change_in_its_own_part(self):
        r = self.r
        brighter = analysis.naive_split(r + 5, r)
        self.assertAlmostEqual(brighter["brightness"], 25 * r.size, places=6)
        self.assertLess(brighter["shape"] + brighter["contrast"], 1e-6)
        dimmer = analysis.naive_split(0.5 * (r - r.mean()) + r.mean(), r)
        self.assertAlmostEqual(dimmer["contrast"], 0.25 * np.sum((r - r.mean()) ** 2), places=4)
        self.assertLess(dimmer["shape"] + dimmer["brightness"], 1e-6)


def tiny_spell_result():
    """Three spell icons and two crops. Crop 0 is a dim copy of icon 0, crop 1 is icon 2 itself.

    Icon 1 is dark and flat, so naive's raw distance prefers it for the dim crop.
    """
    rng = np.random.default_rng(3)
    bright = rng.uniform(0, 255, size=(26, 26, 3))
    other = rng.uniform(0, 255, size=(26, 26, 3))
    flat = 45 + rng.normal(0, 5, size=(26, 26, 3))
    images = [np.dstack([im.clip(0, 255), np.full((26, 26), 255.0)]).astype(np.uint8) for im in (bright, flat, other)]
    crops = [(0.3 * images[0][..., :3] + 20).astype(np.float32), images[2][..., :3].astype(np.float32)]
    rend = match.Renderer("spell")
    X = np.stack([rend.crop_vector(c) for c in crops])
    R = np.stack([rend.ref_vector(im, 26) for im in images])
    fit = match.Fit(rend, 26, 1.0, X, R, X @ R.T)
    classes = [{"class_id": f"spell:{k}"} for k in range(3)]
    preds = [{"condition": "naive", "crop_file": "a.png", "pred_class": "spell:1"},
             {"condition": "naive", "crop_file": "b.png", "pred_class": "spell:2"},
             {"condition": "rendered", "crop_file": "a.png", "pred_class": "spell:0"},
             {"condition": "rendered", "crop_file": "b.png", "pred_class": "spell:2"}]
    result = match.SlotResult("spell", preds, classes, np.arange(3), [], images, crops, fit)
    return result, {"a.png": "spell:0", "b.png": "spell:2"}


class NaiveFailureTest(unittest.TestCase):
    def test_naive_fails_on_contrast_not_shape(self):
        result, truth = tiny_spell_result()
        rows = analysis.naive_failures(result, truth)
        self.assertEqual([r["crop_file"] for r in rows], ["a.png"])
        row = rows[0]
        self.assertLess(row["right_shape"], row["pick_shape"], "the right icon fits the shape better")
        self.assertGreater(row["right_contrast"], row["right_shape"], "but naive charges it for contrast")
        self.assertAlmostEqual(row["right_gain"], 0.3, places=2)

    def test_ablation_table(self):
        result, truth = tiny_spell_result()
        out = analysis.gain_offset_ablation(result, truth)
        self.assertEqual(out["crops"], 2)
        self.assertEqual((out["raw, fixed"], out["raw, best fit"]), (0.5, 1.0))
        self.assertEqual((out["drawn, fixed"], out["drawn, best fit"]), (0.5, 1.0))


class BayesTest(unittest.TestCase):
    """Derivation 3 computed the long way agrees with condition 3's narrowing."""

    def test_posterior_is_flat_over_names_left(self):
        refs = [{"ref_id": "1001", "name_en": "Alpha"}, {"ref_id": "1002", "name_en": "Beta"},
                {"ref_id": "1003", "name_en": "Gamma"}]
        classes = [{"class_id": "augment:1001"}, {"class_id": "augment:1003"}]
        pool = [{"name": n, "key": n.lower(), "rarity": r, "picture_ref_id": "", "link_corr": 0.0}
                for n, r in (("Alpha", "kGold"), ("Beta", "kGold"), ("Gamma", "kSilver"), ("Delta", "kGold"))]
        preds = [{"condition": "context", "crop_file": f, "pred_class": c, "glyph_tint": t,
                  "names_left": k, "names_left_list": names}
                 for f, c, t, k, names in (("a", "augment:1001", "beige", 2, "Alpha | Beta"),
                                           ("b", "augment:1003", "blue", 1, "Gamma"),
                                           ("c", "augment:1003", "beige", 0, ""))]
        vecs = np.eye(3)
        result = slot_result(vecs, vecs, [0, 0, 1], classes, preds, refs)
        a, b, c = analysis.bayes_posterior(result, pool)
        self.assertEqual((a["evidence"], a["support"], a["max_posterior"], a["same_names"]), (0.5, 2, 0.5, True))
        self.assertEqual((b["evidence"], b["support"], b["max_posterior"], b["same_names"]), (0.25, 1, 1.0, True))
        self.assertEqual((c["evidence"], c["support"]), (0.0, 0), "silver picture in a gold color fits nothing")


class HitsTest(unittest.TestCase):
    """Derivation 3. A Poisson binomial count of right single picks."""

    def test_matches_brute_force(self):
        names_left = [1, 2, 4, 0, 3]
        dist = analysis.hits_distribution(names_left)
        ps = [1 / k if k else 0 for k in names_left]
        brute = np.zeros(len(ps) + 1)
        for outcome in itertools.product([0, 1], repeat=len(ps)):
            brute[sum(outcome)] += np.prod([p if o else 1 - p for p, o in zip(ps, outcome)])
        np.testing.assert_allclose(dist["pmf"], brute, atol=1e-12)
        k = np.arange(len(dist["pmf"]))
        self.assertAlmostEqual(dist["mean"], float(k @ dist["pmf"]), places=10)
        self.assertAlmostEqual(dist["sd"] ** 2, float((k - dist["mean"]) ** 2 @ dist["pmf"]), places=10)
        self.assertAlmostEqual(dist["mean"] / len(ps), analysis.expected_single_pick(names_left), places=12)

    def test_p_value(self):
        dist = analysis.hits_distribution([2] * 10)
        self.assertAlmostEqual(analysis.hits_p_value(dist, 10), 2 * 0.5 ** 10, places=12)
        self.assertEqual(analysis.hits_p_value(dist, 5), 1.0)


class BoundsTest(unittest.TestCase):
    """Derivation 4. Lower bounds after n right out of n."""

    def test_closed_forms(self):
        n = 1270
        b = analysis.zero_error_bounds(n)
        self.assertAlmostEqual(b["exact one sided"], 0.05 ** (1 / n), places=12)
        self.assertAlmostEqual(b["flat prior Bayes"], analysis.beta_lower_bound(n, n), places=10)
        self.assertAlmostEqual(b["Wilson two sided"], evaluate.wilson(n, n, z=1.959964)[0], places=8)
        self.assertAlmostEqual(b["exact two sided"], 0.025 ** (1 / n), places=12)

    def test_general_bounds_reduce_to_closed_forms(self):
        for n in (30, 298, 1270):
            closed, general = analysis.zero_error_bounds(n), analysis.accuracy_bounds(n, n)
            for key in closed:
                self.assertAlmostEqual(closed[key], general[key], places=9, msg=f"{key} at n = {n}")

    def test_order_and_rule_of_three(self):
        b = analysis.zero_error_bounds(1270)
        order = ["Wilson two sided", "exact two sided", "rule of three", "exact one sided",
                 "flat prior Bayes", "Wilson one sided"]
        self.assertEqual(sorted(order, key=b.get), order)
        self.assertAlmostEqual(-1270 * np.log(b["exact one sided"]), np.log(20), places=9, msg="n e is about ln 20")
        self.assertAlmostEqual(-1271 * np.log(b["flat prior Bayes"]), np.log(20), places=9, msg="n + 1 for Bayes")
        self.assertLess(abs(b["exact one sided"] - b["rule of three"]), 1e-5)

    def test_bounds_with_errors(self):
        b = analysis.accuracy_bounds(90, 100)
        self.assertTrue(np.isnan(b["rule of three"]))
        self.assertAlmostEqual(b["Wilson two sided"], evaluate.wilson(90, 100, z=1.959964)[0], places=6)
        self.assertLess(b["exact two sided"], b["exact one sided"])
        self.assertLess(b["exact one sided"], 0.9)

    def test_icon_level(self):
        records = [{"slot_type": s, "label": c, "correct": ok}
                   for s, c, ok in (("item", "item:1", True), ("item", "item:1", False), ("item", "item:2", True),
                                    ("spell", "spell:4", True), ("spell", "spell:4", True))]
        self.assertEqual(analysis.icon_level(records), {"item": (1, 2), "spell": (1, 1), "all": (2, 3)})


if __name__ == "__main__":
    unittest.main()
