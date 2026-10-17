"""Unit tests for analysis.py on small synthetic inputs."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import analysis  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
