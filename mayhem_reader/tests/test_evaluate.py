"""Unit tests for the augment name scoring in evaluate.py."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate  # noqa: E402


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def pred(cond, crop, pick, still="", pool_pick=""):
    return {"condition": cond, "crop_file": crop, "slot_type": "augment", "pred_member_name": pick,
            "pool_member_name": pool_pick, "names_left_list": still, "glyph_tint": "beige"}


class NameScoringTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write(self.dir / "manifest.csv", [
            {"kind": "augment", "ref_id": "1154", "name_en": "Urf's Champion", "name_ko": "우르프의 챔피언"},
            {"kind": "augment", "ref_id": "2118", "name_en": "Ult Bot", "name_ko": "궁극기 봇"},
            {"kind": "augment", "ref_id": "1088", "name_en": "Ultimate Revolution", "name_ko": "궁극기 대변혁"}])
        self.preds = []
        for crop, pick, still in (("a.png", "Quest: Urf's Champion", "Quest: Urf's Champion"),
                                  ("b.png", "Ult Bot", "Ult Bot | Ultimate Revolution"),
                                  ("c.png", "Ult Bot", "Ult Bot | Ultimate Revolution"),
                                  ("d.png", "Ult Bot", "Ult Bot | Ultimate Revolution")):
            self.preds += [pred("rendered", crop, pick), pred("context", crop, pick, still, pick)]

    def tearDown(self):
        self.tmp.cleanup()

    def score(self, typed: list[str]):
        names = self.dir / "names.csv"
        write(names, [{"crop_file": f"{c}.png", "true_name": t} for c, t in zip("abcd", typed)])
        return evaluate.name_level(names, self.preds, self.dir)

    def test_quest_prefix_and_korean_names_match(self):
        self.assertEqual(evaluate.norm_name("Quest: Urf's Champion"), evaluate.norm_name("Urf's Champion"))
        out = self.score(["우르프의 챔피언", "궁극기 대변혁", "Ultimate Revolution", "Ult Bot"])
        self.assertEqual(out["n"], 4)
        self.assertEqual(out["in_set"], 4, "every true name is among the names still possible")
        self.assertEqual(out["plus_rarity"], 2, "the single pick misses two of the three ties")
        self.assertEqual(out["ties"], 3)
        self.assertFalse(out["copied"])

    def test_copied_guesses_raise_a_flag(self):
        out = self.score(["Quest: Urf's Champion", "Ult Bot", "Ult Bot", "Ult Bot"])
        self.assertEqual(out["plus_rarity"], 4)
        self.assertTrue(out["copied"], "all picks right across three ties looks like copied guesses")


if __name__ == "__main__":
    unittest.main()
