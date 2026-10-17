"""Checks the cropper against the calibration game. Image tests skip if that screenshot isn't on disk."""

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import crop_scoreboard as cs  # noqa: E402

SHOTS = ROOT / "data" / "screenshots"
SCORE = SHOTS / "20261007a_score.png"
STATS = SHOTS / "20261007a_stats_top.png"


class GameIdTest(unittest.TestCase):
    def test_names(self):
        cases = {"game 1-1": "game_1", "game 10-3": "game_10", "Game 2_1": "game_2",
                 "20261007a_score": "20261007a", "20261007a_stats_top": "20261007a",
                 "game12": "game12", "1-1": "1"}
        for stem, expected in cases.items():
            self.assertEqual(cs.game_id_from(stem), expected, stem)

    def test_natural_sort(self):
        names = [Path(n) for n in ["game 10-1.png", "game 2-1.png", "game 1-2.png", "game 1-1.png"]]
        self.assertEqual([p.name for p in sorted(names, key=cs.natural_key)],
                         ["game 1-1.png", "game 1-2.png", "game 2-1.png", "game 10-1.png"])


@unittest.skipUnless(SCORE.exists(), "calibration screenshot not present")
class CropScoreboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout, cls.template = cs.load_layout()

    def run_on(self, path: Path):
        shot = cs.inspect(path, self.template, self.layout)
        self.assertEqual(shot.tab, "scoreboard")
        tmp = Path(tempfile.mkdtemp())
        return cs.process(shot, "test", self.layout, tmp / "crops", tmp / "debug", None)

    def check_game(self, game, rows):
        icons = [r for r in rows if r["slot_type"] in cs.ICON_TYPES]
        self.assertEqual(len(icons), 140)
        self.assertEqual(game["n_empty"], 13)          # 10 fifth augment slots + 3 missing items
        self.assertEqual(game["n_purple_frames"], 11)  # everyone's 4th augment + one upgraded 3rd
        self.assertEqual(game["me"], "t1_r1")
        self.assertLess(game["border_err"], 20)

    def test_calibration_game(self):
        self.check_game(*self.run_on(SCORE))

    def test_shifted_and_rescaled_capture(self):
        src = Image.open(SCORE).convert("RGB")
        small = src.resize((int(src.width * 0.8), int(src.height * 0.8)), Image.LANCZOS)
        canvas = Image.new("RGB", (small.width + 60, small.height + 40), (12, 16, 26))
        canvas.paste(small, (60, 40))
        path = Path(tempfile.mkdtemp()) / "moved.png"
        canvas.save(path)
        game, rows = self.run_on(path)
        self.assertAlmostEqual(game["scale"], 0.8, places=2)
        self.check_game(game, rows)

    @unittest.skipUnless(STATS.exists(), "stats screenshot not present")
    def test_stats_tab_is_recognized(self):
        self.assertEqual(cs.inspect(STATS, self.template, self.layout).tab, "stats")


if __name__ == "__main__":
    unittest.main()
