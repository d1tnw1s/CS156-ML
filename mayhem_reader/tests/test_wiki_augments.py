"""Unit tests for the helpers in wiki_augments.py (the PDF reading itself needs the wiki print)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import wiki_augments  # noqa: E402


def icon(rgb):
    """A 40 px icon: black background, one colored square of line art."""
    img = np.zeros((40, 40, 4), np.uint8)
    img[..., 3] = 255
    img[10:30, 10:30, :3] = rgb
    return img


class GlyphTierTest(unittest.TestCase):
    def test_tint_gives_tier(self):
        self.assertEqual(wiki_augments.glyph_tier(icon((225, 195, 140))), "Gold")
        self.assertEqual(wiki_augments.glyph_tier(icon((150, 175, 205))), "Silver")
        self.assertEqual(wiki_augments.glyph_tier(icon((235, 235, 238))), "Prismatic")

    def test_transparent_icon_has_no_tier(self):
        self.assertEqual(wiki_augments.glyph_tier(np.zeros((40, 40, 4), np.uint8)), "")

    def test_disabled_note_wordings(self):
        import re
        for text in ("This augment is currently disabled.",
                     "This augment exists in the internal augment data\nbut appears to be disabled."):
            self.assertRegex(text, re.compile(wiki_augments.DISABLED, re.I))
        self.assertNotRegex("Disables the enemy's dash for 2 seconds.", re.compile(wiki_augments.DISABLED, re.I))


if __name__ == "__main__":
    unittest.main()
