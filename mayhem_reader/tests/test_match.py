"""Unit tests for match.py on small synthetic icons."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import match  # noqa: E402


def ref(kind, ref_id, name, source="ddragon"):
    return {"kind": kind, "source": source, "ref_id": str(ref_id), "name_en": name, "name_ko": "",
            "file": f"{kind}/{ref_id}.png", "extra": "{}"}


class ClassesTest(unittest.TestCase):
    def test_identical_pixels_and_same_names_merge(self):
        a = np.zeros((8, 8, 4), np.uint8)
        b = np.full((8, 8, 4), 255, np.uint8)
        refs = [ref("item", 3089, "Rabadon's Deathcap"),
                ref("item", 223089, "Rabadon's Deathcap", "cdragon:latest"),  # same name
                ref("item", 3340, "Stealth Ward"), ref("item", 3341, "Yellow Trinket"),   # same pixels
                ref("item", 1001, "Boots")]
        images = [b, b.copy(), a, a.copy(), np.full((8, 8, 4), 7, np.uint8)]
        classes, ref_class = match.build_classes("item", refs, images)
        self.assertEqual(len(classes), 3)
        self.assertEqual(ref_class[0], ref_class[1])
        self.assertEqual(ref_class[2], ref_class[3])
        ids = {c["class_id"] for c in classes}
        self.assertIn("item:3089", ids, "class ids prefer the Data Dragon id")
        merged = classes[ref_class[2]]
        self.assertEqual(merged["name_en"], "Stealth Ward / Yellow Trinket")


class AugmentContextTest(unittest.TestCase):
    def test_lookalike_pairs_finds_identical_views(self):
        v = np.eye(3, dtype=np.float32)
        v = np.vstack([v, v[0]])  # row 3 repeats row 0
        self.assertEqual(match.lookalike_pairs(v, 0.995), [(0, 3)])

    def test_context_prefers_mayhem_pool_then_tint_rarity(self):
        refs = [ref("augment", 50, "Scoped Weapons", "cdragon:latest"),     # Arena copy
                ref("augment", 1050, "Scoped Weapons", "cdragon:latest"),   # Mayhem, silver
                ref("augment", 1060, "Scopier Weapons", "cdragon:latest"),  # Mayhem, gold
                ref("augment", 1070, "Scopiest Weapons", "cdragon:latest")] # Mayhem, prismatic
        extras = [{"rarity": "kGold"}, {"rarity": "kSilver"}, {"rarity": "kGold"}, {"rarity": "kPrismatic"}]
        sims = np.array([0.999, 0.998, 0.998, 0.998])
        for tint, expected in (("blue", "Scoped Weapons"), ("beige", "Scopier Weapons"), ("purple", "Scopiest Weapons")):
            _, pick, left, names = match.context_choice([0, 1, 2, 3], sims, refs, extras, tint)
            self.assertEqual(pick, expected, tint)
            self.assertEqual(left, [3, 3, 1])
            self.assertEqual(names, [expected])
        _, _, left, _ = match.context_choice([0, 1, 2, 3], sims, refs, extras, "")
        self.assertEqual(left, [3, 3, 3], "no tint means no rarity step")

    def test_pool_list_links_by_icon_and_uses_its_tiers(self):
        refs = [ref("augment", 10, "Heavy Hitter", "cdragon:latest"),
                ref("augment", 1100, "Critical Rhythm", "cdragon:latest"),
                ref("augment", 1200, "Retired Augment", "cdragon:latest"),
                ref("augment", 1300, "Siphon", "cdragon:latest")]
        ref_class = np.array([0, 0, 0, 1])
        pool = [{"name": "Heavy Hitter", "key": "heavyhitter", "rarity": "kSilver", "picture_ref_id": "", "link_corr": 0},
                {"name": "Critical Rhythm", "key": "criticalrhythm", "rarity": "kGold", "picture_ref_id": "1100", "link_corr": 0.98},
                {"name": "Chain Reaction", "key": "chainreaction", "rarity": "kGold", "picture_ref_id": "1300", "link_corr": 0.97}]
        by_class = match.pool_by_class(pool, refs, ref_class)
        self.assertEqual(sorted(by_class[0]), [("Critical Rhythm", "kGold"), ("Heavy Hitter", "kSilver")])
        self.assertEqual(by_class[1], [("Chain Reaction", "kGold")], "linked by its icon, not its name")
        extras = [{"rarity": "kSilver"}, {"rarity": "kSilver"}, {"rarity": "kGold"}, {"rarity": "kSilver"}]
        sims = np.array([0.998, 0.998, 0.998, 0.998])
        _, pick, left, _ = match.context_choice([0, 1, 2], sims, refs, extras, "beige", by_class[0])
        self.assertEqual(pick, "Critical Rhythm", "the pool says gold even though CommunityDragon says silver")
        self.assertEqual(left, [3, 2, 1], "the retired augment drops at the pool step")
        _, pick, _, _ = match.context_choice([3], sims, refs, extras, "beige", by_class[1])
        self.assertEqual(pick, "Chain Reaction")

    def test_pool_trusts_communitydragon_names_over_wiki_icons(self):
        refs = [ref("augment", 1415, "Twin Fire", "cdragon:latest"),
                ref("augment", 415, "Twin Fire", "cdragon:latest"),   # Arena copy with another picture
                ref("augment", 2111, "BONK!", "cdragon:latest"),
                ref("augment", 1500, "Old Name", "cdragon:latest")]
        ref_class = np.array([0, 1, 2, 3])
        pool = [{"name": "Twin Fire", "key": "twinfire", "rarity": "kSilver", "picture_ref_id": "2111", "link_corr": 1.0},
                {"name": "BONK!", "key": "bonk", "rarity": "kSilver", "picture_ref_id": "2111", "link_corr": 1.0},
                {"name": "New Name", "key": "newname", "rarity": "kGold", "picture_ref_id": "1500", "link_corr": 0.97},
                {"name": "Weak Link", "key": "weaklink", "rarity": "kGold", "picture_ref_id": "1500", "link_corr": 0.9}]
        by_class = match.pool_by_class(pool, refs, ref_class)
        self.assertEqual(by_class[0], [("Twin Fire", "kSilver")], "CommunityDragon's Mayhem icon, by name")
        self.assertEqual(by_class[2], [("BONK!", "kSilver")], "the wiki's icon for Twin Fire doesn't count")
        self.assertNotIn(1, by_class, "a Mayhem icon with the same name beats the Arena icon")
        self.assertEqual(by_class[3], [("New Name", "kGold")], "no icon under the name: the wiki's icon links it")

    def test_shape_pairs_ignore_tint(self):
        def icon(rgb, shape):
            img = np.zeros((32, 32, 4), np.uint8)
            img[..., :3] = rgb
            img[..., 3] = shape
            return img
        flame = np.zeros((32, 32), np.uint8)
        flame[8:24, 10:20] = 255
        flame[4:10, 14:18] = 255
        other = np.zeros((32, 32), np.uint8)
        other[16:28, 4:28] = 255
        images = [icon((200, 210, 220), flame), icon((230, 190, 120), flame), icon((200, 210, 220), other),
                  icon((90, 90, 90), np.full((32, 32), 255, np.uint8)), icon((10, 10, 10), np.full((32, 32), 255, np.uint8))]
        self.assertEqual(match.shape_pairs(images, 32, 0.995), [(0, 1)],
                         "same outline in two tints pairs up, opaque squares stay out")

    def test_quest_names_find_the_mayhem_icon(self):
        refs = [ref("augment", 154, "Quest: Urf's Champion", "cdragon:latest"),   # Arena
                ref("augment", 1154, "Urf's Champion", "cdragon:latest")]         # Mayhem drops "Quest:"
        pool = [{"name": "Quest: Urf's Champion", "key": "questurfschampion", "rarity": "kPrismatic",
                 "picture_ref_id": "", "link_corr": 0.0}]
        by_class = match.pool_by_class(pool, refs, np.array([0, 1]))
        self.assertEqual(dict(by_class), {1: [("Quest: Urf's Champion", "kPrismatic")]})

    def test_no_name_when_no_candidate_has_the_shown_tier(self):
        refs = [ref("augment", 1001, "One", "cdragon:latest"), ref("augment", 1002, "Two", "cdragon:latest")]
        extras, sims = [{}, {}], np.array([0.99, 0.99])
        silver_prismatic = [("Silver One", "kSilver"), ("Prismatic One", "kPrismatic")]
        pool_pick, pick, left, names = match.context_choice([0, 1], sims, refs, extras, "beige", silver_prismatic)
        self.assertEqual((pick, names), ("", []), "gold color, no gold candidate: no name")
        self.assertEqual(left, [4, 2, 0])
        self.assertIn(pool_pick, ("Silver One", "Prismatic One"), "the pool step still has a pick")
        _, pick, _, names = match.context_choice([0, 1], sims, refs, extras, "blue", [("A", "kSilver"), ("B", "")])
        self.assertEqual(names, ["A", "B"], "a candidate with no known tier stays")
        _, pick, _, names = match.context_choice([0, 1], sims, refs, extras, "purple", [("A", ""), ("B", "")])
        self.assertEqual(names, ["A", "B"], "no tiers known at all: the step doesn't apply")

    def test_load_pool_skips_disabled_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mayhem_pool.csv"
            path.write_text("name,tier,disabled,picture_ref_id,link_corr\n"
                            "Adamant,Silver,1,1327,0.99\n"
                            "Can't Touch This,Prismatic,0,,\n", encoding="utf-8")
            pool = match.load_pool(path)
            self.assertEqual(match.load_pool(Path(d) / "missing.csv"), [])
        self.assertEqual([p["name"] for p in pool], ["Can't Touch This"])
        self.assertEqual((pool[0]["key"], pool[0]["rarity"], pool[0]["link_corr"]), ("canttouchthis", "kPrismatic", 0.0))

    def test_glyph_tint(self):
        crop = np.zeros((48, 48, 3), np.float32)
        crop[20:28, 20:28] = (150, 170, 200)
        self.assertEqual(match.glyph_tint(crop, "gray"), "blue")
        crop[20:28, 20:28] = (220, 190, 150)
        self.assertEqual(match.glyph_tint(crop, "gray"), "beige")
        self.assertEqual(match.glyph_tint(crop, "purple"), "purple")


class GeometryTest(unittest.TestCase):
    def test_center_fit_crops_and_pads(self):
        img = np.arange(72 * 72, dtype=np.float32).reshape(72, 72)
        out = match.center_fit(img, 65, 65, 0)
        self.assertEqual(out.shape, (65, 65))
        self.assertEqual(out[0, 0], img[3, 3])
        small = match.center_fit(np.ones((40, 40), np.float32), 44, 44, -1)
        self.assertEqual(small[0, 0], -1)
        self.assertEqual(small[2, 2], 1)

    def test_class_scores_takes_minimum_per_class(self):
        dist = np.array([[3.0, 1.0, 2.0], [0.5, 4.0, 0.1]], np.float32)
        out = match.class_scores(dist, np.array([1, 0, 1]), 2)
        np.testing.assert_allclose(out, [[1.0, 2.0], [4.0, 0.1]])

    def test_rendered_item_matches_itself(self):
        rng = np.random.RandomState(0)
        icon = (rng.rand(64, 64, 3) * 255).astype(np.uint8)
        rgba = np.dstack([icon, np.full((64, 64), 255, np.uint8)])
        crop = np.asarray(Image.fromarray(icon).resize((46, 46), Image.LANCZOS), np.float32)
        r = match.Renderer("item")
        corr = float(r.crop_vector(crop) @ r.ref_vector(rgba, 46))
        self.assertGreater(corr, 0.99)
        self.assertLess(float(r.crop_vector(crop) @ r.ref_vector(rgba, 50)), corr)


if __name__ == "__main__":
    unittest.main()
