"""Offline tests for download_refs.py. A fake HTTP session stands in for Riot's servers."""

import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import download_refs as dr  # noqa: E402

DD = "https://ddragon.leagueoflegends.com"
CD = "https://raw.communitydragon.org"
V = "16.20.1"


def png_bytes(color=(200, 50, 50), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class FakeResp:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code, self._payload, self.content = status, payload, content

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code != 200:
            raise dr.requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Routes URLs to canned JSON or PNG bytes and records every request."""

    def __init__(self):
        self.calls = []
        aug_path = "/lol-game-data/assets/ASSETS/UX/Kiwi/Augments/Icons/GrandmasChiliOil_small.png"
        self.json = {
            f"{DD}/api/versions.json": [V, "16.19.1"],
            f"{DD}/cdn/{V}/data/en_US/champion.json": {"data": {
                "Aatrox": {"key": "266", "name": "Aatrox", "image": {"full": "Aatrox.png"}, "tags": ["Fighter"]},
                "MonkeyKing": {"key": "62", "name": "Wukong", "image": {"full": "MonkeyKing.png"},
                               "tags": ["Fighter", "Tank"]}}},
            f"{DD}/cdn/{V}/data/ko_KR/champion.json": {"data": {
                "Aatrox": {"name": "아트록스"}, "MonkeyKing": {"name": "오공"}}},
            f"{DD}/cdn/{V}/data/en_US/item.json": {"data": {
                "1001": {"name": "Boots", "image": {"full": "1001.png"}, "gold": {"total": 300, "purchasable": True},
                         "maps": {"11": True, "12": True, "30": False}, "tags": ["Boots"]},
                "3089": {"name": "Rabadon's Deathcap", "image": {"full": "3089.png"},
                         "gold": {"total": 3500, "purchasable": True}, "maps": {"12": True}}}},
            f"{DD}/cdn/{V}/data/en_US/summoner.json": {"data": {
                "SummonerFlash": {"key": "4", "name": "Flash", "image": {"full": "SummonerFlash.png"},
                                  "modes": ["ARAM", "CLASSIC"]}}},
            f"{DD}/cdn/{V}/data/ko_KR/summoner.json": {"data": {"SummonerFlash": {"name": "점멸"}}},
            dr.cdragon_json_url("latest", "default", "cherry-augments.json"): [
                {"id": 1406, "augmentNameId": "GrandmasChiliOil", "nameTRA": "Grandma's Chili Oil",
                 "augmentSmallIconPath": aug_path, "rarity": "kGold"},
                {"id": 1002, "augmentNameId": "ApexInventor", "nameTRA": "Apex Inventor",
                 "augmentSmallIconPath": "/lol-game-data/assets/ASSETS/UX/Cherry/Augments/Icons/ApexInventor_small.png",
                 "rarity": "kGold"},
                {"id": 7, "nameTRA": "No icon", "augmentSmallIconPath": "", "rarity": "kSilver"}],
            dr.cdragon_json_url("latest", "ko_kr", "cherry-augments.json"): [
                {"id": 1406, "nameTRA": "할머니의 고추기름"}],
            dr.cdragon_json_url("16.11", "default", "cherry-augments.json"): [
                {"id": 1406, "nameTRA": "Grandma's Chili Oil (old)", "augmentSmallIconPath": aug_path,
                 "rarity": "kGold"},
                {"id": 999, "nameTRA": "Removed Augment",
                 "augmentSmallIconPath": "/lol-game-data/assets/ASSETS/UX/Kiwi/Augments/Icons/Removed_small.png",
                 "rarity": "kPrismatic"}],
            dr.cdragon_json_url("latest", "default", "items.json"): [
                {"id": 4403, "name": "Mayhem Only Item", "priceTotal": 3000, "inStore": True,
                 "iconPath": "/lol-game-data/assets/ASSETS/Items/Icons2D/4403_Mayhem.png"},
                {"id": 1, "name": "No icon", "iconPath": ""}],
        }
        self.missing_images = {f"{DD}/cdn/{V}/img/champion/MonkeyKing.png"}

    def get(self, url, timeout=None):
        self.calls.append(url)
        if url in self.json:
            return FakeResp(payload=self.json[url])
        if url.endswith(".png") and url not in self.missing_images:
            return FakeResp(content=png_bytes())
        return FakeResp(status=404)


class DownloadRefsTest(unittest.TestCase):
    def run_main(self, out: Path, session: FakeSession) -> int:
        with mock.patch.object(dr, "make_session", return_value=session):
            return dr.main(["--out", str(out), "--cdragon-versions", "latest", "16.11", "9.99", "--workers", "2"])

    def test_full_run_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, session = Path(tmp) / "refs", FakeSession()
            code = self.run_main(out, session)
            self.assertEqual(code, 1, "one image is missing, so the run should report a failure")

            with (out / "manifest.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            kinds = {}
            for r in rows:
                kinds[(r["kind"], r["source"].split(":")[0])] = kinds.get((r["kind"], r["source"].split(":")[0]), 0) + 1
            self.assertEqual(kinds, {("champion", "ddragon"): 2, ("item", "ddragon"): 2,
                                     ("spell", "ddragon"): 1, ("augment", "cdragon"): 3,
                                     ("item", "cdragon"): 1})

            by_id = {(r["kind"], r["ref_id"], r["source"]): r for r in rows}
            chili = by_id[("augment", "1406", "cdragon:latest")]
            self.assertEqual(chili["name_ko"], "할머니의 고추기름")
            self.assertEqual(json.loads(chili["extra"])["icon_set"], "kiwi")
            self.assertEqual(json.loads(chili["extra"])["rarity"], "kGold")
            removed = by_id[("augment", "999", "cdragon:16.11")]
            self.assertEqual(json.loads(removed["extra"])["first_seen_in"], "16.11")
            self.assertEqual(by_id[("champion", "266", "ddragon")]["name_ko"], "아트록스")
            self.assertEqual(by_id[("item", "3089", "ddragon")]["name_ko"], "", "missing Korean item file falls back to blank")
            self.assertEqual(json.loads(by_id[("item", "1001", "ddragon")]["extra"])["maps"], ["11", "12"])

            self.assertEqual(by_id[("champion", "62", "ddragon")]["ok"], "0")
            aatrox = by_id[("champion", "266", "ddragon")]
            self.assertEqual((aatrox["ok"], aatrox["width"], aatrox["height"]), ("1", "64", "64"))
            self.assertEqual(len(aatrox["sha1"]), 40)

            expected = (f"{CD}/latest/plugins/rcp-be-lol-game-data/global/default/"
                        "assets/ux/kiwi/augments/icons/grandmaschilioil_small.png")
            self.assertIn(expected, session.calls)

            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["ddragon_version"], V)
            self.assertEqual(meta["failures"], 1)

            # rerun: only the missing icon is requested again
            session2 = FakeSession()
            self.run_main(out, session2)
            image_calls = [u for u in session2.calls if "/img/" in u or "/assets/" in u]
            self.assertEqual(image_calls, [f"{DD}/cdn/{V}/img/champion/MonkeyKing.png"])

    def test_asset_url_rejects_unknown_paths(self):
        with self.assertRaises(ValueError):
            dr.cdragon_asset_url("latest", "/somewhere/else.png")


if __name__ == "__main__":
    unittest.main()
