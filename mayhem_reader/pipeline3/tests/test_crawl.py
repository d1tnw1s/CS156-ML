"""Offline tests: a fake Riot API in place of the network."""

import gzip
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import aram_extract  # noqa: E402
import riot_crawl  # noqa: E402

CHAMPS = ["Ahri", "Garen", "Lux", "Jinx", "Braum", "Zed", "Sona", "Darius", "Ezreal", "Leona"]


def fake_game(match_id, puuids, blue_wins=True, minutes=12, queue=450):
    parts = []
    for i, pu in enumerate(puuids):
        pid, team = i + 1, 100 if i < 5 else 200
        parts.append({"participantId": pid, "puuid": pu, "riotIdGameName": f"name{i}", "riotIdTagline": "KR1",
                      "teamId": team, "win": (team == 100) == blue_wins, "championName": CHAMPS[i], "championId": i + 1,
                      "champLevel": 18, "kills": i, "deaths": 2, "assists": 10, "totalDamageDealtToChampions": 20000 + i,
                      "totalDamageTaken": 15000, "totalHeal": 3000, "totalDamageShieldedOnTeammates": 500,
                      "timeCCingOthers": 12, "goldEarned": 11000, "gameEndedInEarlySurrender": False})
    frames = []
    for m in range(minutes + 1):
        pf = {str(i + 1): {"totalGold": 500 + m * (400 if i < 5 else 380), "position": {"x": 1, "y": 1}} for i in range(10)}
        ev = [{"type": "CHAMPION_KILL", "timestamp": m * 60000 + 5000, "killerId": 1, "victimId": 6,
               "assistingParticipantIds": [2, 3], "position": {"x": 5000 + m, "y": 6000}}] if m % 3 == 1 else []
        ev.append({"type": "ITEM_PURCHASED", "timestamp": m * 60000, "participantId": 1})
        frames.append({"timestamp": m * 60000, "participantFrames": pf, "events": ev})
    return {"metadata": {"matchId": match_id, "participants": puuids},
            "info": {"queueId": queue, "gameDuration": minutes * 60, "gameVersion": "16.24.712.3456", "mapId": 12,
                     "participants": parts}}, {"info": {"frames": frames}}


class FakeAPI:
    """Serves account, id list, match and timeline routes; can 429 once."""

    def __init__(self, n_players=40, games_per=5, throttle_first=False, seed_aram=True):
        self.seed_aram = seed_aram
        self.games = {}
        self.ids = {}
        players = [f"P{i}" for i in range(n_players)]
        k = 0
        for g in range(n_players * games_per // 10):
            ten = [players[(g * 3 + j) % n_players] for j in range(10)]
            mid = f"KR_{1000 + g}"
            self.games[mid] = fake_game(mid, ten, blue_wins=g % 2 == 0, queue=450 if g % 7 else 2400)
            for p in ten:
                self.ids.setdefault(p, []).append(mid)
            k += 1
        self.throttle = throttle_first
        self.urls = []

    def __call__(self, req, timeout=30):
        url = req.full_url
        self.urls.append(url)
        assert req.headers["X-riot-token"] == "RGAPI-test"
        if self.throttle:
            self.throttle = False
            raise urllib.error.HTTPError(url, 429, "slow", {"Retry-After": "0"}, io.BytesIO())
        path = url.split(".com", 1)[1].split("?")[0]
        if path.startswith("/riot/account"):
            body = {"puuid": "P0", "gameName": "SUJIN", "tagLine": "KR1"}
        elif path.endswith("/ids"):
            pu = path.split("/")[-2]
            if pu == "P0" and "queue=" in url and not self.seed_aram:
                body = []
            else:
                body = None
            if body is None:
                body = [m for m in self.ids.get(pu, []) if self.games[m][0]["info"]["queueId"] == 450 or "queue" not in url]
        elif path.endswith("/timeline"):
            body = self.games[path.split("/")[-2]][1]
        else:
            body = self.games[path.split("/")[-1]][0]
        resp = io.BytesIO(json.dumps(body).encode())
        resp.__enter__ = lambda s=resp: s
        resp.__exit__ = lambda *a: None
        return resp


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener_for(api):
    def op(req, timeout=30):
        r = api(req, timeout)
        return Response(r.getvalue())
    return op


class TestRateLimiter(unittest.TestCase):
    def test_never_exceeds_either_window(self):
        t = [0.0]
        lim = riot_crawl.RateLimiter(limits=((1.0, 18), (120.0, 95)), clock=lambda: t[0],
                                     sleep=lambda s: t.__setitem__(0, t[0] + s))
        stamps = []
        for _ in range(300):
            lim.wait()
            stamps.append(t[0])
        for i in range(len(stamps)):
            self.assertLessEqual(sum(1 for s in stamps[i:] if s - stamps[i] < 1.0), 18)
            self.assertLessEqual(sum(1 for s in stamps[i:] if s - stamps[i] < 120.0), 95)
        # 300 calls at 95 per 2 minutes need a bit over 6 minutes
        self.assertGreater(stamps[-1], 360)


class TestCrawl(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        riot_crawl.RAW = Path(self.tmp.name) / "aram_raw"
        riot_crawl.STATE = riot_crawl.RAW / "_state.json"

    def tearDown(self):
        self.tmp.cleanup()

    def client(self, api):
        nolimit = riot_crawl.RateLimiter(limits=((1.0, 10 ** 6),))
        return riot_crawl.RiotClient("RGAPI-test", limiter=nolimit, opener=opener_for(api), sleep=lambda s: None)

    def test_crawl_reaches_target_and_skips_other_queues(self):
        api = FakeAPI(throttle_first=True)
        n = riot_crawl.crawl(self.client(api), "SUJIN#KR1", 8, 20, None)
        self.assertEqual(n, 8)
        files = list(riot_crawl.RAW.glob("*.json.gz"))
        self.assertEqual(len(files), 8)
        for f in files:
            with gzip.open(f, "rt") as fh:
                self.assertEqual(json.load(fh)["match"]["info"]["queueId"], 450)
        self.assertTrue(any("queue=450" in u for u in api.urls))
        self.assertTrue(api.urls[0].startswith("https://asia.api.riotgames.com/riot/account/v1/accounts/by-riot-id/SUJIN/KR1"))

    def test_resume_does_not_refetch(self):
        api = FakeAPI()
        riot_crawl.crawl(self.client(api), "SUJIN#KR1", 5, 20, None)
        api2 = FakeAPI()
        riot_crawl.crawl(self.client(api2), "SUJIN#KR1", 9, 20, None)
        self.assertEqual(len(list(riot_crawl.RAW.glob("*.json.gz"))), 9)
        self.assertFalse(any("/accounts/" in u for u in api2.urls))
        fetched = [u for u in api2.urls if u.endswith("/timeline")]
        self.assertEqual(len(fetched), 4)


    def test_seed_without_aram_games_bridges_through_other_modes(self):
        # first run: Sujin has no ARAM games, as on her Mac with the old code
        riot_crawl.RAW.mkdir(parents=True)
        riot_crawl.save_state([], {"P0"})
        api = FakeAPI(seed_aram=False)
        n = riot_crawl.crawl(self.client(api), "SUJIN#KR1", 6, 20, None)
        self.assertEqual(n, 6)
        self.assertTrue(any("/ids?start=0&count=20" in u for u in api.urls))
        self.assertTrue(json.loads(riot_crawl.STATE.read_text())["bridged"])


class TestExtract(unittest.TestCase):
    def test_tables_and_no_ids(self):
        with tempfile.TemporaryDirectory() as d:
            raw, out = Path(d) / "raw", Path(d) / "out"
            raw.mkdir()
            puuids = [f"secret-puuid-{i}" for i in range(10)]
            m, t = fake_game("KR_42", puuids, blue_wins=False, minutes=12)
            with gzip.open(raw / "KR_42.json.gz", "wt") as f:
                json.dump({"match": m, "timeline": t}, f)
            counts = aram_extract.main(raw, out)
            self.assertEqual(counts, {"games": 1, "players": 10, "gold": 13, "kills": 4})
            text = "".join(p.read_text() for p in out.glob("*.csv"))
            self.assertNotIn("secret-puuid", text)
            self.assertNotIn("name0", text)
            self.assertNotIn("KR_42", text)
            gold = (out / "gold.csv").read_text().splitlines()
            self.assertEqual(gold[-1].split(",")[-1], str(12 * (400 - 380) * 5))
            games = (out / "games.csv").read_text().splitlines()[1].split(",")
            self.assertEqual(games[1:], ["16.24", "720", "200", "12"])


if __name__ == "__main__":
    unittest.main()
