"""Crawl regular ARAM games (queue 450) from the Riot API.

Starts from one Riot ID, pulls that player's ARAM games, then spreads to
the other nine players in each game. Every game is saved with its timeline
as one gzipped JSON file in data/aram_raw/. Those files hold other players'
IDs, so they stay on this computer and out of git. aram_extract.py turns
them into anonymized tables.

The crawl can stop and restart at any time. Games already on disk are
skipped, and the player queue is saved in data/aram_raw/_state.json.

Usage, from mayhem_reader/pipeline3:
    python src/riot_crawl.py --riot-id "SUJIN#KR1" --target 20
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "aram_raw"
STATE = RAW / "_state.json"
ARAM_QUEUE = 450

# Development key limits, kept a little under Riot's 20 per second and 100
# per 2 minutes so clock jitter never trips a 429.
LIMITS = ((1.0, 18), (120.0, 95))


def load_key() -> str:
    """Read RIOT_API_KEY from pipeline3/.env, else from the environment."""
    key, source = "", ""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "RIOT_API_KEY":
                key, source = value.strip().strip('"').strip("'"), ".env"
    if not key:
        key, source = os.environ.get("RIOT_API_KEY", "").strip(), "the RIOT_API_KEY environment variable"
    if not key.startswith("RGAPI-"):
        sys.exit("No Riot key found. Put RIOT_API_KEY=RGAPI-... in pipeline3/.env")
    print(f"Using the key ending in ...{key[-4:]} from {source}")
    return key


class RateLimiter:
    """Sliding windows over the times of recent requests."""

    def __init__(self, limits=LIMITS, clock=time.monotonic, sleep=time.sleep):
        self.limits = limits
        self.clock = clock
        self.sleep = sleep
        self.sent = collections.deque()

    def wait(self) -> None:
        while True:
            now = self.clock()
            longest = max(w for w, _ in self.limits)
            while self.sent and now - self.sent[0] >= longest:
                self.sent.popleft()
            pause = 0.0
            for window, cap in self.limits:
                inside = [t for t in self.sent if now - t < window]
                if len(inside) >= cap:
                    pause = max(pause, window - (now - inside[-cap]) + 0.05)
            if pause <= 0:
                self.sent.append(now)
                return
            self.sleep(pause)


class RiotClient:
    def __init__(self, key: str, region: str = "asia", limiter=None, opener=None, sleep=time.sleep):
        self.key = key
        self.base = f"https://{region}.api.riotgames.com"
        self.limiter = limiter or RateLimiter()
        self.open = opener or urllib.request.urlopen
        self.sleep = sleep
        self.calls = 0

    def get(self, path: str, params: dict | None = None):
        url = self.base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        for attempt in range(6):
            self.limiter.wait()
            req = urllib.request.Request(url, headers={"X-Riot-Token": self.key, "User-Agent": "cs156-aram-crawl"})
            try:
                with self.open(req, timeout=30) as resp:
                    self.calls += 1
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                self.calls += 1
                if err.code == 429:
                    wait = float(err.headers.get("Retry-After", 10))
                    print(f"  rate limited, waiting {wait:.0f} s")
                    self.sleep(wait + 1)
                    continue
                if err.code in (500, 502, 503, 504):
                    self.sleep(2 ** attempt)
                    continue
                if err.code == 404:
                    return None
                if err.code in (401, 403):
                    try:
                        detail = json.loads(err.read().decode("utf-8"))["status"]["message"]
                    except Exception:
                        detail = "no message"
                    sys.exit(f"Riot refused the key ({err.code}: {detail}) on {path}.\n"
                             "Check that the last 4 characters above match the key on developer.riotgames.com. "
                             "Dev keys expire every 24 hours.")
                raise
            except urllib.error.URLError:
                self.sleep(2 ** attempt)
        raise RuntimeError(f"gave up on {path}")

    def puuid(self, riot_id: str) -> str:
        name, _, tag = riot_id.partition("#")
        if not tag:
            sys.exit('Riot ID needs a tag, like "SUJIN#KR1"')
        path = "/riot/account/v1/accounts/by-riot-id/{}/{}".format(
            urllib.parse.quote(name), urllib.parse.quote(tag))
        data = self.get(path)
        if not data:
            sys.exit(f"No account found for {riot_id}")
        return data["puuid"]

    def aram_ids(self, puuid: str, count: int, since: int | None):
        params = {"queue": ARAM_QUEUE, "start": 0, "count": count}
        if since:
            params["startTime"] = since
        return self.get(f"/lol/match/v5/matches/by-puuid/{puuid}/ids", params) or []

    def recent_players(self, puuid: str, want: int = 40, look_at: int = 20):
        """Other players from this player's recent games in any queue."""
        found = []
        for match_id in self.get(f"/lol/match/v5/matches/by-puuid/{puuid}/ids", {"start": 0, "count": look_at}) or []:
            match = self.get(f"/lol/match/v5/matches/{match_id}")
            if not match:
                continue
            found += [p for p in match["metadata"]["participants"] if p != puuid and p not in found]
            if len(found) >= want:
                break
        return found

    def game(self, match_id: str):
        match = self.get(f"/lol/match/v5/matches/{match_id}")
        if not match:
            return None
        timeline = self.get(f"/lol/match/v5/matches/{match_id}/timeline")
        return {"match": match, "timeline": timeline}


def load_state():
    s = json.loads(STATE.read_text())
    return collections.deque(s["queue"]), set(s["done_players"]), s.get("bridged", False)


def save_state(queue, done_players, bridged=False) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"queue": list(queue), "done_players": sorted(done_players), "bridged": bridged}))
    tmp.replace(STATE)


def saved_games() -> set[str]:
    return {p.name[: -len(".json.gz")] for p in RAW.glob("*.json.gz")}


def keep(game: dict) -> bool:
    info = game["match"]["info"]
    return (info.get("queueId") == ARAM_QUEUE
            and info.get("gameDuration", 0) >= 300
            and not any(p.get("gameEndedInEarlySurrender") for p in info["participants"])
            and game.get("timeline") is not None)


def crawl(client: RiotClient, riot_id: str, target: int, per_player: int, since: int | None, seed_rng: int = 156):
    RAW.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed_rng)
    have = saved_games()
    skipped = set()
    if STATE.exists():
        queue, done_players, bridged = load_state()
    else:
        queue, done_players, bridged = collections.deque([client.puuid(riot_id)]), set(), False
    print(f"{len(have)} games on disk, {len(queue)} players queued, target {target}")
    started = time.time()
    while len(have) < target:
        if not queue:
            if bridged:
                print("Ran out of players to visit.")
                break
            print(f"No ARAM games left to follow, so starting from the players in {riot_id}'s recent games of any mode.")
            seed = client.puuid(riot_id)
            queue.extend(p for p in client.recent_players(seed) if p not in done_players)
            bridged = True
            save_state(queue, done_players, bridged)
            if not queue:
                print("Found no other players in those games either.")
                break
            continue
        puuid = queue.popleft()
        if puuid in done_players:
            continue
        done_players.add(puuid)
        for match_id in client.aram_ids(puuid, per_player, since):
            if len(have) >= target:
                break
            if match_id in have or match_id in skipped:
                continue
            game = client.game(match_id)
            if not game or not keep(game):
                skipped.add(match_id)
                continue
            with gzip.open(RAW / f"{match_id}.json.gz", "wt", encoding="utf-8") as f:
                json.dump(game, f)
            have.add(match_id)
            others = [p for p in game["match"]["metadata"]["participants"] if p not in done_players]
            rng.shuffle(others)
            queue.extend(others)
            rate = len(have) / max(time.time() - started, 1) * 3600
            print(f"  {len(have)}/{target}  {match_id}  ~{rate:.0f} games/hour  {client.calls} calls")
        save_state(queue, done_players, bridged)
    save_state(queue, done_players, bridged)
    print(f"Done. {len(have)} games in {RAW}")
    return len(have)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--riot-id", default="SUJIN#KR1")
    ap.add_argument("--target", type=int, default=20, help="stop once this many games are saved")
    ap.add_argument("--per-player", type=int, default=20, help="ARAM games to ask for per player (max 100)")
    ap.add_argument("--since", default="2026-10-01", help="only games after this date, YYYY-MM-DD, or 'any'")
    ap.add_argument("--region", default="asia", help="regional routing for KR is asia")
    args = ap.parse_args(argv)
    since = None
    if args.since != "any":
        since = int(datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    client = RiotClient(load_key(), region=args.region)
    crawl(client, args.riot_id, args.target, min(args.per_player, 100), since)


if __name__ == "__main__":
    main()
