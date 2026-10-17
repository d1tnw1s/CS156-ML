"""Download the reference icons that screenshot crops get matched against.

Sources
    Data Dragon       Riot's official static data CDN. Champions, items, summoner spells.
    CommunityDragon   Community mirror of the game files. Arena and Mayhem augments with
                      rarity, plus the full item list as a backup for mode items that
                      Data Dragon may not carry.

Output
    data/refs/<kind>/<ref_id>.png   one icon per champion, item, spell, augment
    data/refs/manifest.csv          what each file is: names (English, Korean), rarity, tags
    data/refs/meta.json             versions and download time, so runs can be reproduced

Run it on your own computer. It skips files already on disk, so you can rerun it after
a dropped connection. Add an older CommunityDragon patch (for example 16.11) if your
older games contain augments that today's list no longer has.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO_DIR = Path(__file__).resolve().parent.parent
DDRAGON = "https://ddragon.leagueoflegends.com"
CDRAGON = "https://raw.communitydragon.org"
CD_GAME_DATA = "plugins/rcp-be-lol-game-data/global"
ASSET_PREFIX = "/lol-game-data/assets/"
PNG_MAGIC = b"\x89PNG"
MANIFEST_FIELDS = ["kind", "source", "ref_id", "slug", "name_en", "name_ko", "file",
                   "ok", "width", "height", "sha1", "extra"]


# ---------------------------------------------------------------- URLs

def cdragon_json_url(version: str, locale: str, name: str) -> str:
    """URL of a CommunityDragon game data JSON file."""
    return f"{CDRAGON}/{version}/{CD_GAME_DATA}/{locale}/v1/{name}"


def cdragon_asset_url(version: str, game_path: str) -> str:
    """CommunityDragon's rule: drop the /lol-game-data/assets/ prefix and lowercase the rest."""
    if not game_path.startswith(ASSET_PREFIX):
        raise ValueError(f"unexpected asset path: {game_path}")
    return f"{CDRAGON}/{version}/{CD_GAME_DATA}/default/{game_path[len(ASSET_PREFIX):].lower()}"


# ---------------------------------------------------------------- HTTP

def make_session() -> requests.Session:
    """HTTP session that retries rate limits and server errors with backoff."""
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",))
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
    session.headers["User-Agent"] = "cs156-mayhem-reader (student project, one time download)"
    return session


def get_json(session: requests.Session, url: str):
    """GET a URL and parse JSON. Raises on HTTP errors."""
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def try_json(session: requests.Session, url: str, default):
    """Optional files (Korean names, older patches): warn and move on if missing."""
    try:
        return get_json(session, url)
    except Exception as exc:  # noqa: BLE001  any failure here is non fatal
        print(f"  skipped {url} ({exc.__class__.__name__})")
        return default


def download(session: requests.Session, url: str, dest: Path) -> str | None:
    """Save one icon. Returns an error message, or None on success or if already on disk."""
    if dest.exists() and dest.stat().st_size > 0:
        return None
    try:
        resp = session.get(url, timeout=30)
        if resp.status_code != 200:
            return f"HTTP {resp.status_code}"
        if not resp.content.startswith(PNG_MAGIC):
            return "not a PNG"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return None
    except Exception as exc:  # noqa: BLE001
        return exc.__class__.__name__


# ---------------------------------------------------------------- catalogs

def row(kind, source, ref_id, slug, name_en, name_ko, file, extra) -> dict:
    """One manifest.csv row (size, hash and ok get filled in after the download)."""
    return {"kind": kind, "source": source, "ref_id": str(ref_id), "slug": slug,
            "name_en": name_en, "name_ko": name_ko, "file": file,
            "extra": json.dumps(extra, ensure_ascii=False)}


def ddragon_catalog(session, version: str) -> list[tuple[dict, str]]:
    """Champions, items and summoner spells from Data Dragon. Returns (manifest row, url) pairs."""
    out = []

    def data(name, locale):
        return get_json(session, f"{DDRAGON}/cdn/{version}/data/{locale}/{name}.json")["data"]

    def data_ko(name):
        return try_json(session, f"{DDRAGON}/cdn/{version}/data/ko_KR/{name}.json", {"data": {}})["data"]

    champs, champs_ko = data("champion", "en_US"), data_ko("champion")
    for slug, c in champs.items():
        out.append((row("champion", "ddragon", c["key"], slug, c["name"],
                        champs_ko.get(slug, {}).get("name", ""), f"champions/{c['key']}.png",
                        {"tags": c.get("tags", [])}),
                    f"{DDRAGON}/cdn/{version}/img/champion/{c['image']['full']}"))

    items, items_ko = data("item", "en_US"), data_ko("item")
    for item_id, it in items.items():
        gold = it.get("gold", {})
        out.append((row("item", "ddragon", item_id, "", it.get("name", ""),
                        items_ko.get(item_id, {}).get("name", ""), f"items/{item_id}.png",
                        {"gold_total": gold.get("total"), "purchasable": gold.get("purchasable"),
                         "maps": sorted(m for m, ok in it.get("maps", {}).items() if ok),
                         "tags": it.get("tags", []), "in_store": it.get("inStore", True)}),
                    f"{DDRAGON}/cdn/{version}/img/item/{it['image']['full']}"))

    spells, spells_ko = data("summoner", "en_US"), data_ko("summoner")
    for slug, sp in spells.items():
        out.append((row("spell", "ddragon", sp["key"], slug, sp["name"],
                        spells_ko.get(slug, {}).get("name", ""), f"spells/{sp['key']}.png",
                        {"modes": sp.get("modes", [])}),
                    f"{DDRAGON}/cdn/{version}/img/spell/{sp['image']['full']}"))
    return out


def augment_catalog(session, versions: list[str]) -> list[tuple[dict, str]]:
    """Arena and Mayhem augments. Mayhem icons live in a folder Riot calls Kiwi.

    The whole list is kept on purpose: some Mayhem augments reuse Arena icons.
    With several versions, the first version listed wins when an augment appears twice.
    """
    out, seen = [], set()
    for ver in versions:
        aug = try_json(session, cdragon_json_url(ver, "default", "cherry-augments.json"), None)
        if aug is None:
            continue
        ko = {a["id"]: a for a in try_json(session, cdragon_json_url(ver, "ko_kr", "cherry-augments.json"), [])}
        for a in aug:
            path = a.get("augmentSmallIconPath") or ""
            if a["id"] in seen or not path.startswith(ASSET_PREFIX):
                continue
            seen.add(a["id"])
            low = path.lower()
            icon_set = "kiwi" if "/kiwi/" in low else "cherry" if "/cherry/" in low else "other"
            out.append((row("augment", f"cdragon:{ver}", a["id"], a.get("augmentNameId", ""),
                            a.get("nameTRA", ""), ko.get(a["id"], {}).get("nameTRA", ""),
                            f"augments/{a['id']}.png",
                            {"rarity": a.get("rarity", ""), "icon_set": icon_set, "first_seen_in": ver}),
                        cdragon_asset_url(ver, path)))
    return out


def cdragon_item_catalog(session) -> list[tuple[dict, str]]:
    """Every item in the game files, including mode items. Backup for Data Dragon gaps."""
    items = try_json(session, cdragon_json_url("latest", "default", "items.json"), [])
    ko = {it["id"]: it for it in try_json(session, cdragon_json_url("latest", "ko_kr", "items.json"), [])}
    out = []
    for it in items:
        path = it.get("iconPath") or ""
        if not path.startswith(ASSET_PREFIX):
            continue
        out.append((row("item", "cdragon:latest", it["id"], "", it.get("name", ""),
                        ko.get(it["id"], {}).get("name", ""), f"items_cdragon/{it['id']}.png",
                        {"price_total": it.get("priceTotal"), "in_store": it.get("inStore"),
                         "categories": it.get("categories", [])}),
                    cdragon_asset_url("latest", path)))
    return out


# ---------------------------------------------------------------- main

def describe(refs_dir: Path, rec: dict) -> dict:
    """Add size and a content hash. Identical hashes mark icons Riot reuses for several IDs."""
    path = refs_dir / rec["file"]
    rec.update(ok=0, width="", height="", sha1="")
    if path.exists() and path.stat().st_size > 0:
        with Image.open(path) as im:
            rec["width"], rec["height"] = im.size
        rec["sha1"] = hashlib.sha1(path.read_bytes()).hexdigest()
        rec["ok"] = 1
    return rec


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns 1 when any download failed."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO_DIR / "data" / "refs")
    ap.add_argument("--ddragon-version", default=None, help="default: newest")
    ap.add_argument("--cdragon-versions", nargs="+", default=["latest"],
                    help="for example: latest 16.11  (newest first)")
    ap.add_argument("--skip-cdragon-items", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    session = make_session()
    version = args.ddragon_version or get_json(session, f"{DDRAGON}/api/versions.json")[0]
    print(f"Data Dragon {version}, CommunityDragon {' '.join(args.cdragon_versions)}")

    catalog = ddragon_catalog(session, version) + augment_catalog(session, args.cdragon_versions)
    if not args.skip_cdragon_items:
        catalog += cdragon_item_catalog(session)
    print(f"{len(catalog)} icons listed, downloading (files already on disk are skipped)")

    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        errors = list(pool.map(lambda pair: download(session, pair[1], args.out / pair[0]["file"]),
                               catalog))

    records = [describe(args.out, rec) for rec, _ in catalog]
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    counts: dict[str, int] = {}
    for rec in records:
        key = f"{rec['kind']} ({rec['source'].split(':')[0]})"
        counts[key] = counts.get(key, 0) + int(rec["ok"])
    failures = [(rec["file"], err) for (rec, _), err in zip(catalog, errors) if err]
    meta = {"ddragon_version": version, "cdragon_versions": args.cdragon_versions,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "icons_ok": counts, "failures": len(failures)}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    for key, n in sorted(counts.items()):
        print(f"  {key:<22} {n}")
    if failures:
        print(f"{len(failures)} downloads failed, first few:")
        for file, err in failures[:10]:
            print(f"  {file}: {err}")
        print("Rerun the script to retry them.")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
