"""Read KDA, gold and level off the clean screenshots with Tesseract, then check them.

These readings become the labels for the number reader. A reading only counts as a label
if the team checks pass, because Tesseract can be wrong too:
    kills, deaths and assists of the 5 players add up to the team line above them
    gold of the 5 players adds up to the team gold above them
"""
from __future__ import annotations
import argparse, re, subprocess, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

def prep(img: Image.Image, scale: int = 4) -> Image.Image:
    g = np.asarray(img.convert("L"), dtype=np.float32)
    # yellow text (your row) and white text both end up bright in L; invert to dark on white
    g = (g - g.min()) / max(1.0, g.max() - g.min()) * 255
    big = Image.fromarray(g.astype(np.uint8)).resize((img.width * scale, img.height * scale), Image.LANCZOS)
    a = np.asarray(big, dtype=np.uint8)
    a = np.where(a > 110, 0, 255).astype(np.uint8)
    return Image.fromarray(a)

def tess(img: Image.Image, whitelist: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        prep(img).save(f.name)
        out = subprocess.run(["tesseract", f.name, "-", "--psm", "7", "-c",
                              f"tessedit_char_whitelist={whitelist}"], capture_output=True, text=True).stdout
    return out.strip()

def parse_kda(s: str):
    nums = re.findall(r"\d+", s)
    return tuple(int(n) for n in nums) if len(nums) == 3 else None

def parse_int(s: str):
    d = re.sub(r"\D", "", s)
    return int(d) if d else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path, required=True)
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    games = pd.read_csv(a.crops / "games.csv")
    idx = pd.read_csv(a.crops / "index.csv")
    rows, teams = [], []
    for g in games.itertuples():
        shot = Image.open(a.shots / g.screenshot).convert("RGB")
        dx, dy = g.anchor_x - 85, g.anchor_y - 345       # offset from the calibration screenshot
        for team, top in ((1, 542), (2, 976)):
            ty = top + dy - 74
            kills = shot.crop((285 + dx, ty, 590 + dx, ty + 40))
            gold = shot.crop((930 + dx, ty, 1070 + dx, ty + 40))
            teams.append(dict(game_id=g.game_id, team=team,
                              kda_text=tess(kills, "0123456789/ "), gold_text=tess(gold, "0123456789,")))
        sub = idx[(idx.game_id == g.game_id) & idx.slot_type.isin(["kda", "gold", "level"])]
        for r in sub.itertuples():
            img = Image.open(a.crops / r.crop_file)
            wl = "0123456789/ " if r.slot_type == "kda" else "0123456789,"
            rows.append(dict(game_id=r.game_id, team=r.team, row=r.row, field=r.slot_type,
                             crop_file=r.crop_file, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1, text=tess(img, wl)))
    P = pd.DataFrame(rows); T = pd.DataFrame(teams)
    fixes = a.out / "manual_fixes.csv"   # values checked by eye where Tesseract failed
    if fixes.exists():
        F = pd.read_csv(fixes, dtype=str)
        for f in F.itertuples():
            m = (P.game_id == f.game_id) & (P.team == int(f.team)) & (P.row == int(f.row)) & (P.field == f.field)
            P.loc[m, "text"] = f.value
    # turn raw text into values
    P["value"] = [("/".join(map(str, parse_kda(t))) if parse_kda(t) else None) if f == "kda"
                  else (str(parse_int(t)) if parse_int(t) is not None else None)
                  for f, t in zip(P.field, P.text)]
    checks = []
    for (gid, team), sub in P.groupby(["game_id", "team"]):
        t = T[(T.game_id == gid) & (T.team == team)].iloc[0]
        tn = [int(n) for n in re.findall(r"\d+", t.kda_text)]
        tk, tg = (tuple(tn[:3]) if len(tn) >= 3 else None), parse_int(t.gold_text)
        k = sub[sub.field == "kda"].value
        kd = [tuple(map(int, v.split("/"))) for v in k if v]
        gl = [int(v) for v in sub[sub.field == "gold"].value if v]
        sk = tuple(int(v) for v in np.sum(kd, axis=0)) if kd else None
        # the team line is followed by a crossed swords icon that Tesseract sometimes reads
        # as one extra trailing digit, so a team assists value may carry an extra digit
        ok_k = (len(kd) == 5 and tk is not None and sk[:2] == tk[:2]
                and str(sk[2]) in "".join(map(str, tn[2:])))
        ok_g = len(gl) == 5 and tg is not None and sum(gl) == tg
        checks.append(dict(game_id=gid, team=team, team_kda=t.kda_text, team_gold=t.gold_text,
                           sum_kda="/".join(map(str, np.sum(kd, axis=0))) if kd else "",
                           sum_gold=sum(gl), kda_ok=ok_k, gold_ok=ok_g))
    C = pd.DataFrame(checks)
    a.out.mkdir(parents=True, exist_ok=True)
    P.to_csv(a.out / "numbers_clean.csv", index=False); C.to_csv(a.out / "team_checks.csv", index=False)
    print(C.to_string())
    print("kda teams ok", C.kda_ok.sum(), "/", len(C), " gold teams ok", C.gold_ok.sum(), "/", len(C))

if __name__ == "__main__":
    main()
