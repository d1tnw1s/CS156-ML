"""Line every phone photo up with the clean screenshot of the same game.

For each photo
1. Find SIFT keypoints in the photo and in the clean screenshot and match them
   (Lowe's ratio test at 0.75).
2. Fit a homography with RANSAC. A screen is a flat rectangle, so one 3x3 matrix maps
   any photo of it onto the screenshot, whatever the angle.
3. Warp the photo into the screenshot's frame. Now every crop box from Pipeline 1's
   cropper lands on the same slot in the photo, and the clean labels carry over.

Two checks
    inliers     matches that agree with the homography. Few inliers means a bad fit.
    which game  the photo is also matched against every other screenshot. The game you
                said it belongs to should win by a wide margin.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2, numpy as np, pandas as pd

WORK_W = 2400   # photos are resized to this width before matching

def load_gray(path: Path, width: int | None = None):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    s = 1.0
    if width and img.shape[1] > width:
        s = width / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), s

def features(sift, gray, mask=None):
    return sift.detectAndCompute(gray, mask)

def good_matches(matcher, d1, d2, ratio=0.75):
    pairs = matcher.knnMatch(d1, d2, k=2)
    return [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path, required=True)     # g01 score.png ... (clean)
    ap.add_argument("--photos", type=Path, required=True)    # game_01_1.jpeg ...
    ap.add_argument("--out", type=Path, required=True)       # warped photos land here
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sift = cv2.SIFT_create(nfeatures=8000)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    shots = sorted(a.shots.glob("g* score.png"))
    S = {}
    for p in shots:
        img, g, _ = load_gray(p)
        # skip the empty background on the right, keypoints there are just swirls
        mask = np.zeros_like(g); mask[:, :1650] = 255
        S[p.name[:3]] = (img, *features(sift, g, mask))
    rows = []
    for ph in sorted(a.photos.glob("game_*.jpeg")):
        gid = "g" + ph.stem.split("_")[1]
        img, g, s = load_gray(ph, WORK_W)
        kp, des = features(sift, g)
        votes = {}
        for sid, (simg, skp, sdes) in S.items():
            m = good_matches(matcher, des, sdes)
            if len(m) < 8:
                votes[sid] = (0, None); continue
            src = np.float32([kp[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
            dst = np.float32([skp[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            votes[sid] = (int(inl.sum()) if inl is not None else 0, H)
        ranked = sorted(votes.items(), key=lambda kv: -kv[1][0])
        best, second = ranked[0], ranked[1]
        n_in, H = votes[gid]
        simg = S[gid][0]
        warped = cv2.warpPerspective(img, H, (simg.shape[1], simg.shape[0]), flags=cv2.INTER_AREA,
                                     borderMode=cv2.BORDER_CONSTANT) if H is not None else None
        # how similar the warped photo is to the clean shot, scoreboard area only
        corr = np.nan
        if warped is not None:
            A = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)[330:1180, 40:1600].astype(np.float32)
            B = cv2.cvtColor(simg, cv2.COLOR_BGR2GRAY)[330:1180, 40:1600].astype(np.float32)
            corr = float(np.corrcoef(A.ravel(), B.ravel())[0, 1])
            cv2.imwrite(str(a.out / f"{ph.stem}.png"), warped)
        rows.append(dict(photo=ph.name, game_id=gid, inliers=n_in, best_game=best[0], best_inliers=best[1][0],
                         runner_up=second[0], runner_up_inliers=second[1][0], warp_corr=round(corr, 3),
                         scale_px_per_screen_px=round(1 / s, 3)))
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(a.out / "alignment.csv", index=False)
    print("photos whose best match is the game you gave:", (R.best_game == R.game_id).sum(), "/", len(R))

if __name__ == "__main__":
    main()
