"""Make a clean crop look like a phone photo of a monitor.

Every step copies something visible in the real photos:
    misalignment   the homography is good to a pixel or two, not perfectly
    perspective    the slot is seen at an angle, so its square becomes a slight trapezoid
    blur           focus and motion
    resolution     the crop is resampled at a different scale
    color          the camera's white balance, exposure and contrast
    glare          lamps and windows reflected on the screen
    moire          the camera's pixel grid beating against the screen's pixel grid
    noise, JPEG    sensor noise and compression
"""
from __future__ import annotations
import cv2, numpy as np

def photo_like(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """img: HxWx3 uint8 RGB. Returns the same size, uint8."""
    h, w = img.shape[:2]
    a = img.astype(np.float32) / 255.0
    # perspective plus a small shift
    j = strength * 0.06 * min(h, w)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-j, j, size=(4, 2)).astype(np.float32)
    dst += rng.uniform(-0.05, 0.05, size=2).astype(np.float32) * np.float32([w, h]) * strength
    M = cv2.getPerspectiveTransform(src, dst)
    a = cv2.warpPerspective(a, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    # resolution loss
    if rng.random() < 0.7:
        s = rng.uniform(0.45, 1.0)
        small = cv2.resize(a, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA)
        a = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    # blur
    sig = rng.uniform(0, 1.4 * strength)
    if sig > 0.2:
        a = cv2.GaussianBlur(a, (0, 0), sig)
    # color: exposure, contrast, gamma, white balance, saturation
    a = np.clip(a, 0, 1) ** rng.uniform(0.7, 1.4)
    mean = a.mean()
    a = (a - mean) * rng.uniform(0.6, 1.25) + mean * rng.uniform(0.7, 1.35)
    a = a * rng.uniform(0.85, 1.15, size=3)
    gray = a.mean(axis=2, keepdims=True)
    a = gray + (a - gray) * rng.uniform(0.6, 1.2)
    # glare: a soft bright blob, sometimes bluish like a window
    if rng.random() < 0.5 * strength:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = rng.uniform(-0.3, 1.3) * h, rng.uniform(-0.3, 1.3) * w
        r = rng.uniform(0.3, 1.5) * max(h, w)
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))[..., None]
        tint = np.float32([1, 1, 1]) * rng.uniform(0.85, 1.0, size=3)
        a = a + blob * rng.uniform(0.15, 0.7) * tint
    # moire
    if rng.random() < 0.4 * strength:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        th = rng.uniform(0, np.pi); f = rng.uniform(0.25, 1.2)
        wave = np.sin(f * (xx * np.cos(th) + yy * np.sin(th)) + rng.uniform(0, 6.3))[..., None]
        a = a + wave * rng.uniform(0.01, 0.06) * rng.uniform(0.5, 1.0, size=3)
    # noise and JPEG
    a = a + rng.normal(0, rng.uniform(0, 0.03), size=a.shape)
    out = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    q = int(rng.uniform(35, 95))
    ok, enc = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()
