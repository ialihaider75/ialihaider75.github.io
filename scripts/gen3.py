"""Milky Way band for the system-walkthroughs scene.

Usage: python3 gen3.py OUT_DIR SCALE   (SCALE 1.0 = 3840x2160)
"""
import sys, os
import numpy as np
from scipy.ndimage import gaussian_filter
from gen import fbm, warped, norm, ramp, add_stars, finish

OUT = sys.argv[1]
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
os.makedirs(OUT, exist_ok=True)


def milky_way(w, h, seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32) + np.array([3, 4, 12], np.float32) / 255
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # the band runs diagonally from lower left to upper right
    ang = -0.42
    u = ((xx - 0.5 * w) * np.cos(ang) + (yy - 0.55 * h) * np.sin(ang)) / w
    v = (-(xx - 0.5 * w) * np.sin(ang) + (yy - 0.55 * h) * np.cos(ang)) / w
    wob = (fbm(h, w, rng, base=2, octaves=4) - 0.5) * 0.08          # the band is not perfectly straight
    d = v + wob
    band = np.exp(-(d / 0.11) ** 2)
    core = np.exp(-(d / 0.045) ** 2) * np.exp(-((u + 0.05) / 0.38) ** 2)   # brighter bulge left of centre
    clouds = norm(warped(h, w, rng, base=9, octaves=8, strength=0.07))
    glow = band * (0.15 + 0.85 * clouds ** 2.2) + core * 0.55 * (0.5 + clouds)
    # dark dust lanes threading along the middle of the band
    lanes = 1 - np.abs(2 * norm(warped(h, w, rng, base=11, octaves=7, strength=0.05)) - 1)
    dust = np.clip(lanes ** 9 * 1.8, 0, 1) * np.exp(-(d / 0.07) ** 2)
    glow *= 1 - 0.8 * dust
    col = ramp(np.clip(core * 1.2 + band * 0.2, 0, 1), [(0, (60, 80, 200)), (0.45, (120, 130, 220)), (0.8, (190, 185, 220)), (1, (240, 225, 210))])
    img += col * (glow * 0.3)[..., None]
    # faint pink emission patches inside the band
    pink = np.clip(norm(warped(h, w, rng, base=9, octaves=6, strength=0.05)) - 0.72, 0, 1) * 3 * band
    img += pink[..., None] * np.array([0.55, 0.18, 0.45]) * 0.5
    # star clouds: far more stars inside the band than outside
    img = add_stars(img, rng, density=1500, bright=0.006, spikes=1)
    dense = np.zeros_like(img)
    dense = add_stars(dense, rng, density=26000, bright=0.0)
    img += dense * (0.08 + 1.1 * band * (0.4 + clouds))[..., None] * (1 - 0.8 * dust)[..., None]
    img += gaussian_filter(dense.mean(axis=2) * band, w / 1600)[..., None] * np.array([0.55, 0.6, 0.85]) * 1.6
    return img, rng


W, H = max(64, round(3840 * SCALE)), max(36, round(2160 * SCALE))
img, rng = milky_way(W, H, 81)
finish(img, rng, f'{OUT}/milky-way.png')
print('done', W, H)
