"""Second set of scenes: ringed planet (Stack), lunar horizon with Earthrise (Experience), deep field (Projects).

Usage: python3 gen2.py OUT_DIR SCALE   (SCALE 1.0 = 3840x2160)
"""
import sys, os
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from gen import fbm, warped, norm, ramp, add_stars, finish

OUT = sys.argv[1]
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
os.makedirs(OUT, exist_ok=True)
W, H = max(64, round(3840 * SCALE)), max(36, round(2160 * SCALE))


def space_bg(w, h, rng, stars=1500):
    img = np.zeros((h, w, 3), np.float32) + np.array([3, 4, 12], np.float32) / 255
    wash = norm(warped(h, w, rng, base=2, octaves=6, strength=0.2))
    img += (np.clip(wash - 0.55, 0, 1) * 0.22)[..., None] * np.array([0.3, 0.25, 0.9])
    return add_stars(img, rng, density=stars, bright=0.006, spikes=1)


# ---------- ringed planet ----------
def ringed_planet(w, h, seed):
    rng = np.random.default_rng(seed)
    img = space_bg(w, h, rng)
    cx, cy, R = 0.70 * w, 0.50 * h, 0.27 * h
    tilt = -0.32                                      # planet and rings lean together
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (xx - cx) / R, (yy - cy) / R
    c, s = np.cos(tilt), np.sin(tilt)
    u, v = dx * c + dy * s, -dx * s + dy * c          # planet frame
    r2 = u ** 2 + v ** 2
    disc = r2 < 1
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    L = np.array([-0.62, -0.38, 0.69]); L /= np.linalg.norm(L)
    lam = np.clip(dx * L[0] + dy * L[1] + z * L[2], 0, 1)          # lit from the upper left
    # banded atmosphere: latitude bands bent by turbulence
    turb = (warped(h, w, rng, base=9, octaves=6, strength=0.05) - 0.5)
    lat = v + 0.08 * turb
    bands = 0.5 + 0.32 * np.sin(lat * 22 + 2.5 * np.sin(lat * 6)) * (0.5 + 0.5 * norm(fbm(h, w, rng, base=30, octaves=4))) + 0.12 * (norm(warped(h, w, rng, base=14, octaves=6, strength=0.03)) - 0.5)
    col = ramp(bands, [(0, (60, 70, 140)), (0.35, (100, 108, 175)), (0.7, (150, 150, 200)), (1, (190, 185, 220))])
    planet = col * (lam ** 1.1 * (0.35 + 0.65 * z ** 0.5))[..., None] * 1.0 + col * 0.02
    limb = np.exp(-((1 - np.sqrt(np.clip(r2, 0, 1))) / 0.025) ** 2) * (lam > 0.02)
    planet += limb[..., None] * np.array([0.25, 0.35, 0.8]) * 0.6
    # rings: an ellipse in the planet frame, banded radially with a dark gap
    incl = 0.21
    rv = v / incl
    rr = np.sqrt(u ** 2 + rv ** 2)
    prof = np.interp(rr, np.linspace(1.25, 2.35, 900), 0.45 + 0.55 * norm(gaussian_filter(np.cumsum(rng.normal(0, 1, 900)), 4)) ** 1.2, left=0, right=0)
    prof *= ((rr > 1.25) & (rr < 2.35)) * (1 - 0.92 * np.exp(-((rr - 1.78) / 0.025) ** 2))
    prof *= np.clip((rr - 1.25) / 0.06, 0, 1) * np.clip((2.35 - rr) / 0.08, 0, 1)
    ring_col = ramp(np.clip((rr - 1.25) / 1.1, 0, 1), [(0, (150, 150, 200)), (0.5, (210, 205, 235)), (1, (170, 175, 225))])
    ring_lit = 0.55 + 0.45 * np.clip(-(u * 0.9 + v * 0.3), 0, 1)       # brighter on the sun side
    front = v > 0                                       # near half of the ring passes in front of the planet
    # the planet's shadow falls on the far ring, away from the light
    shadow = (np.abs(u * 0.38 - v * 0.62) < np.sqrt(np.clip(1 - 0, 0, 1)) * 0.95) & (u * L[0] + v * L[1] < -0.2)
    ring_a = np.clip(prof * 0.85, 0, 1)
    ring_rgb = ring_col * (prof * ring_lit)[..., None] * 1.1
    behind = ~front
    img = np.where((behind & ~disc)[..., None], img * (1 - ring_a[..., None]) + ring_rgb * ring_a[..., None] * 1.2, img)
    img = np.where(disc[..., None], planet, img)
    img = np.where(front[..., None], img * (1 - ring_a[..., None]) + ring_rgb * ring_a[..., None] * 1.2, img)
    # ring shadow across the planet just below the near ring
    glow = gaussian_filter(disc.astype(np.float32) * lam, w / 220)
    img += glow[..., None] * np.array([0.08, 0.1, 0.25])
    return img, rng


# ---------- lunar horizon with Earthrise ----------
def lunar(w, h, seed):
    rng = np.random.default_rng(seed)
    img = space_bg(w, h, rng, stars=1100)
    hz = 0.64 * h                                     # horizon line
    sx = np.arange(w, dtype=np.float32)
    hor = hz + 0.012 * h * ((sx - 0.5 * w) / (0.5 * w)) ** 2      # gentle curvature
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    p = np.clip((Y - hor[None, :]) / (h - hz), 0, 1)                # 0 at horizon, 1 at the bottom edge
    # foreshortened base relief: noise stretched sideways, finer near the horizon
    relief = fbm(h, w, rng, base=16, octaves=8)              # isotropic, so no stretch streaks
    grain = fbm(h, w, rng, base=220, octaves=3)              # fine regolith texture
    height = (relief - relief.mean()) * 0.5 + (grain - grain.mean()) * 0.07
    # craters: ellipses squashed by perspective, smaller towards the horizon
    n = int(700 * (w * h) / (3840 * 2160))
    for _ in range(n):
        pp = rng.random() ** 1.7                      # more craters (smaller) near the horizon
        cy = hz + pp * (h - hz) + rng.normal(0, 3)
        cx = rng.random() * w
        r = (rng.pareto(1.9) + 1) * (5 + 45 * pp) * w / 3840
        r = min(r, 260 * w / 3840)
        ry = r * (0.12 + 0.55 * pp)
        P, Q = int(r * 1.6) + 2, int(ry * 1.6) + 2
        oy, ox = np.mgrid[-Q:Q + 1, -P:P + 1].astype(np.float32)
        d = np.sqrt((ox / r) ** 2 + (oy / ry) ** 2)
        bowl = np.where(d < 1, 0.22 * d ** 6 - 0.6 * np.clip(1 - d ** 2, 0, None) ** 1.5, 0.22 * np.exp(-((d - 1) / 0.25) ** 2)) * (d < 1.6)
        iy, ix = int(cy) + oy.astype(int), int(cx) + ox.astype(int)
        ok = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
        np.add.at(height, (iy[ok], ix[ok]), (bowl * 0.42 * min(r, 200 * w / 3840) / (40 * w / 3840))[ok])
    height = gaussian_filter(height, 0.7)
    gy, gx = np.gradient(height)
    shade = np.clip(0.5 - 3.6 * gx * (3840 / w) - 0.9 * gy * (3840 / w), 0.0, 1.2) ** 1.25   # low sun from the right
    maria = np.clip(norm(fbm(h, w, rng, base=3, octaves=5)) * 1.8 - 0.5, 0, 1)
    albedo = 0.5 + 0.5 * (1 - 0.6 * maria)
    grey = (shade * albedo * (0.45 + 0.55 * p ** 0.5))[..., None] * np.array([0.47, 0.47, 0.51])
    ground = (Y > hor[None, :]).astype(np.float32)
    ground = gaussian_filter(ground, 0.6)
    img = img * (1 - ground[..., None]) + grey * ground[..., None]
    # Earth, half lit, hanging above the horizon
    ex, ey, er = 0.73 * w, 0.27 * h, 0.09 * h
    du, dv = (X - ex) / er, (Y - ey) / er
    rr = du ** 2 + dv ** 2
    edisc = rr < 1
    ez = np.sqrt(np.clip(1 - rr, 0, 1))
    Ld = np.array([0.8, -0.25, 0.55]); Ld /= np.linalg.norm(Ld)
    lit = np.clip(du * Ld[0] + dv * Ld[1] + ez * Ld[2], 0, 1)
    land = norm(warped(h, w, rng, base=40, octaves=6, strength=0.004))
    clouds = norm(warped(h, w, rng, base=70, octaves=7, strength=0.006))
    clouds = np.clip((clouds - 0.5) * 2.2, 0, 1) ** 1.6
    clouds = np.maximum(clouds, np.exp(-((dv + 0.0) / 0.12) ** 2) * 0)          # placeholder for bands (none)
    surf = np.array([0.05, 0.17, 0.48]) + np.clip((land - 0.58) * 5, 0, 1)[..., None] * np.array([0.13, 0.12, 0.02])
    surf = surf * (1 - clouds[..., None] * 0.9) + clouds[..., None] * 0.9 * np.array([0.92, 0.95, 1.0])
    earth = surf * (lit ** 0.75 * (0.4 + 0.6 * ez ** 0.4))[..., None] * 1.2
    img = np.where(edisc[..., None], earth, img)
    rim = np.exp(-((np.sqrt(rr) - 1) / 0.03) ** 2) * np.clip(0.15 + du, 0, 1.2)
    img += rim[..., None] * np.array([0.25, 0.5, 1.0]) * 0.45
    return img, rng


# ---------- deep field ----------
def deep_field(w, h, seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32) + np.array([2, 3, 9], np.float32) / 255
    k = 1 / 3840 * w
    n = int(5200 * (w * h) / (3840 * 2160))
    for i in range(n):
        size = (rng.pareto(2.0) + 1) * 3.6 * k
        if size > 70 * k: size = 70 * k * rng.random() + 10 * k
        x0, y0 = rng.random() * w, rng.random() * h
        R = int(size * 3) + 2
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
        ang = rng.random() * np.pi
        ca, sa = np.cos(ang), np.sin(ang)
        u, v = xx * ca + yy * sa, -xx * sa + yy * ca
        e = 0.25 + 0.75 * rng.random()
        kind = rng.random()
        if kind < 0.45:                                 # elliptical: smooth, warm
            prof = np.exp(-np.sqrt((u / size) ** 2 + (v / (size * e)) ** 2) * 2.2)
            col = np.array([1.0, 0.82, 0.6]) * (0.6 + 0.4 * rng.random())
        elif kind < 0.85:                               # spiral: arms + bluish disc
            rr = np.sqrt(u ** 2 + (v / e) ** 2) / size + 1e-3
            th = np.arctan2(v / e, u)
            arms = (0.5 + 0.5 * np.cos(2 * (th - 2.2 * np.log(rr)))) ** 2
            prof = np.exp(-rr * 1.6) * (0.4 + arms) + np.exp(-(rr / 0.2) ** 2) * 0.8
            col = np.array([0.7, 0.78, 1.0])
        else:                                           # faint, red, very distant
            prof = np.exp(-((u / size) ** 2 + (v / (size * e)) ** 2) * 3)
            col = np.array([1.0, 0.45, 0.35]) * 0.7
        bright = (0.35 + rng.random() * 1.1) * (1.8 if size < 6 * k else 1.1)
        tint = col * bright
        ys, xs = (int(y0) + yy.astype(int)), (int(x0) + xx.astype(int))
        ok = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        img[ys[ok], xs[ok]] += prof[ok][:, None] * tint
    img = add_stars(img, rng, density=40, bright=0.25, spikes=1)
    return img, rng


img, rng = ringed_planet(W, H, 51); finish(img, rng, f'{OUT}/ringed-planet.png')
img, rng = lunar(W, H, 61); finish(img, rng, f'{OUT}/lunar-earthrise.png')
img, rng = deep_field(W, H, 71); finish(img, rng, f'{OUT}/deep-field.png')
print('done', W, H)
