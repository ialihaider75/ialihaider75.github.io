"""Procedural space art for the portfolio theme.

Every image is generated from a fixed seed, so re-running gives identical output.
Usage: python3 gen.py OUT_DIR SCALE   (SCALE 1.0 = final size, 0.25 = quick preview)
"""
import sys, os
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter



# ---------- noise ----------
def upscale(a, h, w):
    return np.asarray(Image.fromarray(a.astype(np.float32), mode='F').resize((w, h), Image.BICUBIC))


def fbm(h, w, rng, base=3, octaves=7, gain=0.5, lac=2.0):
    """Fractal value noise in roughly [0, 1]."""
    out = np.zeros((h, w), np.float32)
    amp, total, cells = 1.0, 0.0, base
    for _ in range(octaves):
        gh = max(2, int(round(cells * h / w)) + 2)
        gw = int(round(cells)) + 2
        out += amp * upscale(rng.random((gh, gw)), h, w)
        total += amp
        amp *= gain
        cells *= lac
    return out / total


def warped(h, w, rng, base=3, octaves=7, strength=0.18):
    """Domain-warped fbm: gives the swirling, filamentary look of real nebulae."""
    f = fbm(h, w, rng, base, octaves)
    wx = fbm(h, w, rng, base, 5) - 0.5
    wy = fbm(h, w, rng, base, 5) - 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = strength * w
    return map_coordinates(f, [yy + wy * s, xx + wx * s], order=1, mode='reflect')


def norm(a):
    a = a - a.min()
    return a / (a.max() + 1e-9)


def blob(h, w, cx, cy, sx, sy, angle=0.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (xx - cx * w) / w, (yy - cy * h) / w
    c, s = np.cos(angle), np.sin(angle)
    u, v = x * c + y * s, -x * s + y * c
    return np.exp(-(u / sx) ** 2 - (v / sy) ** 2)


def ramp(t, stops):
    """Colour gradient: stops = [(pos, (r, g, b)), ...] with pos ascending."""
    t = np.clip(t, 0, 1)
    out = np.zeros(t.shape + (3,), np.float32)
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
        m = (t >= p0) & (t <= p1)
        k = ((t[m] - p0) / (p1 - p0))[:, None]
        out[m] = np.array(c0) * (1 - k) + np.array(c1) * k
    return out / 255.0


# ---------- stars ----------
STAR_TINTS = np.array([[170, 195, 255], [205, 220, 255], [255, 255, 255], [255, 244, 225], [255, 214, 170]], np.float32) / 255


def add_stars(img, rng, density, bright=0.0, spikes=0, wrap=False, glow_scale=1.0):
    """Power-law star field. density = stars per megapixel; bright = share with halos."""
    h, w, _ = img.shape
    n = int(density * h * w / 1e6)
    xs, ys = rng.random(n) * w, rng.random(n) * h
    mag = rng.pareto(2.4, n) + 1            # many faint, few bright
    lum = np.clip(0.08 * mag, 0, 1.6)
    tint = STAR_TINTS[rng.integers(0, len(STAR_TINTS), n)]
    px, py = xs.astype(int) % w, ys.astype(int) % h
    np.add.at(img, (py, px), tint * lum[:, None])
    # halos and spikes for the brightest few
    order = np.argsort(-lum)[: int(n * bright)]
    for i in order:
        r = int(3 + 10 * lum[i] * glow_scale * max(w, h) / 3840)
        x0, y0 = int(xs[i]), int(ys[i])
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        d2 = (xx ** 2 + yy ** 2) / (r * 0.35) ** 2
        k = np.exp(-d2)[..., None] * tint[i] * lum[i] * 0.9
        if spikes and lum[i] > 1.35:
            L = r * 3
            sl = np.arange(-L, L + 1)
            fall = np.exp(-np.abs(sl) / (L * 0.35))[:, None] * tint[i] * lum[i] * 0.55
            for dy, dx in ((0, 1), (1, 0)):
                yi, xi = y0 + sl * dy, x0 + sl * dx
                ok = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w) if not wrap else np.ones_like(sl, bool)
                np.add.at(img, (yi[ok] % h, xi[ok] % w), fall[ok])
        ys_, xs_ = (y0 + yy) , (x0 + xx)
        if wrap:
            np.add.at(img, (ys_ % h, xs_ % w), k)
        else:
            ok = (ys_ >= 0) & (ys_ < h) & (xs_ >= 0) & (xs_ < w)
            img[ys_[ok], xs_[ok]] += k[ok]
    return img


def finish(img, rng, path, grain=1.4, quality=None):
    img = np.clip(img, 0, None)
    img = img / (1 + 0.35 * img)              # soft tone map keeps star cores from clipping harshly
    img = np.power(np.clip(img * 1.18, 0, 1), 1 / 1.08)
    out = img * 255 + rng.normal(0, grain, img.shape)   # fine grain hides gradient banding
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)
    return path


# ---------- 1. hero nebula ----------
def nebula(w, h, seed, focus):
    rng = np.random.default_rng(seed)
    bg = np.zeros((h, w, 3), np.float32)
    yy = np.linspace(0, 1, h)[:, None, None]
    bg += (np.array([3, 5, 14]) * (1 - yy) + np.array([7, 9, 26]) * yy) / 255

    # large soft clouds + sharp ridged filaments + thin dark dust lanes
    big = norm(warped(h, w, rng, base=1.8, octaves=7, strength=0.25))
    fil1 = 1 - np.abs(2 * norm(warped(h, w, rng, base=3.0, octaves=8, strength=0.16)) - 1)
    fil2 = 1 - np.abs(2 * norm(warped(h, w, rng, base=6.0, octaves=7, strength=0.10)) - 1)
    hue = norm(warped(h, w, rng, base=1.4, octaves=4, strength=0.3))
    lanes = 1 - np.abs(2 * norm(warped(h, w, rng, base=4.0, octaves=7, strength=0.12)) - 1)
    mask = np.zeros((h, w), np.float32)
    for (cx, cy, sx, sy, a, wgt) in focus:
        mask += wgt * blob(h, w, cx, cy, sx, sy, a)
    mask = np.clip(mask, 0, 1.2)

    cloud = np.clip((big - 0.30) * 1.9, 0, 1) ** 1.6
    filaments = (fil1 ** 7) * 0.9 + (fil2 ** 9) * 0.6
    dens = mask * (cloud * 0.75 + filaments * (0.35 + cloud))
    dens *= 1 - 0.85 * np.clip(lanes ** 14 * 1.6, 0, 1) * mask
    dens = np.clip(dens, 0, 1.4)

    col = ramp(hue, [(0.0, (35, 80, 255)), (0.3, (95, 70, 240)), (0.55, (185, 75, 210)), (0.75, (90, 120, 245)), (1.0, (45, 185, 225))])
    glow = gaussian_filter(dens, sigma=w / 160)
    neb = col * (dens ** 1.25)[..., None] * 1.15 + col * glow[..., None] * 0.35
    neb += (np.clip(dens - 0.7, 0, None) ** 2)[..., None] * np.array([0.9, 0.85, 1.0]) * 1.4   # hot cores
    img = bg + neb
    img = add_stars(img, rng, density=2600, bright=0.006, spikes=1)
    return img, rng


# ---------- 2. orbital sunrise over a planet ----------
def horizon(w, h, seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    img += np.array([3, 4, 12], np.float32) / 255
    wash = norm(warped(h, w, rng, base=2, octaves=6, strength=0.2))
    img += (np.clip(wash - 0.55, 0, 1) * 0.25)[..., None] * np.array([0.25, 0.3, 0.9])
    img = add_stars(img, rng, density=1400, bright=0.008, spikes=1)

    R = 2.4 * w
    cx, cy = 0.5 * w, 0.80 * h + R
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = (dist < R).astype(np.float32)
    depth = (R - dist) / h                        # 0 at the limb, grows into the planet
    sun_x = 0.64 * w
    ang = np.exp(-((xx - sun_x) / (0.38 * w)) ** 2)  # light is strongest near the sunrise point

    clouds = norm(warped(h, w, rng, base=6, octaves=7, strength=0.08))
    surf = inside[..., None] * (np.array([4, 8, 22]) / 255 + (clouds ** 2.2)[..., None] * np.array([0.05, 0.08, 0.16]) * np.exp(-depth / 0.09)[..., None] * (0.35 + ang[..., None]))
    img = img * (1 - inside[..., None]) + surf

    out_d = (dist - R) / h                        # distance above the limb
    atmo_in = np.exp(-(np.clip(-out_d, 0, None) / 0.012) ** 1.2) * inside
    atmo_out = np.exp(-np.clip(out_d, 0, None) / 0.035) * (1 - inside)
    band = (atmo_in * 0.9 + atmo_out * 0.7)
    tint = ramp(ang, [(0, (40, 90, 255)), (0.6, (70, 160, 255)), (1, (150, 220, 255))])
    img += tint * (band * (0.25 + 1.2 * ang))[..., None]

    # the sun just cresting the limb
    sy = cy - np.sqrt(R ** 2 - (sun_x - cx) ** 2)
    r2 = ((xx - sun_x) ** 2 + (yy - sy) ** 2) / w ** 2
    img += np.exp(-r2 / 0.00004)[..., None] * np.array([1.6, 1.5, 1.35])
    img += np.exp(-r2 / 0.0012)[..., None] * np.array([0.55, 0.5, 0.6])
    img += np.exp(-r2 / 0.02)[..., None] * np.array([0.08, 0.12, 0.3])
    streak = np.exp(-((yy - sy) / (0.002 * h)) ** 2) * np.exp(-np.abs(xx - sun_x) / (0.09 * w))
    img += streak[..., None] * np.array([0.35, 0.55, 0.95]) * 0.45
    return img, rng


# ---------- 3. spiral galaxy (transparent, for screen blending) ----------
def galaxy(size, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x, y = (xx - size / 2) / (size / 2), (yy - size / 2) / (size / 2)
    c, s = np.cos(0.45), np.sin(0.45)
    x, y = x * c + y * s, -x * s + y * c
    y = y / 0.45                                   # tilt the disc
    r = np.sqrt(x ** 2 + y ** 2) + 1e-6
    th = np.arctan2(y, x)
    wob = (fbm(size, size, rng, base=4, octaves=5) - 0.5) * 1.2     # irregular arms
    phase = 2 * (th - 2.4 * np.log(r)) + wob
    n = norm(warped(size, size, rng, base=7, octaves=8, strength=0.05))
    arms = (0.5 + 0.5 * np.cos(phase)) ** 2.5
    disc = np.exp(-r / 0.34) * (0.22 + 2.2 * arms * (0.3 + n ** 1.5))
    core = np.exp(-(r / 0.06) ** 2) * 2.6 + np.exp(-(r / 0.16) ** 2) * 0.6
    lanes = (0.5 + 0.5 * np.cos(phase + 0.7)) ** 10 * np.exp(-r / 0.4) * (0.4 + n)
    lum = np.clip(disc - 0.9 * lanes, 0, None) + core
    col = ramp(np.clip(r / 0.7, 0, 1), [(0, (255, 232, 200)), (0.18, (230, 220, 255)), (0.45, (140, 160, 255)), (1, (95, 90, 235))])
    img = col * lum[..., None]
    # star-forming knots strung along the arms
    k = int(420 * (size / 2048) ** 2)
    cand_y, cand_x = rng.integers(0, size, (2, k * 6))
    wts = (arms ** 4 * np.exp(-r / 0.22) * n ** 2)[cand_y, cand_x]   # knots sit on the bright inner arms
    pick = np.argsort(-wts * rng.random(k * 6))[:k]
    knots = np.zeros((size, size), np.float32)
    np.add.at(knots, (cand_y[pick], cand_x[pick]), rng.random(k) * 1.4 + 0.3)
    knots = gaussian_filter(knots, size / 1400)
    pinkblue = np.where(rng.random((size, size)) > 0.5, 1, 0)
    img += knots[..., None] * (np.array([1.0, 0.5, 0.9]) * 5 * (size / 2048) ** 2)
    img = add_stars(img * (np.clip(1 - r / 1.15, 0, 1) ** 0.6)[..., None], rng, density=400, bright=0.0)
    img = img / (1 + 0.45 * img)
    alpha = np.clip(img.max(axis=2) * 1.6, 0, 1)
    rgb = np.clip(img / np.maximum(alpha[..., None], 1e-4), 0, 1)
    return np.dstack([rgb, alpha])


# ---------- 4. tileable star layers for parallax ----------
def star_layer(size, seed, density, bright):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    img = add_stars(img, rng, density=density, bright=bright, wrap=True, glow_scale=0.6)
    img = img / (1 + 0.3 * img)
    alpha = np.clip(img.max(axis=2) * 1.4, 0, 1)
    rgb = np.clip(img / np.maximum(alpha[..., None], 1e-4), 0, 1)
    return np.dstack([rgb, alpha])


def save_rgba(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), 'RGBA').save(path)


if __name__ == '__main__':
    OUT = sys.argv[1]
    SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    os.makedirs(OUT, exist_ok=True)
    S = lambda v: max(64, int(round(v * SCALE)))
    W, H = S(3840), S(2160)

    img, rng = nebula(W, H, 7, focus=[(0.74, 0.42, 0.34, 0.2, -0.5, 1.0), (0.95, 0.85, 0.25, 0.18, 0.3, 0.7), (0.45, 0.12, 0.2, 0.1, 0.2, 0.35)])
    finish(img, rng, f'{OUT}/hero-nebula.png')

    PW, PH = S(1440), S(2560)
    img, rng = nebula(PW, PH, 11, focus=[(0.62, 0.30, 0.45, 0.30, -0.9, 1.0), (0.2, 0.85, 0.35, 0.25, 0.4, 0.6)])
    finish(img, rng, f'{OUT}/hero-nebula-portrait.png')

    img, rng = horizon(W, H, 21)
    finish(img, rng, f'{OUT}/orbital-sunrise.png')

    save_rgba(galaxy(S(2048), 31), f'{OUT}/galaxy.png')
    save_rgba(star_layer(S(2048), 41, density=900, bright=0.0), f'{OUT}/stars-far.png')
    save_rgba(star_layer(S(2048), 42, density=90, bright=0.05), f'{OUT}/stars-near.png')
    print('done', W, H)
