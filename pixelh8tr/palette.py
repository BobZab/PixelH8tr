"""Palette loading/saving, built-in presets, palette generation and palette mapping."""
import os
import re
import numpy as np
from PIL import Image

from .color import to_space, luminance, hsv_to_rgb, rgb_to_hsv

MAX_COLORS = 256

# --------------------------------------------------------------------------- presets


def _hex_list(s):
    return np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in s.split()], dtype=np.float32) / 255.0


def _ramp_palette(hues, shades, hue_shift=0.08, sat=(0.35, 0.75), val=(0.12, 0.98)):
    """Classic pixel-art style ramps: shadows shift toward blue/purple, highlights toward yellow."""
    cols = []
    for h in hues:
        for i in range(shades):
            t = i / max(shades - 1, 1)
            hh = (h + (t - 0.5) * hue_shift * (1 if 0.1 < h < 0.6 else -1)) % 1.0
            s = sat[1] - (sat[1] - sat[0]) * abs(t - 0.45) * 1.6
            v = val[0] + (val[1] - val[0]) * t
            cols.append([hh, np.clip(s, 0, 1), v])
    return hsv_to_rgb(np.array(cols, dtype=np.float32))


def _gray(n):
    v = np.linspace(0, 1, n, dtype=np.float32)
    return np.stack([v, v, v], -1)


def _rgbi16():
    cols = []
    for i in range(16):
        hi = 0x55 if i & 8 else 0
        r = (0xAA if i & 4 else 0) + hi
        g = (0xAA if i & 2 else 0) + hi
        b = (0xAA if i & 1 else 0) + hi
        if i == 6:
            g = 0x55  # brown fix
        cols.append([r, g, b])
    return np.array(cols, dtype=np.float32) / 255.0


def _rgb332():
    cols = []
    for r in range(8):
        for g in range(8):
            for b in range(4):
                cols.append([r / 7, g / 7, b / 3])
    return np.array(cols, dtype=np.float32)


def _websafe():
    v = np.arange(6) / 5
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r.ravel(), g.ravel(), b.ravel()], -1).astype(np.float32)


def _earth32():
    hues = [0.03, 0.07, 0.11, 0.25, 0.55, 0.0, 0.7, 0.15]
    return _ramp_palette(hues, 4, hue_shift=0.1, sat=(0.2, 0.55), val=(0.15, 0.9))


PRESETS = {
    "1-Bit": lambda: _hex_list("000000 ffffff"),
    "Handheld Green 4": lambda: _hex_list("0f380f 306230 8bac0f 9bbc0f"),
    "Grayscale 4": lambda: _gray(4),
    "Grayscale 16": lambda: _gray(16),
    "RGBI 16": _rgbi16,
    "Earth Tones 32": _earth32,
    "Hue-Shift Ramps 48": lambda: _ramp_palette(np.linspace(0, 1, 8, endpoint=False), 6),
    "Hue-Shift Ramps 96": lambda: np.concatenate([_ramp_palette(np.linspace(0, 1, 12, endpoint=False), 7), _gray(12)]),
    "Web Safe 216": _websafe,
    "RGB 3-3-2 (256)": _rgb332,
}

# --------------------------------------------------------------------------- file io

PALETTE_FILTER = "Palettes (*.png *.bmp *.gif *.jpg *.hex *.gpl *.pal *.txt *.ase);;All files (*)"


def load_palette(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".bmp", ".gif", ".jpg", ".jpeg", ".tga", ".webp"):
        img = np.asarray(Image.open(path).convert("RGBA"))
        flat = img.reshape(-1, 4)
        flat = flat[flat[:, 3] > 0][:, :3]
        _, idx = np.unique(flat, axis=0, return_index=True)
        cols = flat[np.sort(idx)]  # unique colors, in reading order
        return cols[:MAX_COLORS].astype(np.float32) / 255.0
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    cols = []
    if ext == ".gpl":
        for line in text.splitlines():
            m = re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)", line)
            if m:
                cols.append([int(m.group(i)) for i in (1, 2, 3)])
    elif ext == ".pal" and text.startswith("JASC"):
        for line in text.splitlines()[3:]:
            p = line.split()
            if len(p) >= 3:
                cols.append([int(v) for v in p[:3]])
    else:  # .hex, paint.net .txt, or anything with hex codes
        for line in text.splitlines():
            line = line.split(";")[0].strip().lstrip("#")
            if re.fullmatch(r"[0-9a-fA-F]{8}", line):
                line = line[2:]  # AARRGGBB
            if re.fullmatch(r"[0-9a-fA-F]{6}", line):
                cols.append([int(line[i:i + 2], 16) for i in (0, 2, 4)])
    if not cols:
        raise ValueError(f"No colors found in {path}")
    return np.array(cols[:MAX_COLORS], dtype=np.float32) / 255.0


def save_palette(path, pal):
    pal8 = np.clip(np.round(np.asarray(pal) * 255), 0, 255).astype(np.uint8)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".hex":
        open(path, "w").write("\n".join("%02x%02x%02x" % tuple(c) for c in pal8) + "\n")
    elif ext == ".gpl":
        lines = ["GIMP Palette", "Name: PixelH8tr", "Columns: 16", "#"]
        lines += ["%3d %3d %3d\t#%02x%02x%02x" % (*c, *c) for c in pal8]
        open(path, "w").write("\n".join(lines) + "\n")
    elif ext == ".pal":
        lines = ["JASC-PAL", "0100", str(len(pal8))] + ["%d %d %d" % tuple(c) for c in pal8]
        open(path, "w").write("\r\n".join(lines) + "\r\n")
    else:
        # 256x1 LUT image; unused slots repeat the last color so they never add new colors.
        lut = np.zeros((1, MAX_COLORS, 3), np.uint8)
        lut[0, :len(pal8)] = pal8
        lut[0, len(pal8):] = pal8[-1]
        Image.fromarray(lut, "RGB").save(path)


# --------------------------------------------------------------------------- generation

INIT_MODES = ["K-Means++", "Median Cut", "Luminance Ramp", "Random", "Uniform Grid"]
SORT_MODES = ["None", "Luminance", "Hue", "Frequency"]


def _median_cut(x, k):
    boxes = [x]
    while len(boxes) < k:
        i = max(range(len(boxes)), key=lambda j: (np.ptp(boxes[j], 0).max() * len(boxes[j])) if len(boxes[j]) > 1 else -1)
        b = boxes[i]
        if len(b) < 2:
            break
        ax = np.argmax(np.ptp(b, 0))
        b = b[np.argsort(b[:, ax])]
        h = len(b) // 2
        boxes[i:i + 1] = [b[:h], b[h:]]
    return np.array([b.mean(0) for b in boxes], dtype=np.float32)


def _kmeanspp(x, k, rng):
    centers = [x[rng.integers(len(x))]]
    d2 = np.sum((x - centers[0]) ** 2, 1)
    for _ in range(1, k):
        s = d2.sum()
        if s <= 0:
            break
        c = x[rng.choice(len(x), p=d2 / s)]
        centers.append(c)
        d2 = np.minimum(d2, np.sum((x - c) ** 2, 1))
    return np.array(centers, dtype=np.float32)


def nearest_index(x, centers, weights=None, chunk=65536):
    """Index of nearest center for every row of x (both already in a working space)."""
    if weights is not None:
        x = x * weights
        centers = centers * weights
    out = np.empty(len(x), np.int32)
    cc = np.sum(centers ** 2, 1)
    for s in range(0, len(x), chunk):
        xs = x[s:s + chunk]
        d = cc[None, :] - 2.0 * xs @ centers.T
        out[s:s + chunk] = np.argmin(d, 1)
    return out


def generate_palette(rgb, count=16, space="Oklab", init="K-Means++", iterations=12, samples=40000,
                     seed=1, luma_weight=1.0, sort="Luminance", weights_alpha=None):
    """k-means palette from an sRGB pixel array (N,3). Returns (count,3) sRGB colors."""
    rgb = np.asarray(rgb, np.float32).reshape(-1, 3)
    if weights_alpha is not None:
        rgb = rgb[np.asarray(weights_alpha).reshape(-1) > 0.5] if np.any(weights_alpha > 0.5) else rgb
    rng = np.random.default_rng(seed)
    if len(rgb) > samples:
        rgb = rgb[rng.choice(len(rgb), samples, replace=False)]
    uniq = np.unique(np.round(rgb * 255).astype(np.uint8), axis=0)
    count = int(max(1, min(count, MAX_COLORS)))
    if len(uniq) <= count:
        pal = uniq.astype(np.float32) / 255.0
        return _sort_palette(pal, sort, rgb)
    x = to_space(rgb, space)
    w = np.array([luma_weight, 1, 1], np.float32) if space in ("CIELAB", "Oklab") else None
    xw = x * w if w is not None else x

    if init == "Median Cut":
        c = _median_cut(xw, count)
    elif init == "Luminance Ramp":
        order = np.argsort(luminance(rgb))
        c = np.array([xw[order[int((i + 0.5) / count * len(order))]] for i in range(count)], np.float32)
    elif init == "Random":
        c = xw[rng.choice(len(xw), count, replace=False)]
    elif init == "Uniform Grid":
        n = int(np.ceil(count ** (1 / 3)))
        lo, hi = xw.min(0), xw.max(0)
        g = np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], n) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
        idx = nearest_index(g, xw)  # snap grid points to real colors
        c = np.unique(xw[idx], axis=0)[:count]
    else:
        c = _kmeanspp(xw, count, rng)
    if len(c) < count:  # pad with random samples
        c = np.concatenate([c, xw[rng.choice(len(xw), count - len(c), replace=False)]])

    for _ in range(int(iterations)):
        lab = nearest_index(xw, c)
        sums = np.zeros_like(c)
        np.add.at(sums, lab, xw)
        cnt = np.bincount(lab, minlength=len(c)).astype(np.float32)
        empty = cnt == 0
        newc = np.where(empty[:, None], c, sums / np.maximum(cnt, 1)[:, None])
        if np.any(empty):  # re-seed empty clusters at the worst-fit points
            dist = np.sum((xw - newc[lab]) ** 2, 1)
            worst = np.argsort(dist)[::-1][:int(empty.sum())]
            newc[empty] = xw[worst]
        if np.allclose(newc, c, atol=1e-5):
            c = newc
            break
        c = newc
    if w is not None:
        c = c / w
    from .color import from_space
    pal = np.clip(from_space(c, space), 0, 1)
    pal = np.unique(np.round(pal * 255), axis=0).astype(np.float32) / 255.0
    return _sort_palette(pal, sort, rgb)


def _sort_palette(pal, sort, rgb=None):
    if len(pal) < 2 or sort == "None":
        return pal
    if sort == "Luminance":
        return pal[np.argsort(luminance(pal))]
    if sort == "Hue":
        hsv = rgb_to_hsv(pal)
        key = np.where(hsv[:, 1] < 0.12, -1 + hsv[:, 2], hsv[:, 0] * 10 + hsv[:, 2])
        return pal[np.argsort(key)]
    if sort == "Frequency" and rgb is not None:
        idx = nearest_index(rgb, pal)
        return pal[np.argsort(-np.bincount(idx, minlength=len(pal)))]
    return pal
