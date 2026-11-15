"""Dither threshold patterns and error-diffusion kernels."""
import numpy as np
from PIL import Image

ORDERED_PATTERNS = ["Bayer 2x2", "Bayer 4x4", "Bayer 8x8", "Cluster Dot 4x4", "Checker", "Horizontal Lines",
                    "Vertical Lines", "Diagonal Lines", "Blue Noise", "White Noise", "Custom Image"]
DIFFUSION_KERNELS = ["Floyd-Steinberg", "Atkinson", "Sierra Lite", "Jarvis-Judice-Ninke"]
DITHER_MODES = ["None", "Ordered", "Ordered (2-Color Blend)", "Error Diffusion"]


def bayer(n):
    m = np.array([[0, 2], [3, 1]], np.float32)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


def _rank(a):
    """Map any array to uniformly distributed thresholds in (0,1) preserving order."""
    flat = a.ravel()
    r = np.empty(flat.size, np.float32)
    r[np.argsort(flat, kind="stable")] = np.arange(flat.size)
    return ((r + 0.5) / flat.size).reshape(a.shape)


_blue_cache = {}


def blue_noise(n=64, seed=7):
    """Cheap blue-ish noise: white noise high-pass filtered then rank-equalized."""
    if n in _blue_cache:
        return _blue_cache[n]
    rng = np.random.default_rng(seed)
    w = rng.random((n, n)).astype(np.float32)
    f = np.fft.fft2(w)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    hp = np.clip(r / 0.35, 0, 1) ** 2
    out = _rank(np.real(np.fft.ifft2(f * hp)))
    _blue_cache[n] = out
    return out


_custom_cache = {}


def load_custom_pattern(path):
    """Any image of any resolution becomes a threshold map (its brightness ranks)."""
    if path in _custom_cache:
        return _custom_cache[path]
    g = np.asarray(Image.open(path).convert("L"), np.float32) / 255.0
    # Keep the image's own levels if it already looks like a threshold map, else equalize.
    t = _rank(g + np.random.default_rng(0).random(g.shape).astype(np.float32) * 1e-4)
    _custom_cache[path] = t
    return t


def pattern(name, custom_path=None):
    if name == "Bayer 2x2":
        return bayer(2)
    if name == "Bayer 4x4":
        return bayer(4)
    if name == "Bayer 8x8":
        return bayer(8)
    if name == "Cluster Dot 4x4":
        m = np.array([[12, 5, 6, 13], [4, 0, 1, 7], [11, 3, 2, 8], [15, 10, 9, 14]], np.float32)
        return (m + 0.5) / 16
    if name == "Checker":
        return np.array([[0.25, 0.75], [0.75, 0.25]], np.float32)
    if name == "Horizontal Lines":
        return np.array([[0.25], [0.75]], np.float32)
    if name == "Vertical Lines":
        return np.array([[0.25, 0.75]], np.float32)
    if name == "Diagonal Lines":
        return (np.array([[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]], np.float32) + 0.5) / 4
    if name == "Blue Noise":
        return blue_noise(64)
    if name == "White Noise":
        return np.random.default_rng(3).random((64, 64)).astype(np.float32)
    if name == "Custom Image":
        if custom_path:
            try:
                return load_custom_pattern(custom_path)
            except Exception:
                pass
        return bayer(4)
    return bayer(4)


def threshold_map(h, w, name, scale=1, offset=(0, 0), custom_path=None):
    """Tile the pattern over an (h,w) grid. scale>1 makes each pattern cell cover more pixels."""
    p = pattern(name, custom_path)
    scale = max(1, int(scale))
    if scale > 1:
        p = np.repeat(np.repeat(p, scale, 0), scale, 1)
    ph, pw = p.shape
    ys = (np.arange(h) + int(offset[1])) % ph
    xs = (np.arange(w) + int(offset[0])) % pw
    return p[ys[:, None], xs[None, :]]


KERNELS = {
    "Floyd-Steinberg": ([(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)], 16),
    "Atkinson": ([(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)], 8),
    "Sierra Lite": ([(1, 0, 2), (-1, 1, 1), (0, 1, 1)], 4),
    "Jarvis-Judice-Ninke": ([(1, 0, 7), (2, 0, 5), (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
                             (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1)], 48),
}


def error_diffuse(img, quantize_px, kernel="Floyd-Steinberg", strength=1.0, serpentine=True, mask=None):
    """Generic error diffusion. img: (h,w,3) float in working space.
    quantize_px(v) -> (quantized value, index) for a single 3-vector.
    Returns (quantized image, index map)."""
    h, w, _ = img.shape
    buf = img.astype(np.float64).copy()
    out = np.zeros_like(buf)
    idx = np.zeros((h, w), np.int32)
    taps, div = KERNELS.get(kernel, KERNELS["Floyd-Steinberg"])
    taps = [(dx, dy, wt / div * strength) for dx, dy, wt in taps]
    for y in range(h):
        rev = serpentine and (y & 1)
        xr = range(w - 1, -1, -1) if rev else range(w)
        row = buf[y]
        for x in xr:
            v = row[x]
            q, i = quantize_px(v)
            out[y, x] = q
            idx[y, x] = i
            if mask is not None and not mask[y, x]:
                continue
            err = v - q
            for dx, dy, wt in taps:
                xx = x - dx if rev else x + dx
                yy = y + dy
                if 0 <= xx < w and yy < h:
                    buf[yy, xx] += err * wt
    return out.astype(np.float32), idx
