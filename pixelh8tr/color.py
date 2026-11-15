"""Color space conversions. All functions take/return float32 arrays shaped (..., 3).

sRGB values are in 0..1. Lab is CIELAB (D65), L in 0..100. Oklab L in 0..1.
"""
import numpy as np

COLOR_SPACES = ["RGB", "Linear RGB", "CIELAB", "Oklab"]


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                     [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
_XYZ2RGB = np.linalg.inv(_RGB2XYZ).astype(np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)


def _f(t):
    d = 6 / 29
    return np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4 / 29)


def _finv(t):
    d = 6 / 29
    return np.where(t > d, t ** 3, 3 * d * d * (t - 4 / 29))


def srgb_to_lab(c):
    xyz = srgb_to_linear(c) @ _RGB2XYZ.T / _WHITE
    f = _f(xyz)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1).astype(np.float32)


def lab_to_srgb(lab):
    lab = np.asarray(lab, dtype=np.float32)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    xyz = np.stack([_finv(fx), _finv(fy), _finv(fz)], -1) * _WHITE
    return linear_to_srgb(xyz @ _XYZ2RGB.T)


_OK_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float32)
_OK_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float32)
_OK_M1I = np.linalg.inv(_OK_M1).astype(np.float32)
_OK_M2I = np.linalg.inv(_OK_M2).astype(np.float32)


def srgb_to_oklab(c):
    lms = srgb_to_linear(c) @ _OK_M1.T
    return (np.cbrt(lms) @ _OK_M2.T).astype(np.float32)


def oklab_to_srgb(lab):
    lms = (np.asarray(lab, dtype=np.float32) @ _OK_M2I.T) ** 3
    return linear_to_srgb(lms @ _OK_M1I.T)


def to_space(c, space):
    """sRGB (0..1) -> working space. Lab is rescaled so channels are roughly 0..1 sized,
    which keeps distance weighting comparable between spaces."""
    if space == "RGB":
        return np.asarray(c, dtype=np.float32)
    if space == "Linear RGB":
        return srgb_to_linear(c)
    if space == "CIELAB":
        return srgb_to_lab(c) / 100.0
    if space == "Oklab":
        return srgb_to_oklab(c)
    raise ValueError(space)


def from_space(c, space):
    if space == "RGB":
        return np.clip(np.asarray(c, dtype=np.float32), 0, 1)
    if space == "Linear RGB":
        return linear_to_srgb(c)
    if space == "CIELAB":
        return lab_to_srgb(np.asarray(c) * 100.0)
    if space == "Oklab":
        return oklab_to_srgb(c)
    raise ValueError(space)


def luminance(c):
    c = np.asarray(c, dtype=np.float32)
    return c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722


def rgb_to_hsv(c):
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = np.max(c, -1)
    mn = np.min(c, -1)
    d = mx - mn
    h = np.zeros_like(mx)
    safe = np.where(d == 0, 1, d)
    h = np.where(mx == r, ((g - b) / safe) % 6, h)
    h = np.where(mx == g, (b - r) / safe + 2, h)
    h = np.where(mx == b, (r - g) / safe + 4, h)
    h = np.where(d == 0, 0, h) / 6.0
    s = np.where(mx == 0, 0, d / np.where(mx == 0, 1, mx))
    return np.stack([h % 1.0, s, mx], -1)


def hsv_to_rgb(hsv):
    h, s, v = hsv[..., 0] * 6, hsv[..., 1], hsv[..., 2]
    i = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    choices_r = [v, q, p, p, t, v]
    choices_g = [t, v, v, q, p, p]
    choices_b = [p, p, t, v, v, q]
    r = np.choose(i, choices_r)
    g = np.choose(i, choices_g)
    b = np.choose(i, choices_b)
    return np.stack([r, g, b], -1).astype(np.float32)
