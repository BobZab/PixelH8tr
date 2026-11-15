"""Texture-editor tools: seamless tiling and generated maps (height, normal, AO, roughness).

Normal-map generation follows the usual height-field approach (as in NormalMap-Online): build a
height map from the image (with contrast, blur/sharpen and invert), take Sobel/Scharr/Prewitt
gradients and convert them to a tangent-space normal. Everything wraps around the edges when
'tileable' is set so the maps tile as well as the color texture.
"""
import numpy as np

from .color import luminance

NORMAL_FILTERS = ["Sobel", "Scharr", "Prewitt"]
HEIGHT_SOURCES = ["Luminance", "Average RGB", "Max RGB", "Alpha"]
SEAMLESS_METHODS = ["Offset Blend", "Mirror"]


# --------------------------------------------------------------------------- filtering


def gaussian_blur(a, sigma, wrap=True):
    """Gaussian blur of a 2D or (H,W,C) float array via FFT. wrap=False reflect-pads the borders."""
    if sigma <= 0.05:
        return a
    a = np.asarray(a, np.float32)
    pad = 0
    if not wrap:
        pad = int(min(np.ceil(sigma * 3), max(a.shape[0], a.shape[1]) // 2))
        pw = ((pad, pad), (pad, pad)) + (((0, 0),) if a.ndim == 3 else ())
        a = np.pad(a, pw, mode="reflect")
    H, W = a.shape[:2]
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy)).astype(np.float32)
    if a.ndim == 3:
        g = g[..., None]
        out = np.fft.irfft2(np.fft.rfft2(a, axes=(0, 1)) * g, s=(H, W), axes=(0, 1))
    else:
        out = np.fft.irfft2(np.fft.rfft2(a) * g, s=(H, W))
    out = out.astype(np.float32)
    if pad:
        out = out[pad:-pad, pad:-pad]
    return out


def blur_sharp(a, amount, wrap=True):
    """amount > 0 blurs (sigma in px), amount < 0 sharpens (unsharp mask)."""
    if amount > 0:
        return gaussian_blur(a, amount, wrap)
    if amount < 0:
        b = gaussian_blur(a, 1.0, wrap)
        return a + (a - b) * (-amount)
    return a


def _shift(a, dy, dx, wrap):
    if wrap:
        return np.roll(np.roll(a, dy, 0), dx, 1)
    p = np.pad(a, ((1, 1), (1, 1)), mode="edge")
    H, W = a.shape
    return p[1 - dy:1 - dy + H, 1 - dx:1 - dx + W]


# --------------------------------------------------------------------------- seamless


def make_seamless(img, method="Offset Blend", width=0.15):
    """Make an (H,W,C) float image tile seamlessly."""
    H, W = img.shape[:2]
    if method == "Mirror":
        # mirror into a 2x2 tile and scale back down (always seamless, symmetric look)
        big = np.concatenate([img, img[:, ::-1]], 1)
        big = np.concatenate([big, big[::-1]], 0)
        return big.reshape(H, 2, W, 2, -1).mean((1, 3)).astype(np.float32)
    # Offset blend: cross-fade each edge band with the opposite side, so the wrap-around matches.
    w = float(np.clip(width, 0.01, 0.5))
    off = np.roll(np.roll(img, H // 2, 0), W // 2, 1)
    yy = np.minimum(np.arange(H), H - 1 - np.arange(H)) / max(H * w, 1)
    xx = np.minimum(np.arange(W), W - 1 - np.arange(W)) / max(W * w, 1)
    my = np.clip(yy, 0, 1)
    mx = np.clip(xx, 0, 1)
    m = (np.minimum(my[:, None], mx[None, :]))  # 0 at the borders, 1 inside
    m = m * m * (3 - 2 * m)
    # the offset copy has its seam in the middle; hide that by keeping the original there
    return (img * m[..., None] + off * (1 - m[..., None])).astype(np.float32)


# --------------------------------------------------------------------------- maps


def height_map(rgba, source="Luminance", contrast=0.0, blur=0.0, invert=False, wrap=True):
    """Height in 0..1 from an (H,W,4) float image."""
    rgb = rgba[..., :3]
    if source == "Average RGB":
        h = rgb.mean(-1)
    elif source == "Max RGB":
        h = rgb.max(-1)
    elif source == "Alpha":
        h = rgba[..., 3]
    else:
        h = luminance(rgb)
    h = blur_sharp(h.astype(np.float32), blur, wrap)
    if contrast:
        h = (h - 0.5) * (1 + contrast) + 0.5
    h = np.clip(h, 0, 1)
    return 1 - h if invert else h


_KERNELS = {"Sobel": (1.0, 2.0), "Scharr": (3.0, 10.0), "Prewitt": (1.0, 1.0)}


def normal_from_height(h, strength=2.5, filt="Sobel", invert_r=False, invert_g=False, wrap=True):
    """Tangent-space normal map (OpenGL / Godot convention, +Y up) from a height map. Returns (H,W,3) 0..1."""
    a, b = _KERNELS.get(filt, _KERNELS["Sobel"])
    s = lambda dy, dx: _shift(h, dy, dx, wrap)  # noqa: E731
    gx = (a * (s(1, -1) - s(1, 1)) + b * (s(0, -1) - s(0, 1)) + a * (s(-1, -1) - s(-1, 1)))
    gy = (a * (s(1, 1) - s(-1, 1)) + b * (s(1, 0) - s(-1, 0)) + a * (s(1, -1) - s(-1, -1)))
    norm = 2 * a + b
    # gx = dh/dx (to the right), gy = dh/d(up) since image rows run downward
    nx = gx / norm * strength
    ny = gy / norm * strength
    if invert_r:
        nx = -nx
    if invert_g:
        ny = -ny
    nz = np.ones_like(nx)
    n = np.stack([-nx, -ny, nz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5).astype(np.float32)


def ao_from_height(h, strength=1.0, radius=4.0, wrap=True):
    """Cavity-style AO: areas lower than their surroundings get darker."""
    if radius <= 0:
        return np.ones_like(h)
    bl = gaussian_blur(h, radius, wrap)
    cav = np.clip((bl - h) * 4 * strength, 0, 1)
    bl2 = gaussian_blur(h, radius * 3, wrap)
    cav = np.maximum(cav, np.clip((bl2 - h) * 2 * strength, 0, 1))
    return (1 - cav).astype(np.float32)


def roughness_from(rgba, h, base=0.8, contrast=0.5, invert=False):
    """Roughness map from brightness: brighter = smoother by default (good start for most materials)."""
    l = luminance(rgba[..., :3])
    r = base - (l - l.mean()) * contrast
    r = np.clip(r, 0, 1)
    return (1 - r if invert else r).astype(np.float32)


def gray_rgba(v):
    v = np.clip(v, 0, 1)
    return np.stack([v, v, v, np.ones_like(v)], -1).astype(np.float32)


def rgb_rgba(v):
    return np.concatenate([v, np.ones(v.shape[:2] + (1,), np.float32)], -1)
