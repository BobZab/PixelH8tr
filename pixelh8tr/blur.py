"""Blur filter for textures.

Two modes:
  * 2D  - separable box-blur passes in texture space ("Gaussian steps" = number of passes; more = closer
          to a true gaussian, a bit slower). Wraps around the edges when the texture is seamless.
  * 3D  - blurs across UV seams using the model: every texel is splatted into a voxel grid at its world
          position, the grid is blurred, and each texel reads back its blurred colour. Neighbouring faces
          blend even when they are far apart in the texture (like a position-map / voxel blur).

Options: linear-light blending, dithered output, alpha keep/blur, and a mask (image + levels) that
controls where the blur applies.
"""
import numpy as np
from PIL import Image

from .color import srgb_to_linear, linear_to_srgb
from .dither import bayer

ALPHA_MODES = ["Keep Alpha", "Blur Alpha"]


# --------------------------------------------------------------------------- box passes


def _box_axis(a, r, axis, wrap):
    """Box blur of radius r (window 2r+1) along one axis, via cumulative sums."""
    if r <= 0:
        return a
    n = a.shape[axis]
    if wrap:
        pad = np.concatenate([np.take(a, range(n - r - 1, n), axis), a, np.take(a, range(0, r), axis)], axis)
    else:
        first = np.take(a, [0], axis)
        last = np.take(a, [n - 1], axis)
        pad = np.concatenate([np.repeat(first, r + 1, axis), a, np.repeat(last, r, axis)], axis)
    c = np.cumsum(pad, axis=axis, dtype=np.float64)
    hi = np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis)
    lo = np.take(c, range(0, n), axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def _box_radius(sigma, steps):
    """Box radius whose `steps` repeated passes approximate a gaussian of this sigma."""
    steps = max(1, int(steps))
    w = np.sqrt(12.0 * sigma * sigma / steps + 1.0)
    return max(0, int(round((w - 1) / 2)))


def blur_2d(a, sigma, steps=3, wrap=True):
    r = _box_radius(sigma, steps)
    if r == 0:
        return a
    for _ in range(max(1, int(steps))):
        a = _box_axis(a, r, 0, wrap)
        a = _box_axis(a, r, 1, wrap)
    return a


# --------------------------------------------------------------------------- 3D voxel blur


def blur_3d(values, weights, pos, sigma_world, steps=3, max_cells=160):
    """values (N,C) at world positions pos (N,3), weights (N,). Returns blurred (N,C)."""
    lo = pos.min(0)
    ext = np.maximum(pos.max(0) - lo, 1e-6)
    voxel = max(sigma_world / 1.5, float(ext.max()) / max_cells)
    dims = np.ceil(ext / voxel).astype(int) + 2
    f = (pos - lo) / voxel + 0.5
    i0 = np.floor(f).astype(int)
    t = f - i0
    C = values.shape[1]
    ncell = int(np.prod(dims))
    flat = np.zeros((ncell, C + 1), np.float64)
    wv = np.concatenate([values * weights[:, None], weights[:, None]], 1).astype(np.float64)
    # trilinear splat (bincount is far faster than np.add.at)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                k = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) *
                     (t[:, 2] if dz else 1 - t[:, 2]))
                ix = np.ravel_multi_index((np.minimum(i0[:, 0] + dx, dims[0] - 1),
                                           np.minimum(i0[:, 1] + dy, dims[1] - 1),
                                           np.minimum(i0[:, 2] + dz, dims[2] - 1)), dims)
                for c in range(C + 1):
                    flat[:, c] += np.bincount(ix, weights=wv[:, c] * k, minlength=ncell)
    grid = flat.reshape(tuple(dims) + (C + 1,)).astype(np.float32)
    r = _box_radius(sigma_world / voxel, steps)
    for _ in range(max(1, int(steps))):
        for ax in range(3):
            grid = _box_axis(grid, r, ax, False)
    # trilinear read-back
    out = np.zeros((len(pos), C + 1), np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                k = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) *
                     (t[:, 2] if dz else 1 - t[:, 2]))
                out += grid[np.minimum(i0[:, 0] + dx, dims[0] - 1), np.minimum(i0[:, 1] + dy, dims[1] - 1),
                            np.minimum(i0[:, 2] + dz, dims[2] - 1)] * k[:, None]
    w = out[:, C:C + 1]
    return np.where(w > 1e-6, out[:, :C] / np.maximum(w, 1e-6), values)


# --------------------------------------------------------------------------- mask / levels


def levels(m, in_black=0.0, in_white=1.0, gamma=1.0, out_black=0.0, out_white=1.0):
    m = np.clip((m - in_black) / max(in_white - in_black, 1e-6), 0, 1)
    if gamma != 1.0:
        m = m ** (1.0 / max(gamma, 1e-3))
    return out_black + m * (out_white - out_black)


_mask_cache = {}


def load_mask(path, h, w):
    key = (path, h, w)
    if key not in _mask_cache:
        im = Image.open(path).convert("L").resize((w, h), Image.BILINEAR)
        _mask_cache.clear()
        _mask_cache[key] = np.asarray(im, np.float32) / 255.0
    return _mask_cache[key]


# --------------------------------------------------------------------------- main entry


def amount_to_sigma(amount, size_px):
    """Blur Amount 0..1 -> sigma in pixels (0.5 = 1% of the texture size; 1.0 = 4%)."""
    return float(amount) ** 2 * 0.04 * size_px


def apply_blur(img, s, raster=None, geo=None):
    """img (H,W,4) float sRGB. raster/geo enable the 3D (across-seams) blur for model textures."""
    H, W = img.shape[:2]
    sigma_px = amount_to_sigma(s.blur_amount, max(H, W))
    if sigma_px < 0.3:
        return img
    rgb = img[..., :3]
    a = img[..., 3:4]
    work = srgb_to_linear(rgb) if s.blur_linear else rgb
    # premultiply by alpha so transparent texels don't bleed their (meaningless) colour
    data = np.concatenate([work * a, a], -1)
    use_3d = s.blur_3d and raster is not None and geo is not None and raster.mask.any()
    if use_3d:
        m = raster.mask
        sigma_world = sigma_px * raster.texel_world
        out = data.copy()
        out[m] = blur_3d(data[m], np.ones(int(m.sum()), np.float32), raster.pos[m], sigma_world, s.blur_steps)
        if (~m).any():  # gutters / unused texture area: plain 2D blur
            b2 = blur_2d(data, sigma_px, s.blur_steps, s.seamless)
            out[~m] = b2[~m]
    else:
        out = blur_2d(data, sigma_px, s.blur_steps, wrap=s.seamless)
    ba = out[..., 3:4]
    brgb = np.where(ba > 1e-6, out[..., :3] / np.maximum(ba, 1e-6), work)
    if s.blur_linear:
        brgb = linear_to_srgb(brgb)
    new_a = ba if s.blur_alpha == "Blur Alpha" else a
    # mask (where to blur) with levels
    if s.blur_mask_path:
        try:
            mk = load_mask(s.blur_mask_path, H, W)
        except Exception:
            mk = np.ones((H, W), np.float32)
    else:
        mk = np.ones((H, W), np.float32)
    if s.blur_mask_invert:
        mk = 1 - mk
    mk = levels(mk, s.lv_in_black, s.lv_in_white, s.lv_gamma, s.lv_out_black, s.lv_out_white)[..., None]
    res_rgb = rgb * (1 - mk) + brgb * mk
    res_a = a * (1 - mk) + new_a * mk
    if s.blur_dither:  # tiny ordered dither so smooth gradients don't band at 8 bits
        b = bayer(8)
        d = (b[np.arange(H)[:, None] % 8, np.arange(W)[None, :] % 8] - 0.5) / 255.0
        res_rgb = res_rgb + d[..., None]
    return np.concatenate([np.clip(res_rgb, 0, 1), np.clip(res_a, 0, 1)], -1).astype(np.float32)


def blur_normal_map(nrm_u8, s):
    """Blur a generated normal map with the same amount and renormalise ('Create Blurred Normals')."""
    H, W = nrm_u8.shape[:2]
    n = nrm_u8[..., :3].astype(np.float32) / 255.0 * 2 - 1
    n = blur_2d(n, amount_to_sigma(s.blur_amount, max(H, W)), s.blur_steps, wrap=s.seamless)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    out = nrm_u8.copy()
    out[..., :3] = np.clip((n * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out
