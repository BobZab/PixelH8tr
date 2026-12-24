"""The PixelH8tr filter pipeline.

Stages:
  1. (optional) bake lighting into albedo using mesh normals rasterized in UV space
  2. resample to the pixel grid  (Nearest Neighbor / Nearest Softer / Area Average / Dominant Color)
  3. color adjustments           (brightness, contrast, saturation, hue, gamma)
  4. quantize + dither           (Per Channel / Lookup Table / Generate Palette, ordered or error diffusion)
  5. alpha handling + output sizing (upscaled to original, true pixel grid, or grid x N)
"""
import json
import time
from dataclasses import dataclass, asdict, field, fields

import numpy as np

from . import color as C
from . import dither as D
from . import palette as P

KEEP_LINES = "Dominant (Keep Lines)"
RESAMPLE_MODES = [KEEP_LINES, "Dominant Color", "Nearest Neighbor", "Nearest Softer", "Area Average"]
SIZE_MODES = ["Pixel Size", "Grid Resolution"]
QUANT_MODES = ["None", "Per Channel", "Lookup Table", "Generate Palette"]
ALPHA_MODES = ["Keep (Pixelated)", "Cutout (Threshold)", "Force Opaque"]
SOURCE_SIZE = "Source Size (Blockbench-safe)"
OUTPUT_SIZES = ["Original Size (Blocky)", "Pixel Grid (True Res)", "Pixel Grid x N", SOURCE_SIZE]
AUX_MODES = ["Off", "Pixelate", "Pixelate + Quantize"]
EMISSIVE_MODES = ["Off", "Pixelate", "Full Filter"]


@dataclass
class Settings:
    # --- pixelate
    pixelate: bool = False
    size_mode: str = "Pixel Size"
    pixel_w: int = 2
    pixel_h: int = 4
    grid_w: int = 64
    grid_h: int = 64
    lock_square: bool = True
    resample: str = "Dominant (Keep Lines)"
    softness: float = 0.5
    line_threshold: float = 0.15
    # --- blur filter
    blur_enable: bool = False
    blur_amount: float = 0.5
    blur_steps: int = 3
    blur_linear: bool = True
    blur_dither: bool = True
    blur_3d: bool = True
    blur_normals: bool = False
    blur_alpha: str = "Keep Alpha"
    blur_mask_path: str = ""
    blur_mask_invert: bool = False
    lv_in_black: float = 0.0
    lv_in_white: float = 1.0
    lv_gamma: float = 1.0
    lv_out_black: float = 0.0
    lv_out_white: float = 1.0
    # --- adjustments
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue_shift: float = 0.0
    gamma: float = 1.0
    # --- quantization
    quant_mode: str = "None"
    bits_r: int = 5
    bits_g: int = 5
    bits_b: int = 5
    link_bits: bool = True
    lut_source: str = "Preset"
    lut_preset: str = "Hue-Shift Ramps 48"
    lut_path: str = ""
    gen_count: int = 16
    gen_init: str = "K-Means++"
    gen_iterations: int = 12
    gen_space: str = "Oklab"
    gen_luma_weight: float = 1.0
    gen_seed: int = 1
    gen_sort: str = "Luminance"
    gen_shared: bool = True
    map_space: str = "Oklab"
    map_luma_weight: float = 1.0
    # --- dither
    dither_mode: str = "None"
    dither_pattern: str = "Bayer 4x4"
    dither_custom_path: str = ""
    dither_strength: float = 1.0
    dither_scale: int = 1
    dither_offset_x: int = 0
    dither_offset_y: int = 0
    dither_kernel: str = "Floyd-Steinberg"
    dither_serpentine: bool = True
    # --- alpha / output
    alpha_mode: str = "Keep (Pixelated)"
    alpha_threshold: float = 0.5
    output_size: str = "Original Size (Blocky)"
    output_mult: int = 2
    # --- other glTF channels
    normal_mode: str = "Pixelate"
    mr_mode: str = "Pixelate"
    occlusion_mode: str = "Pixelate"
    emissive_mode: str = "Pixelate"
    aux_levels: int = 8
    # --- working resolution / texture editing
    working_res: str = "Auto"
    seamless: bool = False
    seamless_method: str = "Offset Blend"
    seamless_width: float = 0.15
    # --- surface detail (for flat-color textures)
    fx_enable: bool = False
    fx_seed: int = 1
    edge_width: float = 1.0
    edge_highlight: float = 0.0
    edge_wear: float = 0.0
    wear_breakup: float = 0.6
    wear_color: str = "#c8c4b8"
    noise_amount: float = 0.12
    noise_scale: float = 3.0
    color_variation: float = 0.1
    scratch_amount: float = 0.0
    dirt_amount: float = 0.3
    dirt_color: str = "#2a2119"
    dirt_height: float = 0.5
    # --- lighting bake
    bake: bool = False
    light_type: str = "Directional"
    light_azimuth: float = 35.0
    light_elevation: float = 55.0
    light_distance: float = 2.5
    light_falloff: float = 0.5
    light_intensity: float = 1.0
    light_color: str = "#fff4e0"
    ambient: float = 0.45
    ambient_color: str = "#8090c0"
    ground_color: str = "#40342c"
    ao_amount: float = 0.7
    ao_distance: float = 0.3
    ao_samples: int = 12
    shadow_amount: float = 0.7
    shadow_softness: float = 0.05
    spec_amount: float = 0.25
    spec_power: float = 24.0
    rim_amount: float = 0.0
    height_gradient: float = 0.0
    light_bands: int = 0
    shadow_tint_amount: float = 0.25
    # --- generated maps (normal / height / AO / roughness)
    maps_source: str = "Processed"
    nm_enable: bool = False
    nm_strength: float = 2.5
    nm_filter: str = "Sobel"
    nm_invert_r: bool = False
    nm_invert_g: bool = False
    height_source: str = "Luminance"
    height_contrast: float = 0.0
    height_blur: float = 0.0
    height_invert: bool = False
    ao_map_enable: bool = False
    ao_map_strength: float = 1.0
    ao_map_radius: float = 4.0
    rough_enable: bool = False
    rough_base: float = 0.8
    rough_contrast: float = 0.5
    rough_invert: bool = False
    maps_wrap: bool = True
    embed_maps: bool = True
    # --- export
    force_nearest: bool = True
    gltf_filter: str = "Nearest"

    def to_json(self):
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        s = cls()
        for k, v in d.items():
            if k in names:
                setattr(s, k, type(getattr(s, k))(v))
        return s

    def copy(self):
        return Settings.from_dict(asdict(self))


# --------------------------------------------------------------------------- grid / resample


def grid_dims(h, w, s: Settings):
    if not s.pixelate:
        return h, w
    if s.size_mode == "Grid Resolution":
        gw = max(1, min(int(s.grid_w), w))
        gh = max(1, int(round(h * gw / w))) if s.lock_square else max(1, min(int(s.grid_h), h))
    else:
        px = max(1, int(s.pixel_w))
        py = px if s.lock_square else max(1, int(s.pixel_h))
        gw = max(1, int(np.ceil(w / px)))
        gh = max(1, int(np.ceil(h / py)))
    return gh, gw


def _sample_positions(n_cells, size, n_sub, frac):
    """Pixel coordinates of n_sub sub-samples in each of n_cells cells spanning `size` pixels."""
    cell = size / n_cells
    centers = (np.arange(n_cells) + 0.5) * cell
    if n_sub <= 1:
        offs = np.zeros(1)
    else:
        offs = ((np.arange(n_sub) + 0.5) / n_sub - 0.5) * frac * cell
    pos = np.floor(centers[:, None] + offs[None, :]).astype(np.int64)
    return np.clip(pos, 0, size - 1)


def resample(img, gh, gw, mode="Nearest Neighbor", softness=0.5, normal_map=False, line_threshold=0.2):
    """img: (H,W,4) float. Returns (gh,gw,4)."""
    H, W = img.shape[:2]
    if (gh, gw) == (H, W):
        return img.copy()
    cell_y, cell_x = H / gh, W / gw
    if mode == "Nearest Neighbor":
        frac = 0.0
    elif mode == "Nearest Softer":
        frac = float(np.clip(softness, 0.0, 1.0))
    else:
        frac = 1.0
    if mode == KEEP_LINES:
        frac = 1.0
    cap = 6 if mode in ("Dominant Color", KEEP_LINES) else 16
    ny = 1 if frac == 0 else int(min(cap, max(1, np.ceil(cell_y * frac))))
    nx = 1 if frac == 0 else int(min(cap, max(1, np.ceil(cell_x * frac))))
    ys = _sample_positions(gh, H, ny, frac)  # (gh, ny)
    xs = _sample_positions(gw, W, nx, frac)  # (gw, nx)
    samp = img[ys[:, None, :, None], xs[None, :, None, :]]  # (gh,gw,ny,nx,4)
    samp = samp.reshape(gh, gw, ny * nx, 4)
    if normal_map:
        n = samp[..., :3] * 2 - 1
        n = n.mean(2)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        return np.concatenate([n * 0.5 + 0.5, samp[..., 3:].mean(2)], -1).astype(np.float32)
    a = samp[..., 3:4]
    if mode == KEEP_LINES and samp.shape[2] > 1:
        return _dominant_keep_lines(samp, line_threshold)
    if mode == "Dominant Color" and samp.shape[2] > 1:
        n = samp.shape[2]
        out = np.empty((gh, gw, 4), np.float32)
        rows = max(1, int(4_000_000 // max(gw * n * n, 1)))
        for r0 in range(0, gh, rows):
            sm = samp[r0:r0 + rows]
            q = np.round(sm[..., :3] * 31).astype(np.int32)
            key = (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]
            key = np.where(sm[..., 3] > 0.5, key, -1 - key)  # transparent samples count separately
            eq = (key[..., :, None] == key[..., None, :]).sum(-1)
            best = np.argmax(eq, -1)
            out[r0:r0 + rows] = np.take_along_axis(sm, best[..., None, None], 2)[:, :, 0]
        return out
    wsum = a.sum(2)
    rgb = np.where(wsum > 1e-6, (samp[..., :3] * a).sum(2) / np.maximum(wsum, 1e-6), samp[..., :3].mean(2))
    return np.concatenate([rgb, a.mean(2)], -1).astype(np.float32)


def _dominant_keep_lines(samp, threshold):
    """Most common colour per cell, except that a thin detail (a colour covering >= threshold of the
    cell that is not the main colour of any neighbouring cell) wins. Thin lines become continuous 1-pixel
    lines instead of breaking up; boundaries between large areas stay where they are."""
    gh, gw, n, _ = samp.shape
    q = np.round(samp[..., :3] * 31).astype(np.int32)
    key = (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]
    key = np.where(samp[..., 3] > 0.5, key, -1 - key)
    dom_idx = np.empty((gh, gw), np.int64)
    cand_idx = np.empty((gh, gw), np.int64)
    cand_frac = np.empty((gh, gw), np.float32)
    rows = max(1, int(4_000_000 // max(gw * n * n, 1)))
    for r0 in range(0, gh, rows):
        k = key[r0:r0 + rows]
        eq = k[..., :, None] == k[..., None, :]
        cnt = eq.sum(-1)
        di = np.argmax(cnt, -1)
        dom_idx[r0:r0 + rows] = di
        dkey = np.take_along_axis(k, di[..., None], 2)
        other = k != dkey
        ccnt = np.where(other, cnt, -1)
        ci = np.argmax(ccnt, -1)
        cand_idx[r0:r0 + rows] = ci
        cand_frac[r0:r0 + rows] = np.maximum(np.take_along_axis(ccnt, ci[..., None], 2)[..., 0], 0) / n
    dom_key = np.take_along_axis(key, dom_idx[..., None], 2)[..., 0]
    cand_key = np.take_along_axis(key, cand_idx[..., None], 2)[..., 0]
    # is the candidate colour the main colour of any of the 8 neighbours? then it's an area edge, not a line
    pad = np.pad(dom_key, 1, mode="edge")
    near = np.zeros((gh, gw), bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            near |= pad[dy:dy + gh, dx:dx + gw] == cand_key
    use = (cand_frac >= threshold) & ~near
    pick = np.where(use, cand_idx, dom_idx)
    return np.take_along_axis(samp, pick[..., None, None], 2)[:, :, 0].astype(np.float32)


def upscale(grid, H, W):
    gh, gw = grid.shape[:2]
    ys = np.minimum((np.arange(H) * gh) // H, gh - 1)
    xs = np.minimum((np.arange(W) * gw) // W, gw - 1)
    return grid[ys[:, None], xs[None, :]]


# --------------------------------------------------------------------------- adjustments


def adjust(rgb, s: Settings):
    c = rgb
    if s.brightness:
        c = c + s.brightness
    if s.contrast:
        c = (c - 0.5) * (1 + s.contrast) + 0.5
    c = np.clip(c, 0, 1)
    if s.gamma != 1.0:
        c = np.power(c, 1.0 / max(s.gamma, 1e-3))
    if s.saturation or s.hue_shift:
        hsv = C.rgb_to_hsv(c)
        hsv[..., 0] = (hsv[..., 0] + s.hue_shift / 360.0) % 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * (1 + s.saturation), 0, 1)
        c = C.hsv_to_rgb(hsv)
    return np.clip(c, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------- palettes


def resolve_lut(s: Settings):
    if s.lut_source == "File" and s.lut_path:
        return P.load_palette(s.lut_path)
    fn = P.PRESETS.get(s.lut_preset) or next(iter(P.PRESETS.values()))
    return fn().astype(np.float32)


def generate_from_grids(grids, s: Settings):
    pix = [g[..., :3].reshape(-1, 3) for g in grids]
    alp = [g[..., 3].reshape(-1) for g in grids]
    return P.generate_palette(np.concatenate(pix), count=s.gen_count, space=s.gen_space, init=s.gen_init,
                              iterations=s.gen_iterations, seed=s.gen_seed, luma_weight=s.gen_luma_weight,
                              sort=s.gen_sort, weights_alpha=np.concatenate(alp))


# --------------------------------------------------------------------------- quantize


def _per_channel(rgb, s: Settings):
    bits = np.array([s.bits_r, s.bits_g, s.bits_b] if not s.link_bits else [s.bits_r] * 3, np.float32)
    levels = np.maximum(2 ** np.clip(bits, 1, 8) - 1, 1)
    h, w = rgb.shape[:2]
    if s.dither_mode in ("Ordered", "Ordered (2-Color Blend)"):
        t = D.threshold_map(h, w, s.dither_pattern, s.dither_scale, (s.dither_offset_x, s.dither_offset_y),
                            s.dither_custom_path)
        v = rgb * levels + (t[..., None] - 0.5) * s.dither_strength
        return np.clip(np.round(v), 0, levels) / levels
    if s.dither_mode == "Error Diffusion":
        def q(v):
            r = np.clip(np.round(v * levels), 0, levels) / levels
            return r, 0
        out, _ = D.error_diffuse(rgb, q, s.dither_kernel, s.dither_strength, s.dither_serpentine)
        return out
    return np.round(rgb * levels) / levels


def _palette_map(rgb, pal, s: Settings):
    h, w = rgb.shape[:2]
    space = s.map_space
    wts = np.array([s.map_luma_weight, 1, 1], np.float32) if space in ("CIELAB", "Oklab") else np.ones(3, np.float32)
    x = C.to_space(rgb.reshape(-1, 3), space) * wts
    pc = C.to_space(pal, space) * wts
    mode = s.dither_mode if len(pal) > 1 else "None"

    if mode == "Ordered":
        t = D.threshold_map(h, w, s.dither_pattern, s.dither_scale, (s.dither_offset_x, s.dither_offset_y),
                            s.dither_custom_path).reshape(-1)
        # spread = typical distance between neighbouring palette colors
        dd = np.sqrt(np.maximum(np.sum(pc ** 2, 1)[:, None] - 2 * pc @ pc.T + np.sum(pc ** 2, 1)[None], 0))
        np.fill_diagonal(dd, np.inf)
        spread = float(np.median(dd.min(1)))
        axis = np.array([1, 0, 0], np.float32) if space in ("CIELAB", "Oklab") else np.ones(3, np.float32) / np.sqrt(3)
        x = x + ((t - 0.5) * s.dither_strength * spread)[:, None] * axis[None]
        idx = P.nearest_index(x, pc)
    elif mode == "Ordered (2-Color Blend)":
        t = D.threshold_map(h, w, s.dither_pattern, s.dither_scale, (s.dither_offset_x, s.dither_offset_y),
                            s.dither_custom_path).reshape(-1)
        # the two candidates and blend factor depend only on the color: solve once per unique color
        ux, inv = _unique_colors(rgb, x)
        cc = np.sum(pc ** 2, 1)
        first = np.empty(len(ux), np.int32)
        second = np.empty(len(ux), np.int32)
        fac = np.empty(len(ux), np.float32)
        for st in range(0, len(ux), 65536):
            xs = ux[st:st + 65536]
            d = cc[None] - 2 * xs @ pc.T
            i1 = np.argmin(d, 1)
            rows = np.arange(len(d))
            d[rows, i1] = np.inf
            i2 = np.argmin(d, 1)
            two = np.stack([i1, i2], 1)
            c1, c2 = pc[i1], pc[i2]
            seg = c2 - c1
            f = np.sum((xs - c1) * seg, 1) / np.maximum(np.sum(seg * seg, 1), 1e-9)
            first[st:st + 65536], second[st:st + 65536] = two[:, 0], two[:, 1]
            fac[st:st + 65536] = np.clip(f, 0, 1) * s.dither_strength
        idx = np.where(t < fac[inv], second[inv], first[inv])
    elif mode == "Error Diffusion":
        cc = np.sum(pc ** 2, 1)

        def q(v):
            i = int(np.argmin(cc - 2 * (pc @ v)))
            return pc[i], i
        _, idx2 = D.error_diffuse(x.reshape(h, w, 3), q, s.dither_kernel, s.dither_strength, s.dither_serpentine)
        idx = idx2.reshape(-1)
    else:
        ux, inv = _unique_colors(rgb, x)
        idx = P.nearest_index(ux, pc)[inv]
    return pal[idx].reshape(h, w, 3)


def _unique_colors(rgb, x):
    """Unique 8-bit colors of rgb -> (their rows of x, inverse index)."""
    q = np.clip(np.round(rgb.reshape(-1, 3) * 255), 0, 255).astype(np.int32)
    key = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return x[first], inv.reshape(-1)


# --------------------------------------------------------------------------- main entry points


WORKING_RES_OPTIONS = ["Auto", "Source", "128", "256", "512", "1024", "2048", "4096"]


def working_size(h, w, s: Settings):
    """Size the texture is processed at. Auto: small textures are upscaled (integer factor) to at
    least 256 px so effects have room, big ones are reduced to 1024 px so editing stays live."""
    long = max(h, w)
    opt = s.working_res
    if opt == "Source":
        return h, w
    if opt == "Auto" and not (s.fx_enable or s.bake or s.pixelate or s.blur_enable):
        return h, w  # nothing resolution-dependent is on: keep the texture exactly as it is
    if opt == "Auto":
        if long < 256:
            f = 1
            while long * f < 256 and f < 16:
                f *= 2
            return h * f, w * f
        target = min(long, 1024)
    else:
        try:
            target = int(opt)
        except ValueError:
            return h, w
    if target >= long:
        f = max(1, target // long)  # integer upscale keeps source pixels crisp
        return h * f, w * f
    k = target / long
    return max(1, int(round(h * k))), max(1, int(round(w * k)))


def resize_area(img, h, w):
    """Alpha-aware area-average downscale of an (H,W,4) float image."""
    from PIL import Image
    a = img[..., 3:4]
    pre = np.concatenate([img[..., :3] * a, a], -1)
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(pre[..., c]), "F").resize((w, h), Image.BOX))
             for c in range(4)]
    out = np.stack(chans, -1).astype(np.float32)
    al = out[..., 3:4]
    out[..., :3] = np.where(al > 1e-6, out[..., :3] / np.maximum(al, 1e-6), 0)
    return np.clip(out, 0, 1)


def working_image(img, s: Settings, size=None):
    """Resize the source to the working resolution (nearest for upscale, area average for downscale).
    size=(h, w) forces a working size (per-group processing shares one size across groups)."""
    H, W = img.shape[:2]
    h, w = size if size is not None else working_size(H, W, s)
    if (h, w) == (H, W):
        out = img
    elif h >= H and h % H == 0 and w % W == 0:
        out = np.repeat(np.repeat(img, h // H, 0), w // W, 1)
    else:
        out = resize_area(img, h, w)
    if s.seamless:
        from .texmaps import make_seamless
        out = make_seamless(out, s.seamless_method, s.seamless_width)
    return out


def px_per_cell(h, w, s: Settings):
    """Working texels per final pixel (used to size edges/noise in final-pixel units)."""
    gh, gw = grid_dims(h, w, s)
    return max(w / gw, 1.0)


def is_identity(s: Settings):
    """True when no setting changes the texture: the output is then the original, byte for byte."""
    return (not s.pixelate and s.quant_mode == "None" and not s.fx_enable and not s.bake and not s.seamless
            and not s.blur_enable
            and s.brightness == 0 and s.contrast == 0 and s.saturation == 0 and s.hue_shift == 0
            and s.gamma == 1.0 and s.alpha_mode == "Keep (Pixelated)")


def needs_working_image(s: Settings):
    """Surface detail, lighting and seamless tiling work on a working-resolution copy; plain pixelation
    samples the full-resolution source directly (exact source colours, no intermediate blur)."""
    return s.fx_enable or s.bake or s.seamless or s.blur_enable


def prepare_grid(img, s: Settings, fx=None, grid_hw=None):
    """Stage 1-3: surface fx/lighting, resample, adjust. img is the working-res (H,W,4) float32 sRGB, or
    the full-res source when grid_hw (the grid computed at working res) is given.
    fx(img, px_scale) -> img applies the mesh-based surface detail / lighting bake."""
    if fx is not None and (s.bake or s.fx_enable):
        img = fx(img, px_per_cell(*img.shape[:2], s))
    gh, gw = grid_hw if grid_hw is not None else grid_dims(*img.shape[:2], s)
    if (gh, gw) != img.shape[:2]:
        g = resample(img, gh, gw, s.resample if s.pixelate else "Area Average", s.softness,
                     line_threshold=s.line_threshold)
    else:
        g = img.copy()
    g[..., :3] = adjust(g[..., :3], s)
    return g


def finish_grid(grid, s: Settings, palette=None):
    """Stage 4-5 on the pixel grid: quantize + dither + alpha. Returns new grid."""
    out = grid.copy()
    rgb = grid[..., :3]
    if s.quant_mode == "Per Channel":
        out[..., :3] = _per_channel(rgb, s)
    elif s.quant_mode in ("Lookup Table", "Generate Palette") and palette is not None and len(palette):
        out[..., :3] = _palette_map(rgb, palette, s)
    if s.alpha_mode == "Cutout (Threshold)":
        out[..., 3] = (out[..., 3] >= s.alpha_threshold).astype(np.float32)
    elif s.alpha_mode == "Force Opaque":
        out[..., 3] = 1.0
    return out


def size_output(grid, H, W, s: Settings, src_hw=None):
    """Final image size. H,W = working size. src_hw = the source texture size (for Source Size output,
    which keeps the exact original dimensions so UV-pixel-based tools like Blockbench map it unchanged)."""
    if s.output_size == SOURCE_SIZE and src_hw is not None:
        sh, sw = src_hw
        return grid if grid.shape[:2] == (sh, sw) else upscale(grid, sh, sw)
    if not s.pixelate:
        return grid
    if s.output_size == "Pixel Grid (True Res)":
        return grid
    if s.output_size == "Pixel Grid x N":
        n = max(1, int(s.output_mult))
        return np.repeat(np.repeat(grid, n, 0), n, 1)
    return upscale(grid, H, W)


def process_aux(img, role, s: Settings, grid_hw, out_hw):
    """Process a non-color channel (normal / metallicRoughness / occlusion / emissive)."""
    mode = {"normal": s.normal_mode, "metallicRoughness": s.mr_mode, "occlusion": s.occlusion_mode,
            "emissive": s.emissive_mode}.get(role, "Off")
    if mode == "Off" or not s.pixelate:
        return None
    g = resample(img, grid_hw[0], grid_hw[1], "Area Average" if role == "normal" else s.resample, s.softness,
                 normal_map=(role == "normal"))
    if mode == "Pixelate + Quantize":
        lv = max(2, int(s.aux_levels)) - 1
        g[..., :3] = np.round(g[..., :3] * lv) / lv
    return _fit(g, out_hw)


def _fit(grid, out_hw):
    if grid.shape[:2] == tuple(out_hw):
        return grid
    return upscale(grid, *out_hw)


def to_float(rgba8):
    return np.asarray(rgba8, np.float32) / 255.0


def to_uint8(f):
    return np.clip(np.round(f * 255), 0, 255).astype(np.uint8)


def count_colors(grid):
    q = to_uint8(grid)
    vis = q[..., 3] > 0
    if not vis.any():
        return 0
    c = q[vis][:, :3].astype(np.int32)
    return len(np.unique((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]))


@dataclass
class Result:
    image: np.ndarray            # uint8 RGBA final output
    grid: np.ndarray             # float RGBA pixel grid (post quantize)
    palette: object = None       # (N,3) float palette or None
    colors: int = 0
    ms: float = 0.0
    extra: dict = field(default_factory=dict)


def process_single(rgba8, s: Settings, fx=None, palette=None):
    """Convenience: full pipeline on one image without a model (used for tests)."""
    t0 = time.perf_counter()
    src = to_float(rgba8)
    if is_identity(s):
        return Result(np.array(rgba8, copy=True), src, None, count_colors(src), (time.perf_counter() - t0) * 1000)
    img = working_image(src, s)
    if s.blur_enable:
        from .blur import apply_blur
        img = apply_blur(img, s)
    H, W = img.shape[:2]
    if needs_working_image(s):
        g = prepare_grid(img, s, fx)
    else:
        g = prepare_grid(src, s, None, grid_dims(H, W, s))
    pal = palette
    if pal is None:
        if s.quant_mode == "Lookup Table":
            pal = resolve_lut(s)
        elif s.quant_mode == "Generate Palette":
            pal = generate_from_grids([g], s)
    fg = finish_grid(g, s, pal)
    out = size_output(fg, H, W, s, rgba8.shape[:2])
    return Result(to_uint8(out), fg, pal, count_colors(fg), (time.perf_counter() - t0) * 1000)
