"""Painting core (no UI): paint layers and Blockbench-style tools that work on the final pixel grid.

Every texture can have two paint layers stored at the SOURCE texture resolution, so they survive any
change of pixel size / working resolution:
  * "over"  - painted on top of the filtered result (exact pixels; dither brush patterns stay crisp)
  * "under" - painted into the texture before the filter (gets lit/pixelated/quantized like the rest)

Tools operate on grid cells (one cell = one final pixel), so a size-1 brush always paints exactly one
output pixel regardless of the source resolution.
"""
from collections import deque

import numpy as np

from .dither import pattern as dither_pattern

LAYERS = ("over", "under")
TOOLS = ("navigate", "pencil", "dither", "bucket", "eraser", "picker")
DITHER_MODES = ("Dither", "Blur", "Randomize")
FILL_MODES = ("Connected Color", "Face", "Same Color (Whole Texture)", "Whole Model")
SHAPES = ("Square", "Round")


# --------------------------------------------------------------------------- cell <-> source mapping
# A source pixel y belongs to cell (y * gh) // H (same mapping as pipeline.upscale), so painted cells
# line up exactly with the output pixels.


def cell_span(c0, c1, n_cells, size):
    """Source pixel range [p0, p1) covered by cells [c0, c1)."""
    return -(-c0 * size // n_cells), -(-c1 * size // n_cells)


def expand_cells(cell_arr, c_rect, grid_hw, src_hw):
    """Expand a per-cell array for cell rect (cy0, cy1, cx0, cx1) to source pixels.
    Returns (source rect (y0, y1, x0, x1), expanded array)."""
    cy0, cy1, cx0, cx1 = c_rect
    gh, gw = grid_hw
    H, W = src_hw
    y0, y1 = cell_span(cy0, cy1, gh, H)
    x0, x1 = cell_span(cx0, cx1, gw, W)
    rows = (np.arange(y0, y1) * gh) // H - cy0
    cols = (np.arange(x0, x1) * gw) // W - cx0
    rows = np.clip(rows, 0, cell_arr.shape[0] - 1)
    cols = np.clip(cols, 0, cell_arr.shape[1] - 1)
    return (y0, y1, x0, x1), cell_arr[rows][:, cols]


def sample_cells(img, grid_hw):
    """Color of each grid cell (sampled at cell centres) from an image of any size -> (gh, gw, C)."""
    gh, gw = grid_hw
    H, W = img.shape[:2]
    ys = np.minimum(((np.arange(gh) + 0.5) * H / gh).astype(int), H - 1)
    xs = np.minimum(((np.arange(gw) + 0.5) * W / gw).astype(int), W - 1)
    return img[ys[:, None], xs[None, :]]


# --------------------------------------------------------------------------- brushes


def brush_cells(cy, cx, size, shape, grid_hw):
    """Cell rect + boolean footprint for a brush centred on cell (cy, cx)."""
    gh, gw = grid_hw
    n = max(1, int(size))
    a = (n - 1) // 2
    cy0, cx0 = cy - a, cx - a
    cy1, cx1 = cy0 + n, cx0 + n
    yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
    if shape == "Round" and n > 2:
        c = (n - 1) / 2.0
        fp = (yy - cy0 - c) ** 2 + (xx - cx0 - c) ** 2 <= (n / 2.0) ** 2
    else:
        fp = np.ones((n, n), bool)
    # clip to grid
    oy0, ox0 = max(0, -cy0), max(0, -cx0)
    cy0c, cx0c = max(cy0, 0), max(cx0, 0)
    cy1c, cx1c = min(cy1, gh), min(cx1, gw)
    if cy1c <= cy0c or cx1c <= cx0c:
        return None, None
    fp = fp[oy0:oy0 + (cy1c - cy0c), ox0:ox0 + (cx1c - cx0c)]
    return (cy0c, cy1c, cx0c, cx1c), fp


def line_cells(c0, c1):
    """Cells on a straight line between two cells (Bresenham), so fast strokes have no gaps."""
    (y0, x0), (y1, x1) = c0, c1
    dy, dx = abs(y1 - y0), abs(x1 - x0)
    sy, sx = (1 if y1 > y0 else -1), (1 if x1 > x0 else -1)
    err = dx - dy
    out = []
    while True:
        out.append((y0, x0))
        if (y0, x0) == (y1, x1) or len(out) > 100000:
            return out
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


# --------------------------------------------------------------------------- layer store


class LayerStore:
    """Paint layers per texture (uint8 RGBA at source size)."""

    def __init__(self):
        self.layers = {}       # (src_index, name) -> uint8 (H, W, 4)
        self.version = 0       # bumps whenever an "under" layer changes (invalidates caches)

    def get(self, idx, name, hw=None, create=False):
        key = (idx, name)
        if key not in self.layers and create and hw is not None:
            self.layers[key] = np.zeros(tuple(hw) + (4,), np.uint8)
        return self.layers.get(key)

    def apply_patch(self, idx, name, y0, x0, patch, hw):
        lay = self.get(idx, name, hw, create=True)
        h, w = patch.shape[:2]
        lay[y0:y0 + h, x0:x0 + w] = patch
        if name == "under":
            self.version += 1

    def clear(self):
        self.layers.clear()
        self.version += 1


def alpha_over(base_u8, top_u8):
    """Composite uint8 RGBA top over base (straight alpha)."""
    ta = top_u8[..., 3:4].astype(np.float32) / 255.0
    if not ta.any():
        return base_u8
    ba = base_u8[..., 3:4].astype(np.float32) / 255.0
    oa = ta + ba * (1 - ta)
    rgb = (top_u8[..., :3] * ta + base_u8[..., :3] * ba * (1 - ta)) / np.maximum(oa, 1e-6)
    return np.concatenate([np.clip(rgb + 0.5, 0, 255), np.clip(oa * 255 + 0.5, 0, 255)], -1).astype(np.uint8)


def layer_at(layer, out_hw):
    """Nearest-resample a source-size layer to an output size."""
    H, W = layer.shape[:2]
    oh, ow = out_hw
    if (oh, ow) == (H, W):
        return layer
    ys = np.minimum((np.arange(oh) * H) // oh, H - 1)
    xs = np.minimum((np.arange(ow) * W) // ow, W - 1)
    return layer[ys[:, None], xs[None, :]]


# --------------------------------------------------------------------------- tool operations
# Each returns (cell rect, new cell colors uint8 (h,w,4), coverage float (h,w)) or None.
# canvas = current visible colors per cell (gh, gw, 4) uint8.


def op_pencil(cy, cx, opt, grid_hw):
    rect, fp = brush_cells(cy, cx, opt["size"], opt["shape"], grid_hw)
    if rect is None:
        return None
    col = np.array(opt["color"], np.uint8)
    h, w = fp.shape
    return rect, np.broadcast_to(col, (h, w, 4)).copy(), fp * float(opt["opacity"])


def op_dither(cy, cx, opt, grid_hw, canvas, rng):
    rect, fp = brush_cells(cy, cx, opt["size"], opt["shape"], grid_hw)
    if rect is None:
        return None
    cy0, cy1, cx0, cx1 = rect
    mode = opt.get("dither_mode", "Dither")
    region = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    if mode == "Blur":
        pad = np.pad(canvas.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
        acc = np.zeros_like(region)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                acc += pad[cy0 + dy:cy1 + dy, cx0 + dx:cx1 + dx]
        new = acc / 9.0
        new[..., 3] = np.maximum(new[..., 3], region[..., 3])
        return rect, np.clip(new + 0.5, 0, 255).astype(np.uint8), fp * float(opt["opacity"])
    if mode == "Randomize":
        amt = float(opt.get("density", 0.5)) * 60.0
        jit = rng.uniform(-amt, amt, region.shape[:2] + (1,)).astype(np.float32)
        new = region.copy()
        new[..., :3] = np.clip(region[..., :3] + jit, 0, 255)
        return rect, (new + 0.5).astype(np.uint8), fp * float(opt["opacity"])
    # ordered dither: paint the primary color where the threshold is below the density,
    # the secondary color elsewhere (or leave existing pixels when 'two color' is off)
    pat = dither_pattern(opt.get("pattern", "Bayer 4x4"))
    ph, pw = pat.shape
    yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
    thr = pat[yy % ph, xx % pw]
    on = thr < float(opt.get("density", 0.5))
    prim = np.array(opt["color"], np.uint8)
    sec = np.array(opt.get("color2", (0, 0, 0, 255)), np.uint8)
    new = np.where(on[..., None], prim, sec).astype(np.uint8)
    cov = fp * float(opt["opacity"])
    if not opt.get("two_color", False):
        cov = cov * on
    return rect, new, cov


def flood_region(canvas, cy, cx, tol):
    """Connected cells of similar color (4-neighbour)."""
    gh, gw = canvas.shape[:2]
    c = canvas.astype(np.int16)
    seed = c[cy, cx]
    similar = np.all(np.abs(c - seed) <= tol, -1)
    out = np.zeros((gh, gw), bool)
    q = deque([(cy, cx)])
    out[cy, cx] = True
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < gh and 0 <= nx < gw and not out[ny, nx] and similar[ny, nx]:
                out[ny, nx] = True
                q.append((ny, nx))
    return out


def op_bucket(cy, cx, opt, grid_hw, canvas, face_map=None, covered=None):
    """face_map: (gh,gw) int face id per cell (-1 = none); covered: (gh,gw) bool cells used by the model."""
    gh, gw = grid_hw
    mode = opt.get("fill_mode", "Connected Color")
    tol = int(float(opt.get("tolerance", 0.0)) * 255)
    if mode == "Face" and face_map is not None and face_map[cy, cx] >= 0:
        m = face_map == face_map[cy, cx]
    elif mode == "Whole Model":
        m = covered if covered is not None else np.ones((gh, gw), bool)
    elif mode == "Same Color (Whole Texture)":
        m = np.all(np.abs(canvas.astype(np.int16) - canvas[cy, cx].astype(np.int16)) <= tol, -1)
    else:
        m = flood_region(canvas, cy, cx, tol)
    ys, xs = np.nonzero(m)
    if not len(ys):
        return None
    rect = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    sub = m[rect[0]:rect[1], rect[2]:rect[3]]
    col = np.array(opt["color"], np.uint8)
    new = np.broadcast_to(col, sub.shape + (4,)).copy()
    if opt.get("bucket_dither", False):  # fill with the dither brush pattern instead of a flat color
        pat = dither_pattern(opt.get("pattern", "Bayer 4x4"))
        yy, xx = np.mgrid[rect[0]:rect[1], rect[2]:rect[3]]
        on = pat[yy % pat.shape[0], xx % pat.shape[1]] < float(opt.get("density", 0.5))
        sec = np.array(opt.get("color2", (0, 0, 0, 255)), np.uint8)
        new = np.where(on[..., None], col, sec).astype(np.uint8)
        if not opt.get("two_color", False):
            sub = sub & on
    return rect, new, sub * float(opt["opacity"])


def write_cells(store: LayerStore, idx, layer, rect, colors, cover, grid_hw, src_hw, erase=False):
    """Blend cell colors into a source-size layer. Returns (source rect, before patch, after patch)."""
    (y0, y1, x0, x1), col_px = expand_cells(colors, rect, grid_hw, src_hw)
    _, cov_px = expand_cells(cover.astype(np.float32), rect, grid_hw, src_hw)
    if y1 <= y0 or x1 <= x0:
        return None
    lay = store.get(idx, layer, src_hw, create=True)
    before = lay[y0:y1, x0:x1].copy()
    a = cov_px[..., None]
    cur = before.astype(np.float32)
    if erase:
        new = cur.copy()
        new[..., 3] = cur[..., 3] * (1 - cov_px)
    else:
        src = col_px.astype(np.float32)
        sa = src[..., 3:4] / 255.0 * a
        da = cur[..., 3:4] / 255.0
        oa = sa + da * (1 - sa)
        rgb = (src[..., :3] * sa + cur[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6)
        new = np.concatenate([rgb, oa * 255], -1)
    after = np.clip(new + 0.5, 0, 255).astype(np.uint8)
    lay[y0:y1, x0:x1] = after
    if layer == "under":
        store.version += 1
    return (y0, y1, x0, x1), before, after
