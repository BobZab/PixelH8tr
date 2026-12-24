"""Procedural surface detail + lighting baked in UV space from the mesh.

Gives flat-color (Blockbench style) textures the tonal variation that pixel-art quantize/dither
needs: edge highlights and wear, cavity dirt, world-space grunge noise, scratches, raytraced
ambient occlusion, cast shadows, point/directional light gradients and specular highlights.
"""
import math

import numpy as np

from .color import rgb_to_hsv, hsv_to_rgb


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


# =========================================================================== geometry buffers


class Geometry:
    """All triangles of the model in world space (used for ray casting) + per-image UV rasters."""

    def __init__(self, meshes):
        tris, uvs, img, nrms = [], [], [], []
        for m in meshes:
            t = m["idx"].reshape(-1, 3)
            tris.append(m["pos"][t])
            uvs.append(m["uv"][t])
            nrms.append(m["nrm"][t])
            img += [m["image"]] * len(t)
        if tris:
            self.tri = np.concatenate(tris).astype(np.float32)      # (T,3,3)
            self.tri_uv = np.concatenate(uvs).astype(np.float32)    # (T,3,2)
            self.tri_n = np.concatenate(nrms).astype(np.float32)    # (T,3,3) vertex normals
        else:
            self.tri = np.zeros((0, 3, 3), np.float32)
            self.tri_uv = np.zeros((0, 3, 2), np.float32)
            self.tri_n = np.zeros((0, 3, 3), np.float32)
        self.tri_img = np.array(img, dtype=object)
        if len(self.tri):
            p = self.tri.reshape(-1, 3)
            self.lo, self.hi = p.min(0), p.max(0)
        else:
            self.lo = self.hi = np.zeros(3, np.float32)
        self.center = (self.lo + self.hi) / 2
        self.radius = float(max(np.linalg.norm(self.hi - self.lo) / 2, 1e-4))
        fn = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        self.area2 = np.linalg.norm(fn, axis=1)
        self.face_n = fn / np.maximum(self.area2, 1e-12)[:, None]
        # trust the authored vertex normals for orientation (robust to flipped winding)
        flip = np.sum(self.face_n * self.tri_n.sum(1), 1) < 0
        self.face_n[flip] *= -1
        self._groups = None

    # ------------------------------------------------------------------ face groups / sharp edges
    def groups(self):
        """Connected sets of coplanar, UV-contiguous triangles ('faces'), and their sharp edges.
        Returns (group id per tri, list of edges per group: (uvA, uvB, convex_sign))."""
        if self._groups is not None:
            return self._groups
        T = len(self.tri)
        parent = list(range(T))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        q = lambda v: tuple(np.round(v / self.radius * 1e4).astype(np.int64))  # noqa: E731
        quv = lambda v: tuple(np.round(v * 1e5).astype(np.int64))  # noqa: E731
        edge_map = {}
        tri_edges = []
        for t in range(T):
            es = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                ka, kb = q(self.tri[t, a]), q(self.tri[t, b])
                key = (ka, kb) if ka <= kb else (kb, ka)
                edge_map.setdefault(key, []).append((t, a, b))
                es.append(key)
            tri_edges.append(es)
        # union coplanar & uv-contiguous neighbours
        for key, users in edge_map.items():
            for i in range(len(users)):
                for j in range(i + 1, len(users)):
                    t1, a1, b1 = users[i]
                    t2, a2, b2 = users[j]
                    if self.tri_img[t1] != self.tri_img[t2]:
                        continue
                    if np.dot(self.face_n[t1], self.face_n[t2]) < 0.999:
                        continue
                    uv1 = {quv(self.tri_uv[t1, a1]), quv(self.tri_uv[t1, b1])}
                    uv2 = {quv(self.tri_uv[t2, a2]), quv(self.tri_uv[t2, b2])}
                    if uv1 == uv2:
                        parent[find(t1)] = find(t2)
        gid = np.array([find(t) for t in range(T)], np.int64)
        _, gid = np.unique(gid, return_inverse=True)
        edges = [[] for _ in range(gid.max() + 1 if T else 0)]
        for key, users in edge_map.items():
            for (t, a, b) in users:
                soft = any(gid[o] == gid[t] and o != t for (o, _, _) in users)
                if soft:
                    continue
                # convexity: other faces sharing this edge lie behind our plane -> convex
                sign = 1.0
                others = [o for (o, _, _) in users if o != t]
                if others:
                    o = others[0]
                    third = self.tri[o].mean(0)
                    d = np.dot(third - self.tri[t, a], self.face_n[t])
                    sign = 1.0 if d < 0 else -1.0
                edges[gid[t]].append((self.tri_uv[t, a], self.tri_uv[t, b], sign))
        self._groups = (gid, edges)
        return self._groups


class UVRaster:
    """Per-texel world position, normal, face-normal, triangle id and coverage for one image."""

    def __init__(self, geo: Geometry, image_index, H, W, dilate=2):
        self.H, self.W = H, W
        self.pos = np.zeros((H, W, 3), np.float32)
        self.nrm = np.zeros((H, W, 3), np.float32)
        self.tid = np.full((H, W), -1, np.int64)
        sel = np.nonzero(geo.tri_img == image_index)[0]
        scale = np.array([W, H], np.float32)
        for t in sel:
            p = geo.tri_uv[t] * scale
            x0, y0 = np.floor(p.min(0)).astype(int)
            x1, y1 = np.ceil(p.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 <= x0 or y1 <= y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            (ax, ay), (bx, by), (cx, cy) = p
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-12:
                continue
            w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
            w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue
            w = np.stack([w0, w1, w2], -1)[inside]
            self.pos[y0:y1, x0:x1][inside] = w @ geo.tri[t]
            n = w @ geo.tri_n[t]
            self.nrm[y0:y1, x0:x1][inside] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            self.tid[y0:y1, x0:x1][inside] = t
        self.mask = self.tid >= 0
        self.core = self.mask.copy()
        self._dilate(dilate)
        # world size of one texel (median over used triangles), for pixel-sized noise
        if len(sel):
            a = geo.tri_uv[sel, 1] - geo.tri_uv[sel, 0]
            b = geo.tri_uv[sel, 2] - geo.tri_uv[sel, 0]
            uv_area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
            uv_area *= W * H
            ok = uv_area > 1e-9
            self.texel_world = float(np.median(np.sqrt(geo.area2[sel][ok] / uv_area[ok]))) if ok.any() else geo.radius / 64
        else:
            self.texel_world = geo.radius / 64

    def _dilate(self, n):
        """Grow coverage into UV gutters so pixel blocks straddling island borders get sensible values."""
        for _ in range(n):
            m = self.mask
            grow = np.zeros_like(m)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                src = np.roll(np.roll(m, dy, 0), dx, 1)
                take = src & ~m & ~grow
                if not take.any():
                    continue
                for arr in (self.pos, self.nrm, self.tid):
                    sh = np.roll(np.roll(arr, dy, 0), dx, 1)
                    arr[take] = sh[take]
                grow |= take
            self.mask = m | grow


# =========================================================================== UV padding


def uv_labels(geo: Geometry, image_index, H, W, tri_label=None):
    """(H,W) int32: per texel, the label of the triangle (of this image) whose UV area contains the texel
    centre (tri_label[t], or 0 when no labels are given); -1 where no triangle covers the texel."""
    lab = np.full((H, W), -1, np.int32)
    sel = np.nonzero(geo.tri_img == image_index)[0]
    scale = np.array([W, H], np.float32)
    for t in sel:
        p = geo.tri_uv[t] * scale
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        lab[y0:y1, x0:x1][inside] = 0 if tri_label is None else int(tri_label[t])
    return lab


def uv_coverage(geo: Geometry, image_index, H, W):
    """(H,W) bool: texels whose centre lies inside a triangle that uses this image."""
    return uv_labels(geo, image_index, H, W) >= 0


_OFFS8 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def _frontier(known):
    """Unknown texels with at least one known 8-neighbour -> (ys, xs)."""
    grow = np.zeros_like(known)
    grow[1:] |= known[:-1]
    grow[:-1] |= known[1:]
    grow[:, 1:] |= known[:, :-1]
    grow[:, :-1] |= known[:, 1:]
    grow[1:, 1:] |= known[:-1, :-1]
    grow[1:, :-1] |= known[:-1, 1:]
    grow[:-1, 1:] |= known[1:, :-1]
    grow[:-1, :-1] |= known[1:, 1:]
    return np.nonzero(grow & ~known)


def _neighbours(ys, xs, H, W, dy, dx):
    ny, nx = ys + dy, xs + dx
    ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
    return np.where(ok, ny, 0), np.where(ok, nx, 0), ok


def fill_labels(lab, margin):
    """Grow labels (>= 0) into unlabelled cells (-1), up to `margin` cells, taking a neighbour's label."""
    lab = lab.copy()
    H, W = lab.shape
    for _ in range(int(margin)):
        ys, xs = _frontier(lab >= 0)
        if not len(ys):
            break
        best = np.full(len(ys), -1, np.int32)
        for dy, dx in _OFFS8:
            ny, nx, ok = _neighbours(ys, xs, H, W, dy, dx)
            v = lab[ny, nx]
            take = ok & (best < 0) & (v >= 0)
            best[take] = v[take]
        lab[ys, xs] = best
    return lab


def pad_islands(img, mask, margin):
    """UV padding: fill texels outside the UV islands (mask False), up to `margin` texels away, with the
    average of their already-filled neighbours, so the islands' own colours extend into the gutters.
    Pixel blocks straddling an island border then never pick up leftover template colours, transparent
    gutter or un-lit texels (which show as coloured / light lines along face edges on the model)."""
    if mask is None or not mask.any() or mask.all() or margin <= 0:
        return img
    out = img.copy()
    known = mask.copy()
    H, W = known.shape
    for _ in range(int(margin)):
        ys, xs = _frontier(known)
        if not len(ys):
            break
        acc = np.zeros((len(ys), out.shape[2]), out.dtype)
        cnt = np.zeros(len(ys), np.float32)
        for dy, dx in _OFFS8:
            ny, nx, ok = _neighbours(ys, xs, H, W, dy, dx)
            k = ok & known[ny, nx]
            acc += out[ny, nx] * k[:, None]
            cnt += k
        out[ys, xs] = acc / np.maximum(cnt, 1)[:, None]
        known[ys, xs] = True
    return out


def pad_margin(px_scale):
    """Gutter width (texels) that covers any pixel block / resample footprint straddling an island edge."""
    return int(min(64, math.ceil(max(px_scale, 1.0) * 1.5) + 2))


# =========================================================================== plain images (no model)
# A flat texture is treated as a wall facing the viewer (+Z, image "up" = +Y). Its own brightness acts as
# a height field, so lighting, AO and edge effects follow the shapes painted in the picture.


class ImageGeo:
    is_image = True

    def __init__(self, H, W):
        self.radius = max(H, W) / 2.0
        self.lo = np.array([0, 0, -1], np.float32)
        self.hi = np.array([W, H, 1], np.float32)
        self.center = np.array([W / 2.0, H / 2.0, 0], np.float32)


class ImageRaster:
    """UVRaster stand-in for a plain image: per-pixel position on the plane, normals from brightness."""
    is_image = True

    def __init__(self, img, wrap=False, relief=2.0):
        from .texmaps import height_map, normal_from_height
        H, W = img.shape[:2]
        self.H, self.W = H, W
        self.height = height_map(img, "Luminance", 0.0, 1.0, False, wrap)
        n = normal_from_height(self.height, relief, "Sobel", False, False, wrap) * 2 - 1  # tangent space
        self.nrm = np.ascontiguousarray(n.astype(np.float32))  # x right, y up, z towards viewer
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        self.pos = np.stack([xs + 0.5, H - ys - 0.5, self.height * 4.0], -1).astype(np.float32)
        self.mask = np.ones((H, W), bool)
        self.core = self.mask
        self.tid = np.zeros((H, W), np.int64)
        self.texel_world = 1.0
        self.wrap = wrap
        self.img = img


def image_edges(r: ImageRaster, max_width=24):
    """Distance (px) to the nearest colour boundary, and which side of it each pixel is on
    (+1 = brighter side, treated as a raised/convex edge; -1 = darker side, treated as a recess)."""
    from .texmaps import gaussian_blur
    rgb = r.img[..., :3]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    dx = np.abs(np.diff(rgb, axis=1)).max(-1) > 0.06
    dy = np.abs(np.diff(rgb, axis=0)).max(-1) > 0.06
    edge = np.zeros((r.H, r.W), bool)
    edge[:, :-1] |= dx
    edge[:, 1:] |= dx
    edge[:-1, :] |= dy
    edge[1:, :] |= dy
    dist = np.where(edge, 0.0, 1e6).astype(np.float32)
    cur = edge.copy()
    for k in range(1, max_width + 1):  # grow outward one pixel per step (chessboard distance)
        grow = cur.copy()
        grow[1:] |= cur[:-1]
        grow[:-1] |= cur[1:]
        grow[:, 1:] |= cur[:, :-1]
        grow[:, :-1] |= cur[:, 1:]
        new = grow & ~cur
        if not new.any():
            break
        dist[new] = k
        cur = grow
    local = gaussian_blur(lum, 2.0, r.wrap)
    sign = np.where(lum >= local, 1.0, -1.0).astype(np.float32)
    return dist, sign


def image_ao(r: ImageRaster, distance):
    from .texmaps import ao_from_height
    radius = max(1.0, distance * 0.08 * max(r.H, r.W))
    return ao_from_height(r.height, 1.5, radius, r.wrap).astype(np.float32)


# =========================================================================== ray casting


def _mt_any(o, d, maxt, v0, e1, e2):
    """Moller-Trumbore any-hit for rays (r,3) against triangles (T,3); component-wise for speed."""
    dx, dy, dz = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    e1x, e1y, e1z = e1[None, :, 0], e1[None, :, 1], e1[None, :, 2]
    e2x, e2y, e2z = e2[None, :, 0], e2[None, :, 1], e2[None, :, 2]
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    ok = np.abs(det) > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(ok, det, 1.0)
    tx = o[:, 0:1] - v0[None, :, 0]
    ty = o[:, 1:2] - v0[None, :, 1]
    tz = o[:, 2:3] - v0[None, :, 2]
    u = (tx * px + ty * py + tz * pz) * inv
    ok &= (u >= 0) & (u <= 1)
    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv
    ok &= (v >= 0) & (u + v <= 1)
    t = (e2x * qx + e2y * qy + e2z * qz) * inv
    ok &= (t > 1e-5) & (t < maxt[:, None])
    return ok.any(1)


def _ray_hits(orig, dirs, tri, max_t, chunk_pairs=2_000_000):
    """Any-hit test with spatial culling. orig/dirs (R,3); tri (T,3,3); max_t scalar or (R,).
    Rays are grouped (by origin cell, or across the light direction when rays are parallel) and each
    group is only tested against triangles whose bounding boxes touch the group's swept bounding box."""
    R, T = len(orig), len(tri)
    hit = np.zeros(R, bool)
    if T == 0 or R == 0:
        return hit
    orig = orig.astype(np.float32)
    dirs = dirs.astype(np.float32)
    lo_s, hi_s = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    diag = float(np.linalg.norm(hi_s - lo_s)) + 1e-6
    max_t = np.minimum(np.broadcast_to(np.asarray(max_t, np.float32), (R,)), diag * 1.01).astype(np.float32)
    v0 = tri[:, 0]
    e1 = tri[:, 1] - v0
    e2 = tri[:, 2] - v0
    tlo, thi = tri.min(1), tri.max(1)

    mean_d = dirs.mean(0)
    if np.linalg.norm(mean_d) > 0.97:  # near-parallel rays (directional light): bin across the direction
        m = mean_d / np.linalg.norm(mean_d)
        a = np.cross(m, [0, 1, 0] if abs(m[1]) < 0.9 else [1, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(m, a)
        coords = np.stack([orig @ a, orig @ b], 1)
        cell = diag / 32
    else:
        coords = orig
        cell = max(float(np.median(max_t)), diag / 32)
    key = np.floor((coords - coords.min(0)) / cell).astype(np.int64)
    key = np.ravel_multi_index(key.T, key.max(0) + 1) if key.shape[1] else np.zeros(R, np.int64)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    for grp in np.split(order, bounds):
        o, d, mt = orig[grp], dirs[grp], max_t[grp]
        ends = o + d * mt[:, None]
        blo = np.minimum(o.min(0), ends.min(0)) - 1e-5
        bhi = np.maximum(o.max(0), ends.max(0)) + 1e-5
        sel = np.flatnonzero(np.all(thi >= blo, 1) & np.all(tlo <= bhi, 1))
        if not len(sel):
            continue
        sv0, se1, se2 = v0[sel], e1[sel], e2[sel]
        step = max(1, chunk_pairs // len(sel))
        for st in range(0, len(grp), step):
            hit[grp[st:st + step]] = _mt_any(o[st:st + step], d[st:st + step], mt[st:st + step], sv0, se1, se2)
    return hit


def _sample_points(r: UVRaster, max_points):
    """Pick a regular subset of covered texels (for expensive ray casts) -> (ys, xs, stride)."""
    n = int(r.mask.sum())
    stride = max(1, int(math.ceil(math.sqrt(n / max_points)))) if n > max_points else 1
    sub = np.zeros_like(r.mask)
    sub[stride // 2::stride, stride // 2::stride] = True
    ys, xs = np.nonzero(sub & r.mask)
    return ys, xs, stride


def _spread(r: UVRaster, ys, xs, vals, stride):
    """Scatter values computed on a strided subset back to every covered texel (nearest sample)."""
    out = np.ones((r.H, r.W), np.float32)
    if stride == 1:
        out[ys, xs] = vals
        return out
    ch, cw = -(-r.H // stride), -(-r.W // stride)
    C = np.full((ch, cw), np.nan, np.float32)
    C[ys // stride, xs // stride] = vals
    for _ in range(6):  # fill coarse holes from neighbours
        holes = np.isnan(C)
        if not holes.any():
            break
        acc = np.zeros_like(C)
        cnt = np.zeros_like(C)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sh = np.roll(np.roll(C, dy, 0), dx, 1)
            ok = ~np.isnan(sh)
            acc[ok] += sh[ok]
            cnt[ok] += 1
        fill = holes & (cnt > 0)
        C[fill] = acc[fill] / cnt[fill]
    C = np.nan_to_num(C, nan=1.0)
    full = C[(np.arange(r.H) // stride)[:, None], (np.arange(r.W) // stride)[None, :]]
    out[r.mask] = full[r.mask]
    return out


def _hemisphere_dirs(n, k, rng):
    """k cosine-weighted directions around each normal n (N,3) -> (N,k,3)."""
    N = len(n)
    u1 = rng.random((N, k)).astype(np.float32)
    u2 = rng.random((N, k)).astype(np.float32)
    r = np.sqrt(u1)
    phi = 2 * np.pi * u2
    local = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1 - u1, 0))], -1)
    a = np.where(np.abs(n[:, 0:1]) > 0.9, np.array([[0, 1, 0]], np.float32), np.array([[1, 0, 0]], np.float32))
    t = np.cross(n, a)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)
    b = np.cross(n, t)
    return local[..., 0:1] * t[:, None] + local[..., 1:2] * b[:, None] + local[..., 2:3] * n[:, None]


def ambient_occlusion(geo: Geometry, r: UVRaster, distance=0.25, samples=12, max_points=6000, seed=0):
    """Fraction of unoccluded hemisphere per texel (1 = open, 0 = fully occluded)."""
    if getattr(geo, "is_image", False):
        return image_ao(r, distance)
    ys, xs, stride = _sample_points(r, max_points)
    if len(ys) == 0:
        return np.ones((r.H, r.W), np.float32)
    rng = np.random.default_rng(seed)
    n = r.nrm[ys, xs]
    p = r.pos[ys, xs] + n * geo.radius * 1e-3
    dirs = _hemisphere_dirs(n, samples, rng)
    orig = np.repeat(p, samples, 0)
    hit = _ray_hits(orig, dirs.reshape(-1, 3), geo.tri, distance * geo.radius)
    ao = 1 - hit.reshape(-1, samples).mean(1)
    return _spread(r, ys, xs, ao.astype(np.float32), stride)


def cast_shadow(geo: Geometry, r: UVRaster, light_vec_fn, softness=0.05, samples=4, max_points=12000, seed=1):
    """1 = lit, 0 = shadowed. light_vec_fn(points) -> (unit dirs to light, distances)."""
    if getattr(geo, "is_image", False):  # a flat picture casts no shadows onto itself
        return np.ones((r.H, r.W), np.float32)
    ys, xs, stride = _sample_points(r, max_points)
    if len(ys) == 0:
        return np.ones((r.H, r.W), np.float32)
    rng = np.random.default_rng(seed)
    n = r.nrm[ys, xs]
    p = r.pos[ys, xs] + n * geo.radius * 1e-3
    L, dist = light_vec_fn(p)
    k = max(1, samples)
    jit = rng.normal(size=(len(p), k, 3)).astype(np.float32) * softness if k > 1 else np.zeros((len(p), 1, 3), np.float32)
    d = L[:, None] + jit
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    hit = _ray_hits(np.repeat(p, k, 0), d.reshape(-1, 3), geo.tri, np.repeat(dist, k))
    lit = 1 - hit.reshape(-1, k).mean(1)
    return _spread(r, ys, xs, lit.astype(np.float32), stride)


# =========================================================================== edges


def edge_distance(geo: Geometry, r: UVRaster):
    """Distance in texels from every texel to the nearest sharp edge of its face, and that edge's
    convexity (+1 convex / outer edge, -1 concave / inner corner)."""
    if getattr(geo, "is_image", False):
        return image_edges(r)
    gid, edges = geo.groups()
    dist = np.full((r.H, r.W), 1e6, np.float32)
    sign = np.ones((r.H, r.W), np.float32)
    if not r.mask.any():
        return dist, sign
    tg = np.where(r.mask, gid[np.maximum(r.tid, 0)], -1)
    scale = np.array([r.W, r.H], np.float32)
    flat = tg.ravel()
    pix = np.flatnonzero(flat >= 0)
    order = pix[np.argsort(flat[pix], kind="stable")]
    gs = flat[order]
    cuts = np.flatnonzero(np.diff(gs)) + 1
    for chunk in np.split(order, cuts):
        g = flat[chunk[0]]
        e = edges[g]
        if not e:
            continue
        ys, xs = np.divmod(chunk, r.W)
        P = np.stack([xs + 0.5, ys + 0.5], -1).astype(np.float32)
        A = np.array([a for a, _, _ in e], np.float32) * scale
        B = np.array([b for _, b, _ in e], np.float32) * scale
        S = np.array([s for _, _, s in e], np.float32)
        AB = B - A
        L2 = np.maximum(np.sum(AB * AB, 1), 1e-9)
        t = np.clip(np.einsum("pk,ek->pe", P, AB) - np.sum(A * AB, 1)[None], 0, None) / L2[None]
        t = np.clip(t, 0, 1)
        C = A[None] + t[..., None] * AB[None]
        d = np.linalg.norm(P[:, None] - C, axis=-1)
        k = np.argmin(d, 1)
        dist[ys, xs] = d[np.arange(len(P)), k]
        sign[ys, xs] = S[k]
    return dist, sign


# =========================================================================== noise


def _hash3(ix, iy, iz, seed):
    """Fast 32-bit integer hash of lattice coordinates -> float32 in [0,1]."""
    with np.errstate(over="ignore"):
        h = (ix * np.uint32(0x8DA6B343)) ^ (iy * np.uint32(0xD8163841)) ^ (iz * np.uint32(0xCB1AB31F))
        h = h + np.uint32((seed * 0x9E3779B9) & 0xFFFFFFFF)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x2C1B3C6D)
        h ^= h >> np.uint32(12)
    return (h >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777215.0)


def value_noise3(p, seed=0):
    """Smooth 3D value noise in [0,1] for points p (...,3)."""
    p = np.asarray(p, np.float32)
    f = np.floor(p)
    t = p - f
    t = t * t * (3 - 2 * t)
    i = f.astype(np.int64).astype(np.uint32)  # wraps negatives consistently
    x0, y0, z0 = i[..., 0], i[..., 1], i[..., 2]
    x1, y1, z1 = x0 + np.uint32(1), y0 + np.uint32(1), z0 + np.uint32(1)
    tx, ty, tz = t[..., 0], t[..., 1], t[..., 2]
    def lerp(a, b, w):
        return a + (b - a) * w
    c00 = lerp(_hash3(x0, y0, z0, seed), _hash3(x1, y0, z0, seed), tx)
    c10 = lerp(_hash3(x0, y1, z0, seed), _hash3(x1, y1, z0, seed), tx)
    c01 = lerp(_hash3(x0, y0, z1, seed), _hash3(x1, y0, z1, seed), tx)
    c11 = lerp(_hash3(x0, y1, z1, seed), _hash3(x1, y1, z1, seed), tx)
    return lerp(lerp(c00, c10, ty), lerp(c01, c11, ty), tz)


def fbm3(p, octaves=4, seed=0):
    total, amp, norm = 0, 1.0, 0
    for o in range(octaves):
        total = total + amp * value_noise3(p * (2 ** o) + o * 17.13, seed + o)
        norm += amp
        amp *= 0.5
    return total / norm


def scratches(r: UVRaster, count, length_px, seed):
    """Random thin straight scratches in UV space (bool mask)."""
    m = np.zeros((r.H, r.W), np.float32)
    if count <= 0:
        return m
    rng = np.random.default_rng(seed + 99)
    ys, xs = np.nonzero(r.core)
    if not len(ys):
        return m
    pick = rng.integers(0, len(ys), int(count))
    for i in pick:
        ang = rng.random() * np.pi
        L = length_px * (0.4 + rng.random())
        n = int(max(2, L * 2))
        tt = np.linspace(-0.5, 0.5, n) * L
        px = np.clip((xs[i] + np.cos(ang) * tt).astype(int), 0, r.W - 1)
        py = np.clip((ys[i] + np.sin(ang) * tt).astype(int), 0, r.H - 1)
        same = r.tid[py, px] == r.tid[ys[i], xs[i]]  # keep scratches on one face
        m[py[same], px[same]] = np.maximum(m[py[same], px[same]], rng.uniform(0.5, 1.0))
    return m


# =========================================================================== main bake


def bake(img, geo: Geometry, r: UVRaster, s, cache: dict, px_scale=1.0):
    """Apply surface detail + lighting to img (H,W,4 float). px_scale = working texels per final pixel."""
    out = img.copy()
    m = r.mask
    if not m.any():
        return out
    rgb = img[..., :3].copy()
    seed = int(s.fx_seed)
    rad = geo.radius

    # ---------------- surface detail (modifies albedo)
    if s.fx_enable:
        key = ("edges", r.H, r.W)
        if key not in cache:
            cache[key] = edge_distance(geo, r)
        dist, sign = cache[key]
        width = max(s.edge_width * px_scale, 0.5)
        edge = np.clip(1 - dist / width, 0, 1)
        convex = edge * (sign > 0)
        concave = edge * (sign < 0)

        noise_scale_world = max(s.noise_scale * px_scale * r.texel_world, 1e-6)
        nkey = ("noise", r.H, r.W, round(noise_scale_world, 9), seed)
        if nkey not in cache:
            # one noise value per final pixel is enough: evaluate on a px_scale-strided grid, then expand
            k = max(1, int(round(px_scale)))
            sub = m[::k, ::k]
            P = r.pos[::k, ::k][sub] / noise_scale_world
            a1 = np.full(sub.shape, 0.5, np.float32)
            a2 = np.full(sub.shape, 0.5, np.float32)
            a1[sub] = fbm3(P, 4, seed)
            a2[sub] = fbm3(P * 0.37 + 5.1, 3, seed + 7)
            if k > 1:
                ys = np.minimum(np.arange(m.shape[0]) // k, sub.shape[0] - 1)
                xs = np.minimum(np.arange(m.shape[1]) // k, sub.shape[1] - 1)
                a1, a2 = a1[ys[:, None], xs[None, :]], a2[ys[:, None], xs[None, :]]
            cache[nkey] = (a1, a2)
        n1, n2 = cache[nkey]

        if s.color_variation > 0:
            hsv = rgb_to_hsv(rgb)
            v = (n2 - 0.5) * 2 * s.color_variation
            hsv[..., 0] = (hsv[..., 0] + v * 0.06) % 1.0
            hsv[..., 1] = np.clip(hsv[..., 1] * (1 + v * 0.5), 0, 1)
            rgb = hsv_to_rgb(hsv)
        if s.noise_amount > 0:
            rgb = rgb * (1 + (n1[..., None] - 0.5) * 2 * s.noise_amount)
        if s.edge_wear > 0:
            # wear eats in from convex edges; breakup modulates it with noise so it chips irregularly
            b = s.wear_breakup
            field = convex * ((1 - b) + b * n1 * 1.6)
            wear = np.clip((field - (1 - s.edge_wear)) / 0.08, 0, 1)
            rgb = rgb * (1 - wear[..., None]) + hex_rgb(s.wear_color) * wear[..., None]
        if s.scratch_amount > 0:
            sk = ("scratch", r.H, r.W, seed, round(s.scratch_amount, 3), round(px_scale, 3))
            if sk not in cache:
                area = r.core.sum() / max(px_scale * px_scale, 1)
                cache[sk] = scratches(r, int(area / 400 * s.scratch_amount * 10), 6 * px_scale, seed)
            sc = cache[sk]
            rgb = rgb + sc[..., None] * 0.35 * (hex_rgb(s.wear_color) - rgb) + sc[..., None] * 0.1
        if s.edge_highlight != 0:
            rgb = rgb + convex[..., None] * s.edge_highlight * (1 - rgb if s.edge_highlight > 0 else rgb)
        dirt = np.zeros(m.shape, np.float32)
        if s.dirt_amount > 0:
            dirt += concave * 0.9
            ak = ("ao", r.H, r.W, round(s.ao_distance, 3), int(s.ao_samples))
            if ak not in cache:
                cache[ak] = ambient_occlusion(geo, r, s.ao_distance, int(s.ao_samples))
            dirt += (1 - cache[ak]) * 1.2  # grime collects in occluded areas
            h = (r.pos[..., 1] - geo.lo[1]) / max(geo.hi[1] - geo.lo[1], 1e-6)
            dirt += np.clip(1 - h / 0.35, 0, 1) * 0.6 * s.dirt_height
            dirt = np.clip(dirt * (0.6 + 0.8 * n2), 0, 1) * s.dirt_amount
            rgb = rgb * (1 - dirt[..., None]) + hex_rgb(s.dirt_color) * dirt[..., None]
        rgb = np.clip(rgb, 0, 1)

    # ---------------- lighting
    if s.bake:
        nrm = r.nrm
        az, el = math.radians(s.light_azimuth), math.radians(s.light_elevation)
        ldir = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], np.float32)
        if s.light_type == "Point":
            lpos = geo.center + ldir * rad * max(s.light_distance, 0.2)

            def light_vec(p):
                v = lpos - p
                d = np.linalg.norm(v, axis=-1)
                return v / np.maximum(d, 1e-8)[..., None], d
            L, Ld = light_vec(r.pos)
            atten = 1.0 / (1.0 + (Ld / (rad * max(s.light_distance, 0.2))) ** 2 * s.light_falloff * 2)
            atten = atten / (1.0 / (1.0 + s.light_falloff * 2))  # normalise so the nearest ~1
        else:
            def light_vec(p):
                return np.broadcast_to(ldir, p.shape).copy(), np.full(len(p), rad * 10, np.float32)
            L = np.broadcast_to(ldir, nrm.shape)
            atten = np.ones(m.shape, np.float32)
        ndl = np.clip(np.sum(nrm * L, -1), 0, 1)
        if s.shadow_amount > 0:
            sk = ("shadow", r.H, r.W, s.light_type, round(s.light_azimuth, 2), round(s.light_elevation, 2),
                  round(s.light_distance, 3), round(s.shadow_softness, 3))
            if sk not in cache:
                cache[sk] = cast_shadow(geo, r, light_vec, s.shadow_softness, 4 if s.shadow_softness > 0 else 1)
            ndl = ndl * (1 - s.shadow_amount * (1 - cache[sk]))
        d = ndl * atten
        if s.light_bands > 0:
            d = np.ceil(np.clip(d, 0, 1) * s.light_bands - 0.25) / s.light_bands
            d = np.clip(d, 0, 1)
        sky, ground = hex_rgb(s.ambient_color), hex_rgb(s.ground_color)
        hemi = (nrm[..., 1:2] * 0.5 + 0.5)
        amb = (ground * (1 - hemi) + sky * hemi) * s.ambient
        if s.ao_amount > 0:
            ak = ("ao", r.H, r.W, round(s.ao_distance, 3), int(s.ao_samples))
            if ak not in cache:
                cache[ak] = ambient_occlusion(geo, r, s.ao_distance, int(s.ao_samples))
            aof = 1 - s.ao_amount * (1 - cache[ak])
            amb = amb * aof[..., None]
        else:
            aof = np.ones(m.shape, np.float32)
        lc = hex_rgb(s.light_color) * s.light_intensity
        lit = rgb * (amb + lc * d[..., None])
        if s.shadow_tint_amount > 0:
            t = ((1 - d) * s.shadow_tint_amount)[..., None]
            lit = lit * (1 - t) + (lit * sky * 2) * t
        if s.height_gradient != 0:
            h = (r.pos[..., 1] - geo.lo[1]) / max(geo.hi[1] - geo.lo[1], 1e-6)
            lit = lit * (1 + (h[..., None] - 0.5) * s.height_gradient)
        if s.spec_amount > 0:
            view = np.array([0, 0.45, 1], np.float32)
            view /= np.linalg.norm(view)
            Hh = L + view
            Hh = Hh / np.maximum(np.linalg.norm(Hh, axis=-1, keepdims=True), 1e-8)
            spec = np.clip(np.sum(nrm * Hh, -1), 0, 1) ** max(s.spec_power, 1)
            spec = spec * (ndl > 0) * atten * aof
            if s.light_bands > 0:
                spec = np.round(spec * 2) / 2
            lit = lit + (lc * spec[..., None]) * s.spec_amount
        if s.rim_amount > 0:
            view = np.array([0, 0.45, 1], np.float32)
            rim = (1 - np.clip(np.abs(np.sum(nrm * view / np.linalg.norm(view), -1)), 0, 1)) ** 2
            lit = lit + rim[..., None] * s.rim_amount * sky
        rgb = lit
    out[..., :3] = np.where(m[..., None], np.clip(rgb, 0, 1), img[..., :3])
    return out
