"""A loaded asset (GLB/glTF model or a plain image) plus the logic to filter all of its textures."""
import os
import time
import json
from dataclasses import dataclass, field, asdict

import numpy as np
from PIL import Image

from . import pipeline as PL
from .gltf_io import GltfDocument
from . import surface as SF
from . import texmaps as TM
from . import paint as PT
from . import groups as GR

MODEL_EXTS = (".glb", ".gltf")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".webp", ".gif")


# settings only used after the grid is built (quantize, dither, alpha, output, maps, export)
_FINISH_KEYS = frozenset(GR.PALETTE_KEYS) | {
    "bits_r", "bits_g", "bits_b", "link_bits", "gen_shared", "map_space", "map_luma_weight",
    "dither_mode", "dither_pattern", "dither_custom_path", "dither_strength", "dither_scale", "dither_offset_x",
    "dither_offset_y", "dither_kernel", "dither_serpentine", "alpha_mode", "alpha_threshold",
    "output_size", "output_mult", "force_nearest", "gltf_filter", "embed_maps"}


def _grid_key(s):
    d = asdict(s)
    return json.dumps({k: v for k, v in d.items() if k not in _FINISH_KEYS}, sort_keys=True)


@dataclass
class Source:
    index: int
    name: str
    roles: set
    rgba: np.ndarray            # original uint8 RGBA
    enabled: bool = True

    @property
    def role(self):
        for r in ("baseColor", "emissive", "normal", "metallicRoughness", "occlusion"):
            if r in self.roles:
                return r
        return "baseColor"


@dataclass
class ProcessOutput:
    images: dict = field(default_factory=dict)   # source index -> uint8 RGBA
    grids: dict = field(default_factory=dict)    # source index -> float grid
    maps: dict = field(default_factory=dict)     # source index -> {"normal"/"height"/"ao"/"roughness": uint8 RGBA}
    palette: object = None
    colors: int = 0
    ms: float = 0.0
    group_palettes: dict = field(default_factory=dict)  # group path -> palette (per-group processing only)


class Project:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        ext = os.path.splitext(path)[1].lower()
        self.doc = None
        self.meshes = []
        self.sources = []
        self._geo = None
        self._rasters = {}
        self._coverage = {}
        self._padded_src = {}
        self._owners = {}
        self._path_pass = {}
        self._grid_cache = {}
        self._tree = None
        self.fx_cache = {}
        self._work_cache = {}
        self.paint = PT.LayerStore()
        if ext in MODEL_EXTS:
            self.kind = "model"
            self.doc = GltfDocument(path)
            roles = self.doc.image_roles()
            for i in range(len(self.doc.json.get("images", []))):
                try:
                    rgba = self.doc.load_image(i)
                except Exception as e:  # unsupported encodings (e.g. KTX2) are skipped
                    print(f"[PixelH8tr] skipping image {i}: {e}")
                    continue
                self.sources.append(Source(i, self.doc.image_name(i), roles.get(i, set()) or {"baseColor"}, rgba))
            try:
                self.meshes = self.doc.meshes()
            except Exception as e:
                print(f"[PixelH8tr] mesh read failed: {e}")
                self.meshes = []
        else:
            self.kind = "image"
            rgba = np.asarray(Image.open(path).convert("RGBA"))
            self.sources.append(Source(0, os.path.basename(path), {"baseColor"}, rgba))

    # ------------------------------------------------------------------
    def geometry(self):
        if self._geo is None:
            self._geo = SF.Geometry(self.meshes)
        return self._geo

    def raster_for(self, src: Source, H, W):
        key = (src.index, H, W)
        if key not in self._rasters:
            self._rasters[key] = SF.UVRaster(self.geometry(), src.index, H, W)
        return self._rasters[key]

    def coverage(self, src: Source, H, W):
        """Texels of this image covered by the model's UV islands at H x W (None for plain images)."""
        if not self.meshes:
            return None
        key = (src.index, H, W)
        if key not in self._coverage:
            if len(self._coverage) > 8:
                self._coverage.clear()
            self._coverage[key] = SF.uv_coverage(self.geometry(), src.index, H, W)
        return self._coverage[key]

    def pad(self, src: Source, img, px_scale):
        """UV padding (see surface.pad_islands): extend each island's colours into its gutter."""
        cov = self.coverage(src, *img.shape[:2])
        if cov is None or not cov.any():
            return img
        return SF.pad_islands(img, cov, SF.pad_margin(px_scale))

    def fx_for(self, src: Source, s: PL.Settings):
        """Callable that applies surface detail + lighting to a working-res image of this source."""
        if not self.meshes:
            return self._image_fx(src, s)

        def fx(img, px_scale):
            H, W = img.shape[:2]
            r = self.raster_for(src, H, W)
            cache = self.fx_cache.setdefault((src.index, H, W), {})
            if len(cache) > 64:  # several groups can each keep their own fx entries
                cache.clear()
            out = SF.bake(img, self.geometry(), r, s, cache, px_scale)
            # re-pad from the lit islands: the bake only reaches a thin ring outside them, and un-lit gutter
            # texels mixed into border pixels would draw light/dark lines along every face edge
            return SF.pad_islands(out, r.core, SF.pad_margin(px_scale))
        return fx

    def _image_fx(self, src, s):
        """Plain images: surface detail + lighting driven by the picture itself (see surface.ImageRaster)."""
        def fx(img, px_scale):
            H, W = img.shape[:2]
            key = (src.index, H, W, id(img))  # the working image object is cached, so id() is stable
            cache = self.fx_cache.get("image")
            if cache is None or cache[0] != key:
                cache = (key, SF.ImageRaster(img, wrap=s.seamless), {})
                self.fx_cache["image"] = cache
            _, r, c = cache
            return SF.bake(img, SF.ImageGeo(H, W), r, s, c, px_scale)
        return fx

    def color_sources(self, s: PL.Settings):
        out = []
        for src in self.sources:
            if not src.enabled:
                continue
            if src.role == "baseColor" or (src.role == "emissive" and s.emissive_mode == "Full Filter"):
                out.append(src)
        return out

    # ------------------------------------------------------------------ groups
    def group_tree(self):
        """(groups {path: Group}, mesh_group [path per mesh]) - see groups.build_tree."""
        if self._tree is None:
            self._tree = GR.build_tree(self.doc, self.meshes)
        return self._tree

    def _passes(self, s, groups):
        """Distinct effective settings among the model's groups -> (list of Settings, triangle -> pass id).
        A single pass (no per-group differences) returns (settings, None)."""
        overrides = GR.clean(groups)
        if not overrides or not self.meshes:
            return [s], None
        _, mesh_group = self.group_tree()
        index, passes, per_mesh = {}, [], []
        for path in mesh_group:
            eff = GR.resolve(s, overrides, path)
            k = eff.to_json()
            if k not in index:
                index[k] = len(passes)
                passes.append(eff)
            per_mesh.append(index[k])
        self._path_pass = {path: per_mesh[i] for i, path in enumerate(mesh_group)}
        if len(passes) == 1:
            return passes, None
        tri_pass = np.concatenate([np.full(len(m["idx"]) // 3, pid, np.int32)
                                   for m, pid in zip(self.meshes, per_mesh)])
        return passes, tri_pass

    def _group_pass(self, path, s, groups, passes):
        """Pass id whose settings a group (even one without meshes of its own) resolves to."""
        if path in self._path_pass:
            return self._path_pass[path]
        k = GR.resolve(s, GR.clean(groups), path).to_json()
        return next((i for i, p in enumerate(passes) if p.to_json() == k), None)

    def _owner(self, src, work_hw, grid_hw, tri_pass, n_pass):
        """Per grid cell: which pass (group settings) owns it. Decided at working resolution (majority of
        the cell's texels), then grown into the UV gutters so border cells follow their island."""
        key = (src.index, work_hw, grid_hw, n_pass, hash(tri_pass.tobytes()))
        if key in self._owners:
            return self._owners[key]
        lab = SF.uv_labels(self.geometry(), src.index, *work_hw, tri_pass)
        if tuple(grid_hw) != tuple(work_hw):
            gh, gw = grid_hw
            frac = np.stack([PL.resize_area(np.repeat((lab == p).astype(np.float32)[..., None], 4, -1), gh, gw)[..., 3]
                             for p in range(n_pass)])
            own = np.argmax(frac, 0).astype(np.int32)
            own[frac.max(0) <= 0] = -1
        else:
            own = lab
        own = SF.fill_labels(own, 3)
        own[own < 0] = 0  # far from any island: never visible
        if len(self._owners) > 8:
            self._owners.clear()
        self._owners[key] = own
        return own

    # ------------------------------------------------------------------ processing
    def _work_image(self, src, s, work_hw):
        """Working-resolution copy of a source (+ under paint), UV-padded and blurred; cached."""
        under = self.paint.get(src.index, "under")
        blur_key = (s.blur_amount, s.blur_steps, s.blur_linear, s.blur_dither, s.blur_3d, s.blur_alpha,
                    s.blur_mask_path, s.blur_mask_invert, s.lv_in_black, s.lv_in_white, s.lv_gamma,
                    s.lv_out_black, s.lv_out_white) if s.blur_enable else None
        wh, ww = work_hw
        work_scale = PL.px_per_cell(wh, ww, s) if s.pixelate else 1.0
        wkey = (src.index, tuple(work_hw), s.seamless, s.seamless_method, round(s.seamless_width, 4),
                self.paint.version if under is not None else -1, blur_key, SF.pad_margin(work_scale))
        img = self._work_cache.get(wkey)
        if img is None:
            base = src.rgba if under is None else PT.alpha_over(src.rgba, under)
            img = PL.working_image(PL.to_float(base), s, tuple(work_hw))
            img = self.pad(src, img, work_scale)  # before blur too, so gutters never blur into islands
            if s.blur_enable:
                from .blur import apply_blur
                r = self.raster_for(src, *img.shape[:2]) if (self.meshes and s.blur_3d) else None
                img = apply_blur(img, s, r, self.geometry() if r is not None else None)
            mine = [k for k in self._work_cache if k[0] == src.index]
            for k in mine[:-3]:  # keep a few per source (one per group blur setting)
                del self._work_cache[k]
            self._work_cache[wkey] = img
        return img

    def _grid(self, src, s, work_hw):
        """Stages 1-3 (fx/lighting, resample, adjust) for one source with one set of settings."""
        img = self._work_image(src, s, work_hw)
        if PL.needs_working_image(s):
            return PL.prepare_grid(img, s, self.fx_for(src, s)), img
        # sample the full-resolution source straight onto the grid
        gdims = PL.grid_dims(*img.shape[:2], s)
        under = self.paint.get(src.index, "under")
        full = self._padded_full(src, under, src.rgba.shape[1] / max(gdims[1], 1))
        return PL.prepare_grid(full, s, None, gdims), img

    def process(self, s: PL.Settings, locked_palette=None, compose_over=True, groups=None):
        """Run the filter on every enabled texture. groups: per-group overrides (see groups.py)."""
        t0 = time.perf_counter()
        res = ProcessOutput()
        colors = self.color_sources(s)
        work = {}
        work_imgs = {}
        passes, tri_pass = self._passes(s, groups)
        if all(PL.is_identity(p) for p in passes):
            return self._identity(s, colors, t0, compose_over)
        single = tri_pass is None
        if single:
            s = passes[0]  # every group shares the same settings (possibly all overridden alike)
        # one working size for every group: large enough for whichever group needs effects
        probe = s.copy()
        probe.fx_enable = any(p.fx_enable for p in passes)
        probe.bake = any(p.bake for p in passes)
        probe.blur_enable = any(p.blur_enable for p in passes)
        grids = [{} for _ in passes]   # pass -> source index -> grid
        owners = {}                    # source index -> per-cell pass id (grouped only)
        for src in colors:
            work_hw = PL.working_size(*src.rgba.shape[:2], probe)
            work[src.index] = work_hw
            own = None
            if not single:
                own = owners[src.index] = self._owner(src, work_hw, PL.grid_dims(*work_hw, s), tri_pass, len(passes))
            for pid, p in enumerate(passes):
                if own is not None and not (own == pid).any():
                    continue
                # stages 1-3 depend only on these settings: reuse them when just the palette / dither /
                # alpha changed, or when another group was edited
                gkey = (src.index, work_hw, self.paint.version, _grid_key(p))
                hit = self._grid_cache.get(gkey)
                if hit is None:
                    hit = self._grid(src, p, work_hw)
                    self._grid_cache[gkey] = hit
                    for k in list(self._grid_cache)[:-max(8, 2 * len(passes))]:
                        del self._grid_cache[k]
                g, img = hit
                grids[pid][src.index] = g
                work_imgs.setdefault(src.index, img)

        # palettes: groups whose palette settings agree share one (generated from all their cells)
        pals = {}  # (pass id, source index) -> palette
        gen_cache = {}
        for pid, p in enumerate(passes):
            for src in colors:
                if src.index not in grids[pid]:
                    continue
                if p.quant_mode == "Lookup Table":
                    pals[(pid, src.index)] = PL.resolve_lut(p)
                elif p.quant_mode == "Generate Palette":
                    if locked_palette is not None:
                        pals[(pid, src.index)] = locked_palette
                        continue
                    gk = (GR.palette_key(p), None if s.gen_shared else src.index)
                    if gk not in gen_cache:
                        members = [q for q, pp in enumerate(passes) if GR.palette_key(pp) == gk[0]]
                        cells = []
                        for q in members:
                            for idx, g in grids[q].items():
                                if gk[1] is not None and idx != gk[1]:
                                    continue
                                own = owners.get(idx)
                                cells.append(g if own is None else g[own == q][:, None])
                        gen_cache[gk] = PL.generate_from_grids(cells, p) if cells else None
                    pals[(pid, src.index)] = gen_cache[gk]
        if not single and colors:
            first = colors[0].index
            tree, _ = self.group_tree()
            for path in tree:
                pid = self._group_pass(path, s, groups, passes)
                if pid is not None and pals.get((pid, first)) is not None:
                    res.group_palettes[path] = pals[(pid, first)]
        res.palette = None
        for pid in range(len(passes)):  # palette to show: the whole-model settings' pass first
            for src in colors:
                if pals.get((pid, src.index)) is not None:
                    res.palette = pals[(pid, src.index)]
                    break
            if res.palette is not None:
                break

        ref_grid = None
        for src in colors:
            own = owners.get(src.index)
            fg = None
            for pid, p in enumerate(passes):
                g = grids[pid].get(src.index)
                if g is None:
                    continue
                f = PL.finish_grid(g, p, pals.get((pid, src.index)))
                if own is None:
                    fg = f
                else:
                    if fg is None:
                        fg = np.zeros_like(f)
                    m = own == pid
                    fg[m] = f[m]
            H, W = work[src.index]
            res.grids[src.index] = fg
            res.images[src.index] = PL.to_uint8(PL.size_output(fg, H, W, s, src.rgba.shape[:2]))
            if ref_grid is None:
                ref_grid = (fg.shape[:2], res.images[src.index].shape[:2], (H, W))

        # non-color channels follow the base color grid so pixels line up on the model
        for src in self.sources:
            if not src.enabled or src.index in res.images:
                continue
            H, W = src.rgba.shape[:2]
            if ref_grid is not None:
                (gh, gw), (oh, ow), (bh, bw) = ref_grid
                out_hw = (oh, ow) if (oh, ow) != (bh, bw) else (H, W)
            else:
                gh, gw = PL.grid_dims(H, W, s)
                out_hw = (H, W)
            out = PL.process_aux(PL.to_float(src.rgba), src.role, s, (gh, gw), out_hw)
            if out is not None:
                res.images[src.index] = PL.to_uint8(out)

        if compose_over:
            self.composite_over(res)

        if s.nm_enable or s.ao_map_enable or s.rough_enable:
            for src in colors:
                H, W = work[src.index]
                if s.maps_source == "Processed":
                    g = res.grids[src.index]
                    # true-res output -> maps at grid res; otherwise at working res (never at a huge source size)
                    base = g if res.images[src.index].shape[:2] == g.shape[:2] else PL.upscale(g, H, W)
                else:
                    base = work_imgs[src.index]
                maps = generate_maps(base, s)
                if s.blur_enable and s.blur_normals and "normal" in maps:
                    from .blur import blur_normal_map
                    maps["normal"] = blur_normal_map(maps["normal"], s)
                oh, ow = res.images[src.index].shape[:2]
                if (oh, ow) != maps["height"].shape[:2]:
                    maps = {k: PL.upscale(v, oh, ow) for k, v in maps.items()}
                res.maps[src.index] = maps

        res.colors = 0
        if res.grids:
            res.colors = PL.count_colors(np.concatenate([g.reshape(-1, 1, 4) for g in res.grids.values()]))
        res.ms = (time.perf_counter() - t0) * 1000
        return res

    def _padded_full(self, src, under, px_scale):
        """Full-resolution source (+ under paint) as float, UV-padded; cached per paint version and margin."""
        key = (src.index, self.paint.version if under is not None else -1, SF.pad_margin(px_scale))
        hit = self._padded_src.get(src.index)
        if hit is not None and hit[0] == key:
            return hit[1]
        full = PL.to_float(src.rgba if under is None else PT.alpha_over(src.rgba, under))
        full = self.pad(src, full, px_scale)
        self._padded_src[src.index] = (key, full)
        return full

    def _identity(self, s, colors, t0, compose_over):
        """Nothing enabled: output the original textures untouched (plus any paint)."""
        res = ProcessOutput()
        for src in colors:
            under = self.paint.get(src.index, "under")
            img = src.rgba if under is None else PT.alpha_over(src.rgba, under)
            res.images[src.index] = np.array(img, copy=True)
            # grid used for painting / colour counts: the working-size cell layout
            gh, gw = PL.working_size(*src.rgba.shape[:2], s)
            res.grids[src.index] = PL.resample(PL.to_float(img), gh, gw, "Nearest Neighbor")
        if compose_over:
            self.composite_over(res)
        if s.nm_enable or s.ao_map_enable or s.rough_enable:
            for src in colors:
                res.maps[src.index] = generate_maps(PL.to_float(res.images[src.index]), s)
        if res.grids:
            res.colors = PL.count_colors(np.concatenate([g.reshape(-1, 1, 4) for g in res.grids.values()]))
        res.ms = (time.perf_counter() - t0) * 1000
        return res

    def composite_over(self, res, indices=None):
        """Draw the 'over' paint layers on top of the filtered images (in place)."""
        for idx in list(res.images):
            if indices is not None and idx not in indices:
                continue
            lay = self.paint.get(idx, "over")
            if lay is not None and lay[..., 3].any():
                res.images[idx] = PT.alpha_over(res.images[idx], PT.layer_at(lay, res.images[idx].shape[:2]))
        return res

    def source(self, idx):
        for s in self.sources:
            if s.index == idx:
                return s
        return None

    # ------------------------------------------------------------------
    def default_output_path(self):
        base, ext = os.path.splitext(self.path)
        return base + "_px" + (".glb" if self.kind == "model" else ".png")

    def save(self, out: ProcessOutput, path, s: PL.Settings):
        if self.kind == "model":
            self.doc.clear_replacements()
            for idx, img in out.images.items():
                self.doc.replace_image(idx, img)
            if s.embed_maps:
                for idx, maps in out.maps.items():
                    for role, key in (("normal", "normal"), ("occlusion", "ao"), ("roughness", "roughness_orm")):
                        if key in maps:
                            self.doc.add_map(idx, role, maps[key])
            self.doc.save_glb(path, filter_mode={"Nearest": "Nearest", "Linear (Bilinear)": "Linear"}.get(
                s.gltf_filter) if s.force_nearest else None)
            self.doc.clear_replacements()
        else:
            img = out.images.get(0)
            if img is None:
                img = self.sources[0].rgba
            Image.fromarray(img, "RGBA").save(path)
            base = os.path.splitext(path)[0]
            for kind, m in out.maps.get(0, {}).items():
                if kind != "roughness_orm":
                    Image.fromarray(m, "RGBA").save(f"{base}_{kind}.png")

    def export_textures(self, out: ProcessOutput, folder):
        paths = []
        for src in self.sources:
            img = out.images.get(src.index)
            if img is None:
                continue
            name = os.path.splitext(src.name)[0] or f"image_{src.index}"
            p = os.path.join(folder, f"{name}_px.png")
            Image.fromarray(img, "RGBA").save(p)
            paths.append(p)
            for kind, m in out.maps.get(src.index, {}).items():
                if kind == "roughness_orm":
                    continue
                mp = os.path.join(folder, f"{name}_px_{kind}.png")
                Image.fromarray(m, "RGBA").save(mp)
                paths.append(mp)
        return paths


def generate_maps(base, s: PL.Settings):
    """Height/normal/AO/roughness maps from a float RGBA image. Returns dict of uint8 RGBA images."""
    wrap = s.maps_wrap
    h = TM.height_map(base, s.height_source, s.height_contrast, s.height_blur, s.height_invert, wrap)
    out = {"height": PL.to_uint8(TM.gray_rgba(h))}
    if s.nm_enable:
        n = TM.normal_from_height(h, s.nm_strength, s.nm_filter, s.nm_invert_r, s.nm_invert_g, wrap)
        out["normal"] = PL.to_uint8(TM.rgb_rgba(n))
    if s.ao_map_enable:
        out["ao"] = PL.to_uint8(TM.gray_rgba(TM.ao_from_height(h, s.ao_map_strength, s.ao_map_radius, wrap)))
    if s.rough_enable:
        r = TM.roughness_from(base, h, s.rough_base, s.rough_contrast, s.rough_invert)
        out["roughness"] = PL.to_uint8(TM.gray_rgba(r))
        orm = np.stack([np.ones_like(r), r, np.zeros_like(r), np.ones_like(r)], -1)  # glTF: G=rough, B=metal
        out["roughness_orm"] = PL.to_uint8(orm)
    return out
