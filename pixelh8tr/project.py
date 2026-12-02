"""A loaded asset (GLB/glTF model or a plain image) plus the logic to filter all of its textures."""
import os
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import pipeline as PL
from .gltf_io import GltfDocument
from . import surface as SF
from . import texmaps as TM
from . import paint as PT

MODEL_EXTS = (".glb", ".gltf")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".webp", ".gif")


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


class Project:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        ext = os.path.splitext(path)[1].lower()
        self.doc = None
        self.meshes = []
        self.sources = []
        self._geo = None
        self._rasters = {}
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

    def fx_for(self, src: Source, s: PL.Settings):
        """Callable that applies surface detail + lighting to a working-res image of this source."""
        if not self.meshes:
            return self._image_fx(src, s)

        def fx(img, px_scale):
            H, W = img.shape[:2]
            r = self.raster_for(src, H, W)
            cache = self.fx_cache.setdefault((src.index, H, W), {})
            if len(cache) > 24:
                cache.clear()
            return SF.bake(img, self.geometry(), r, s, cache, px_scale)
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

    def process(self, s: PL.Settings, locked_palette=None, compose_over=True):
        """Run the filter on every enabled texture."""
        t0 = time.perf_counter()
        res = ProcessOutput()
        colors = self.color_sources(s)
        grids = {}
        work = {}
        work_imgs = {}
        if PL.is_identity(s):
            return self._identity(s, colors, t0, compose_over)
        for src in colors:
            under = self.paint.get(src.index, "under")
            blur_key = (s.blur_amount, s.blur_steps, s.blur_linear, s.blur_dither, s.blur_3d, s.blur_alpha,
                        s.blur_mask_path, s.blur_mask_invert, s.lv_in_black, s.lv_in_white, s.lv_gamma,
                        s.lv_out_black, s.lv_out_white) if s.blur_enable else None
            wkey = (src.index, s.working_res, s.seamless, s.seamless_method, round(s.seamless_width, 4),
                    self.paint.version if under is not None else -1, s.pixelate, s.fx_enable or s.bake, blur_key)
            img = self._work_cache.get(wkey)
            if img is None:
                base = src.rgba if under is None else PT.alpha_over(src.rgba, under)
                img = PL.working_image(PL.to_float(base), s)
                if s.blur_enable:
                    from .blur import apply_blur
                    r = self.raster_for(src, *img.shape[:2]) if (self.meshes and s.blur_3d) else None
                    img = apply_blur(img, s, r, self.geometry() if r is not None else None)
                self._work_cache = {k: v for k, v in self._work_cache.items() if k[0] != src.index}
                self._work_cache[wkey] = img
            work[src.index] = img.shape[:2]
            work_imgs[src.index] = img
            if PL.needs_working_image(s):
                grids[src.index] = PL.prepare_grid(img, s, self.fx_for(src, s))
            else:  # sample the full-resolution source straight onto the grid
                full = PL.to_float(src.rgba if under is None else PT.alpha_over(src.rgba, under))
                grids[src.index] = PL.prepare_grid(full, s, None, PL.grid_dims(*img.shape[:2], s))

        pal = None
        if s.quant_mode == "Lookup Table":
            pal = PL.resolve_lut(s)
        elif s.quant_mode == "Generate Palette":
            if locked_palette is not None:
                pal = locked_palette
            elif grids and s.gen_shared:
                pal = PL.generate_from_grids(list(grids.values()), s)
        res.palette = pal

        ref_grid = None
        for src in colors:
            g = grids[src.index]
            p = pal
            if s.quant_mode == "Generate Palette" and p is None:
                p = PL.generate_from_grids([g], s)
                if res.palette is None:
                    res.palette = p
            fg = PL.finish_grid(g, s, p)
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
