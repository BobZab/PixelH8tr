"""Core pipeline tests. Run:  .venv\\Scripts\\python -m pytest tests  (or python tests/test_core.py)"""
import json
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pixelh8tr import pipeline as PL, palette as P, color as C  # noqa: E402
from pixelh8tr.project import Project  # noqa: E402
from pixelh8tr.gltf_io import GltfDocument  # noqa: E402
from tests.make_test_glb import main as make_glb, make_texture  # noqa: E402

TMP = tempfile.mkdtemp()


def S(**k):
    """Settings at source resolution unless a test asks otherwise."""
    return PL.Settings(**{"working_res": "Source", "pixelate": True, **k})
GLB = os.path.join(TMP, "cube.glb")
make_glb(GLB)


def test_color_roundtrip():
    rgb = np.random.default_rng(0).random((1000, 3)).astype(np.float32)
    for sp in C.COLOR_SPACES:
        assert np.abs(C.from_space(C.to_space(rgb, sp), sp) - rgb).max() < 2e-3, sp


def test_presets():
    assert len(P.PRESETS) == 10
    for name, fn in P.PRESETS.items():
        p = fn()
        assert p.ndim == 2 and p.shape[1] == 3 and 1 < len(p) <= 256, name


def test_palette_io():
    pal = P.PRESETS["RGBI 16"]()
    for ext in (".png", ".hex", ".gpl", ".pal"):
        f = os.path.join(TMP, "p" + ext)
        P.save_palette(f, pal)
        back = P.load_palette(f)
        assert len(back) == 16, ext
        assert np.abs(np.sort(back, 0) - np.sort(pal, 0)).max() < 1 / 255 + 1e-6


def test_pixelate_and_modes():
    img = make_texture(128)
    for mode in PL.RESAMPLE_MODES:
        s = S(pixel_w=8, resample=mode)
        r = PL.process_single(img, s)
        assert r.image.shape == (128, 128, 4)
        assert r.grid.shape[:2] == (16, 16)
        blocks = r.image.reshape(16, 8, 16, 8, 4)
        assert (blocks == blocks[:, :1, :, :1]).all(), mode  # each 8x8 block is uniform


def test_true_res_and_nonsquare():
    img = make_texture(128)
    s = S(size_mode="Grid Resolution", grid_w=32, output_size="Pixel Grid (True Res)")
    assert PL.process_single(img, s).image.shape == (32, 32, 4)
    s = S(pixel_w=8, pixel_h=4, lock_square=False, output_size="Pixel Grid (True Res)")
    assert PL.process_single(img, s).image.shape == (32, 16, 4)


def test_quantize_all_dithers():
    img = make_texture(64)
    for q in ("Per Channel", "Lookup Table", "Generate Palette"):
        for d in ("None", "Ordered", "Ordered (2-Color Blend)", "Error Diffusion"):
            s = S(pixel_w=2, quant_mode=q, dither_mode=d, gen_count=8, bits_r=2, lut_preset="RGBI 16")
            r = PL.process_single(img, s)
            limit = {"Per Channel": 64, "Lookup Table": 16, "Generate Palette": 8}[q]
            assert 1 < r.colors <= limit, (q, d, r.colors)
            if q != "Per Channel":
                pal8 = {tuple(c) for c in PL.to_uint8(r.palette)}
                vis = r.image[r.image[..., 3] > 0][:, :3]
                assert {tuple(c) for c in vis} <= pal8, (q, d)


def test_generate_spaces_and_inits():
    img = make_texture(64)
    for sp in C.COLOR_SPACES:
        for init in P.INIT_MODES:
            s = S(quant_mode="Generate Palette", gen_space=sp, gen_init=init, gen_count=12, map_space=sp)
            r = PL.process_single(img, s)
            assert 2 <= len(r.palette) <= 12, (sp, init)


def test_glb_roundtrip_and_bake():
    proj = Project(GLB)
    assert proj.kind == "model" and len(proj.sources) == 1 and proj.meshes
    s = S(pixel_w=8, quant_mode="Lookup Table", lut_preset="Grayscale 4", bake=True,
                    output_size="Pixel Grid (True Res)")
    out = proj.process(s)
    assert out.images[0].shape == (16, 16, 4)
    r = proj.raster_for(proj.sources[0], 128, 128)
    assert r.core.mean() > 0.9  # cube UV layout covers the whole texture
    dst = os.path.join(TMP, "out.glb")
    proj.save(out, dst, s)
    d2 = GltfDocument(dst)
    assert (d2.load_image(0) == out.images[0]).all()
    assert d2.json["samplers"][0]["magFilter"] == 9728 and d2.json["samplers"][0]["wrapS"] == 33071
    assert d2.json["nodes"] == proj.doc.json["nodes"]
    for a in range(4):  # geometry carried through byte-identically
        assert (d2.accessor(a) == proj.doc.accessor(a)).all()
    with open(dst, "rb") as f:
        magic, ver, length = struct.unpack("<III", f.read(12))
    assert ver == 2 and length == os.path.getsize(dst)


def test_settings_json():
    s = S(pixel_w=7, quant_mode="Per Channel")
    s2 = PL.Settings.from_dict(json.loads(s.to_json()))
    assert s2 == s


def test_surface_and_looks():
    from pixelh8tr.looks import LOOKS, apply_look
    from tests.make_test_glb import make_table
    path = os.path.join(TMP, "table.glb")
    make_table(path)
    proj = Project(path)
    geo = proj.geometry()
    gid, edges = geo.groups()
    assert gid.max() + 1 == len(geo.tri) // 2  # every quad face becomes one group
    src = proj.sources[0]
    flat = PL.to_float(src.rgba)
    r = proj.raster_for(src, 128, 128)
    from pixelh8tr import surface as SF
    ao = SF.ambient_occlusion(geo, r, 0.3, 8)
    assert 0 <= ao[r.mask].min() < 0.9 and ao[r.mask].max() == 1.0  # legs/underside get occluded
    for name in LOOKS:
        s = S()
        apply_look(s, name)
        out = proj.process(s)
        img = out.images[0]
        assert img.shape[2] == 4
        if s.fx_enable or s.bake:
            # flat colors must now have tonal variation inside faces
            assert out.colors > 3 or len(out.palette) <= 4, name
    # upscale bookkeeping
    s = S(working_res="512", pixel_w=4, output_size="Original Size (Blocky)")
    assert proj.process(s).images[0].shape == (512, 512, 4)
    assert flat.shape == (128, 128, 4)


def test_look_notes_cover_every_look():
    from pixelh8tr.looks import LOOKS, LOOK_NOTES
    assert set(LOOK_NOTES) == set(LOOKS)


def test_maps_and_seamless():
    from pixelh8tr import texmaps as TM
    img = PL.to_float(make_texture(64))
    for m in TM.SEAMLESS_METHODS:
        t = TM.make_seamless(img, m, 0.2)
        # wrapped edge should be no rougher than an ordinary interior row step
        assert np.abs(t[0] - t[-1]).mean() <= np.abs(np.diff(t, axis=0)).mean(0).mean() * 1.5 + 1e-3, m
    y, x = np.mgrid[0:64, 0:64]
    h = np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / 100.).astype(np.float32)
    n = TM.normal_from_height(h, 4)
    assert n[32, 22, 0] < 0.5 < n[32, 42, 0] and n[22, 32, 1] > 0.5 > n[42, 32, 1]  # OpenGL convention
    s = S(nm_enable=True, ao_map_enable=True, rough_enable=True, seamless=True, pixel_w=4)
    proj = Project(GLB)
    out = proj.process(s)
    assert {"normal", "height", "ao", "roughness"} <= set(out.maps[0])
    dst = os.path.join(TMP, "maps.glb")
    proj.save(out, dst, s)
    d = GltfDocument(dst)
    m = d.json["materials"][0]
    assert "normalTexture" in m and "occlusionTexture" in m
    assert "metallicRoughnessTexture" in m["pbrMetallicRoughness"]
    assert len(d.json["images"]) == 4 and all(d.load_image(i).ndim == 3 for i in range(4))


def test_working_res():
    P = lambda **k: PL.Settings(pixelate=True, **k)  # noqa: E731
    assert PL.working_size(4096, 4096, P()) == (1024, 1024)
    assert PL.working_size(64, 32, P()) == (256, 128)
    assert PL.working_size(512, 512, P()) == (512, 512)
    assert PL.working_size(4096, 2048, P(working_res="512")) == (512, 256)
    assert PL.working_size(4096, 4096, PL.Settings()) == (4096, 4096)  # nothing on: never shrink
    big = np.zeros((2048, 2048, 4), np.uint8)
    big[..., 3] = 255
    big[:1024] = [255, 0, 0, 255]
    r = PL.process_single(big, PL.Settings(pixelate=True, pixel_w=4))
    assert r.image.shape == (1024, 1024, 4) and r.grid.shape[:2] == (256, 256)


def test_source_size_output():
    """Blockbench-safe export: exact source dimensions for any texture / pixel size / working res."""
    rng = np.random.default_rng(3)
    for (h, w), px, wr in [((60, 100), 7, "Auto"), ((4096 // 8, 4096 // 8), 3, "128"), ((16, 48), 1, "Auto")]:
        img = (rng.random((h, w, 4)) * 255).astype(np.uint8)
        img[..., 3] = 255
        r = PL.process_single(img, PL.Settings(pixelate=True, pixel_w=px, working_res=wr, output_size=PL.SOURCE_SIZE,
                                               quant_mode="Lookup Table"))
        assert r.image.shape == (h, w, 4), (h, w, r.image.shape)


def test_paint_core():
    from pixelh8tr import paint as PT
    grid, src = (16, 16), (128, 128)          # 1 cell = 8x8 source pixels
    store = PT.LayerStore()
    opt = dict(size=1, shape="Square", opacity=1.0, color=(255, 0, 0, 255), color2=(0, 0, 255, 255),
               density=0.5, pattern="Checker", two_color=False, dither_mode="Dither",
               fill_mode="Connected Color", tolerance=0.0, bucket_dither=False)
    rect, col, cov = PT.op_pencil(3, 5, opt, grid)
    (y0, y1, x0, x1), before, after = PT.write_cells(store, 0, "over", rect, col, cov, grid, src)
    assert (y0, y1, x0, x1) == (24, 32, 40, 48) and (after[..., 0] == 255).all() and (before == 0).all()
    lay = store.get(0, "over")
    assert lay[..., 3].sum() == 64 * 255   # exactly one output pixel painted
    # size-3 round brush, clipped at the border
    rect, fp = PT.brush_cells(0, 0, 3, "Round", grid)
    assert rect == (0, 2, 0, 2)
    # dither brush: checker density 0.5 paints half the cells
    canvas = np.zeros((16, 16, 4), np.uint8)
    r = PT.op_dither(8, 8, dict(opt, size=4), grid, canvas, np.random.default_rng(0))
    assert r[2].sum() == 8
    # flood fill stays inside a region
    canvas[:, :8] = [10, 10, 10, 255]
    canvas[:, 8:] = [200, 200, 200, 255]
    r = PT.op_bucket(2, 2, opt, grid, canvas)
    assert r[0] == (0, 16, 0, 8)
    r = PT.op_bucket(2, 2, dict(opt, fill_mode="Same Color (Whole Texture)"), grid, canvas)
    assert r[2].sum() == 128
    # erase
    PT.write_cells(store, 0, "over", (3, 4, 5, 6), np.zeros((1, 1, 4), np.uint8), np.ones((1, 1)), grid, src,
                   erase=True)
    assert lay[..., 3].sum() == 0
    # lines have no gaps
    assert len(PT.line_cells((0, 0), (0, 9))) == 10
    # composite
    base = np.full((4, 4, 4), 100, np.uint8)
    base[..., 3] = 255
    top = np.zeros((4, 4, 4), np.uint8)
    top[0, 0] = [255, 0, 0, 255]
    out = PT.alpha_over(base, top)
    assert tuple(out[0, 0]) == (255, 0, 0, 255) and tuple(out[1, 1]) == (100, 100, 100, 255)


def test_paint_layers_in_output():
    """'over' paint lands exactly on output pixels; 'under' paint goes through the filter; saved to GLB."""
    proj = Project(GLB)
    src = proj.sources[0]
    from pixelh8tr import paint as PT
    s = S(pixel_w=8, output_size="Pixel Grid (True Res)")
    lay = np.zeros(src.rgba.shape, np.uint8)
    lay[8:16, 16:24] = [255, 0, 255, 255]        # grid cell (1, 2)
    proj.paint.layers[(0, "over")] = lay
    out = proj.process(s)
    assert tuple(out.images[0][1, 2]) == (255, 0, 255, 255)
    assert tuple(out.images[0][1, 3]) != (255, 0, 255, 255)
    # under layer + per-channel quantize: paint gets quantized by the filter
    proj.paint.layers.clear()
    und = np.zeros(src.rgba.shape, np.uint8)
    und[:, :] = [250, 10, 10, 255]
    proj.paint.apply_patch(0, "under", 0, 0, und, src.rgba.shape[:2])
    out = proj.process(S(pixel_w=8, quant_mode="Per Channel", bits_r=1, output_size="Pixel Grid (True Res)"))
    assert tuple(out.images[0][5, 5][:3]) == (255, 0, 0)
    dst = os.path.join(TMP, "painted.glb")
    proj.save(out, dst, S(pixel_w=8, quant_mode="Per Channel", bits_r=1, output_size="Pixel Grid (True Res)"))
    assert tuple(GltfDocument(dst).load_image(0)[5, 5][:3]) == (255, 0, 0)
    assert PT  # noqa


def test_n64_shader_and_linear():
    from pixelh8tr.godot_shaders import N64_3POINT
    assert "shader_type spatial" in N64_3POINT and "n64_sample" in N64_3POINT
    proj = Project(GLB)
    s = S(gltf_filter="Linear (Bilinear)")
    dst = os.path.join(TMP, "linear.glb")
    proj.save(proj.process(s), dst, s)
    assert GltfDocument(dst).json["samplers"][0]["magFilter"] == 9729


def test_defaults_leave_texture_untouched():
    """Opening a file must not change anything: default settings = original texture, byte for byte."""
    proj = Project(GLB)
    out = proj.process(PL.Settings())
    assert (out.images[0] == proj.sources[0].rgba).all()
    from pixelh8tr.looks import apply_look
    s = PL.Settings(pixelate=True, quant_mode="Per Channel")
    apply_look(s, "Flat (No Effects)")
    assert (proj.process(s).images[0] == proj.sources[0].rgba).all()


def test_direct_sampling_keeps_exact_colors():
    """Plain pixelation samples the full-res source: no blended/new colors appear."""
    rng = np.random.default_rng(5)
    pal = np.array([[0, 90, 0, 255], [230, 190, 20, 255], [0, 0, 0, 255]], np.uint8)
    img = pal[rng.integers(0, 3, (2048, 2048))]
    img[:, 1000:1016] = pal[1]                     # a thin gold line
    for mode in ("Nearest Neighbor", "Dominant Color", PL.KEEP_LINES):
        r = PL.process_single(img, PL.Settings(pixelate=True, pixel_w=2, resample=mode))
        cols = {tuple(c) for c in r.image.reshape(-1, 4)}
        assert cols <= {tuple(c) for c in pal}, mode


def test_keep_lines_continuous():
    H = W = 2048
    img = np.zeros((H, W, 4), np.uint8)
    img[...] = [0, 90, 0, 255]
    y, x = np.mgrid[0:H, 0:W]
    img[np.abs((x - y * 0.6) - 300) < 1.5] = [230, 190, 20, 255]
    r = PL.process_single(img, PL.Settings(pixelate=True, pixel_w=2, working_res="512"))  # default = Keep Lines
    gold = np.all(np.round(r.grid[..., :3] * 255).astype(int) == [230, 190, 20], -1)
    assert gold.any(1).all()  # the thin diagonal line is present on every row of the pixel grid


def test_blur():
    from pixelh8tr import blur as BL
    # 2D: a hard edge becomes a gradient; alpha kept; dither keeps values in range
    img = np.zeros((64, 64, 4), np.uint8)
    img[..., 3] = 255
    img[:, 32:] = [255, 255, 255, 255]
    r = PL.process_single(img, PL.Settings(blur_enable=True, blur_amount=0.8))
    row = r.image[10, :, 0].astype(int)
    mid = row.shape[0] // 2
    assert 0 < row[mid - 1] < 255 and 0 < row[mid] < 255 and (r.image[..., 3] == 255).all()
    # gaussian steps: same blur, approximates gaussian; box radius grows with sigma
    assert BL._box_radius(8, 3) > BL._box_radius(2, 3)
    # 3D across seams: on the cube, texels on different UV islands that touch on the model get mixed
    proj = Project(GLB)
    s = S(pixelate=False, blur_enable=True, blur_amount=0.5, blur_3d=True)
    out3 = proj.process(s).images[0]
    s2 = S(pixelate=False, blur_enable=True, blur_amount=0.5, blur_3d=False)
    out2 = proj.process(s2).images[0]
    assert out3.shape == out2.shape and not (out3 == out2).all()
    # mask: black mask = untouched
    from PIL import Image
    mp = os.path.join(TMP, "mask.png")
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(mp)
    r = PL.process_single(img, PL.Settings(blur_enable=True, blur_amount=0.8, blur_mask_path=mp, blur_dither=False))
    k = r.image.shape[0] // img.shape[0]
    assert (r.image == np.repeat(np.repeat(img, k, 0), k, 1)).all()
    assert BL.levels(np.array([0.5]), 0.25, 0.75)[0] == 0.5


def test_looks_apply_to_plain_images():
    """Surface detail + lighting must also work on PNG/JPG textures (no model): they use the picture itself."""
    from PIL import Image
    from pixelh8tr.looks import apply_look
    img = np.zeros((128, 128, 4), np.uint8)
    img[...] = [20, 110, 30, 255]
    img[40:90, 30:100] = [200, 160, 20, 255]          # a painted shape with colour edges
    path = os.path.join(TMP, "flat.png")
    Image.fromarray(img).save(path)
    proj = Project(path)
    assert proj.kind == "image" and not proj.meshes
    s = PL.Settings()
    apply_look(s, "Painted Wood / Felt")
    s.quant_mode, s.dither_mode = "None", "None"       # isolate the surface + lighting effects
    with_fx = proj.process(s).images[0].astype(int)
    s.fx_enable = s.bake = False
    without = proj.process(s).images[0].astype(int)
    changed = (np.abs(with_fx - without).max(-1) > 8).mean()
    assert changed > 0.5, changed                       # lighting/grunge visibly change the texture
    # inside the flat green area there is now tonal variation (grunge) where there was one colour
    g = with_fx[:30, :30, :3].reshape(-1, 3)
    assert len(np.unique(g, axis=0)) > 3


def _main():
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)


def test_gltf_datauri_to_glb():
    """Non-binary .gltf with an embedded data-URI buffer and image (Blockbench's 'embed textures' .gltf)."""
    import base64
    doc = GltfDocument(GLB)
    js = json.loads(json.dumps(doc.json))
    img_view = js["images"][0].pop("bufferView")
    js["images"][0]["uri"] = "data:image/png;base64," + base64.b64encode(doc.view_bytes(img_view)).decode()
    js["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(doc.buffers[0]).decode()
    src = os.path.join(TMP, "cube.gltf")
    json.dump(js, open(src, "w"))
    proj = Project(src)
    s = S(pixel_w=16)
    dst = os.path.join(TMP, "from_gltf.glb")
    proj.save(proj.process(s), dst, s)
    d2 = GltfDocument(dst)
    assert d2.load_image(0).shape == (128, 128, 4)
    assert "uri" not in d2.json["buffers"][0] and "uri" not in d2.json["images"][0]
    assert (d2.accessor(0) == doc.accessor(0)).all()


def test_uv_padding_hides_gutter_colors():
    """Pixel blocks on an island border must not pick up what lies outside the island (Blockbench template
    colours, transparent gutter): it shows as coloured lines / holes along every face edge."""
    from pixelh8tr import surface as SF
    proj = Project(GLB)
    # one triangle with a diagonal edge, on an otherwise unused texture
    tri_uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], np.float32)
    proj.meshes = [dict(pos=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
                        nrm=np.array([[0, 0, 1]] * 3, np.float32), uv=tri_uv,
                        idx=np.array([0, 1, 2], np.uint32), image=0, material={})]
    proj._geo = None
    src = proj.sources[0]
    H, W = src.rgba.shape[:2]
    cov = SF.uv_coverage(proj.geometry(), 0, H, W)
    assert 0.2 < cov.mean() < 0.5
    tex = np.zeros((H, W, 4), np.uint8)
    tex[cov] = (200, 40, 40, 255)          # island: red
    tex[~cov] = (0, 0, 255, 255)           # gutter: leftover template blue
    tex[::7, ::5][~cov[::7, ::5]] = (0, 0, 0, 0)  # ...with transparent bits
    src.rgba = tex
    rng = np.random.default_rng(1)
    w = rng.random((4000, 2))
    w[w.sum(1) > 1] = 1 - w[w.sum(1) > 1]
    uv = tri_uv[0] + w[:, :1] * (tri_uv[1] - tri_uv[0]) + w[:, 1:] * (tri_uv[2] - tri_uv[0])
    for kw in (dict(), dict(working_res="Auto", fx_enable=True, bake=True, edge_highlight=0.0),
               dict(resample="Area Average"), dict(blur_enable=True, blur_amount=4.0)):
        out = proj.process(S(pixel_w=8, **kw)).images[0]
        h, w_ = out.shape[:2]
        px = out[(uv[:, 1] * h).astype(int), (uv[:, 0] * w_).astype(int)].astype(int)
        assert (px[:, 3] == 255).all(), kw
        assert (px[:, 0] > px[:, 2]).all(), kw  # never the gutter's blue


def _two_group_project():
    """Cube GLB re-wired as: Body (group) > Left (group) > left quad, plus a right quad directly in Body.
    The quads use the left / right half of the texture."""
    proj = Project(GLB)
    proj.doc.json["scenes"] = [{"nodes": [0]}]
    proj.doc.json["nodes"] = [{"name": "Body", "children": [1, 2]}, {"name": "Left", "children": [3]},
                              {"name": "cubeR", "mesh": 0}, {"name": "cubeL", "mesh": 0}]

    def quad(u0, u1, x0, node):
        return dict(pos=np.array([[x0, 0, 0], [x0 + 1, 0, 0], [x0 + 1, 1, 0], [x0, 1, 0]], np.float32),
                    nrm=np.array([[0, 0, 1]] * 4, np.float32),
                    uv=np.array([[u0, 1], [u1, 1], [u1, 0], [u0, 0]], np.float32),
                    idx=np.array([0, 1, 2, 0, 2, 3], np.uint32), image=0, material={}, node=node)
    proj.meshes = [quad(0.0, 0.5, -1, 3), quad(0.5, 1.0, 0, 2)]
    proj._geo = None
    proj._tree = None
    return proj


def test_groups_tree_and_inheritance():
    from pixelh8tr import groups as GR
    proj = _two_group_project()
    tree, mesh_group = proj.group_tree()
    assert list(tree) == ["", "Body", "Body/Left"]
    assert mesh_group == ["Body/Left", "Body"]
    assert tree["Body"].children == ["Body/Left"] and tree["Body/Left"].meshes == [0]
    base = S(pixel_w=4)
    ov = GR.clean({"Body": {"brightness": 0.2}, "Body/Left": {"contrast": 0.3, "pixel_w": 99}, "Body/x": {}})
    assert ov == {"Body": {"brightness": 0.2}, "Body/Left": {"contrast": 0.3}}  # global + empty dropped
    left = GR.resolve(base, ov, "Body/Left")
    assert (left.brightness, left.contrast, left.pixel_w) == (0.2, 0.3, 4)
    body = GR.resolve(base, ov, "Body")
    assert (body.brightness, body.contrast) == (0.2, 0.0)
    assert GR.subtree(tree, "") == ["", "Body", "Body/Left"]


def test_groups_process_per_group():
    proj = _two_group_project()
    lut = dict(quant_mode="Lookup Table", lut_source="Preset")
    base = S(pixel_w=8, lut_preset="Grayscale 4", **lut)
    plain = proj.process(base).images[0]
    # no overrides, or overrides equal to the base: identical to plain processing
    assert (proj.process(base, groups={}).images[0] == plain).all()
    assert (proj.process(base, groups={"Body": {"lut_preset": "Grayscale 4"}}).images[0] == plain).all()
    # Left gets its own palette; the right half keeps the base one
    out = proj.process(base, groups={"Body/Left": {"lut_preset": "Handheld Green 4"}})
    img = out.images[0]
    h, w = img.shape[:2]
    green = PL.to_uint8(P.PRESETS["Handheld Green 4"]())
    gray = PL.to_uint8(P.PRESETS["Grayscale 4"]())

    def colors(a):
        return {tuple(c) for c in a[..., :3].reshape(-1, 3)}
    margin = w // 8  # stay clear of the seam between the halves
    assert colors(img[:, :w // 2 - margin]) <= {tuple(c) for c in green}
    assert colors(img[:, w // 2 + margin:]) <= {tuple(c) for c in gray}
    assert (img[:, w // 2 + margin:] == plain[:, w // 2 + margin:]).all()
    assert out.grids[0].shape[:2] == plain.shape[:2] or out.images[0].shape == plain.shape
    assert set(out.group_palettes) >= {"Body", "Body/Left"}
    # a global key set on a group is ignored (pixel grid is shared)
    same = proj.process(base, groups={"Body/Left": {"pixel_w": 2}}).images[0]
    assert (same == plain).all()


if __name__ == "__main__":
    _main()
