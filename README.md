<img src="pixelh8tr/assets/icon.png" width="64" alt="PixelH8tr icon" style="image-rendering: pixelated">

# PixelH8tr

A standalone pixel-art texture filter for glTF/GLB models and images. It does the same kind of job as a pixelate/palette filter inside Substance Painter, but needs no Substance install. You get a live 3D preview, and it writes a binary `.glb` with embedded textures that Godot imports directly.

**Pipeline:** Blockbench `.glb` → PixelH8tr → `model_px.glb` → Godot

## Download (Windows)

1. Go to [**Releases**](../../releases/latest) and download `PixelH8tr-<version>-windows.zip`.
2. Unzip it anywhere. Keep the folder together, because the exe needs the `_internal` folder beside it.
3. Run `PixelH8tr.exe`. No Python needed.

**Is it safe?**
* Each release is **built automatically by GitHub Actions** from the source in this repo, using the [*Build & Release* workflow](.github/workflows/release.yml). Nothing is added by hand.
* Each release includes `SHA256SUMS.txt`. To check your download, run `Get-FileHash .\PixelH8tr-<version>-windows.zip` in PowerShell and compare the hash.
* It's a plain folder build with no self-extracting stub and no exe packer, which avoids most antivirus false positives.
* The exe is **not code-signed yet**, so Windows SmartScreen may show *"Windows protected your PC"* the first time. Click **More info → Run anyway**. Or run it from source (below).

## For developers (run from source)

Requires Python 3.10+ on Windows.

```bat
git clone https://github.com/BobZab/PixelH8tr.git
cd PixelH8tr
PixelH8tr.bat                                 :: first run creates .venv and installs requirements
.venv\Scripts\python tests\test_core.py      :: run the test suite
build_exe.bat                                 :: build dist\PixelH8tr\PixelH8tr.exe locally
```

* **From a shell:** `.venv\Scripts\python -m pixelh8tr [model.glb]`
* **Making a release:** bump the version in `pixelh8tr/__init__.py` and `packaging/version_info.txt`, then `git tag v1.x.y && git push origin v1.x.y`. GitHub Actions tests, builds and publishes the release zip.

To open a file, drag it onto the window, or use File > Open (Ctrl+O). Accepted formats: `.glb`, `.gltf` (embedded or external buffers/images), `.png`, `.jpg`, `.tga`, `.bmp`, `.webp`.

## Features

| Area | What you get |
|---|---|
| **Pixelate** | **Size mode:** *Pixel Size* (X/Y in texels) or *Grid Resolution* (pixels across). Square pixels are on by default; untick *Square Pixels* to set X and Y separately. **Pixelate styles:** *Nearest Neighbor*; *Nearest Softer* with a *Softness* control; *Area Average*; *Dominant Color*, which keeps hand-painted colors. Alpha-weighted averaging avoids dark fringes. |
| **Color adjustments** | Brightness, contrast, saturation, hue shift and gamma, all applied before quantizing. |
| **Quantization** | **None.** **Per Channel:** bit depth per R/G/B; 5-bit gives 15-bit PS1-style color. **Lookup Table:** 10 built-in presets, or load your own palette as a LUT/palette image (e.g. 256x1), Lospec `.hex`, GIMP `.gpl`, JASC `.pal` or paint.net `.txt`. **Generate Palette:** k-means with up to 256 colors. *Initialize* modes are K-Means++, Median Cut, Luminance Ramp, Random and Uniform Grid. Other controls: iterations, seed with Shuffle, sort order, and luma weight. A separate color space is chosen for **generating** and for **applying** (RGB, Linear RGB, CIELAB, Oklab). A model with several textures can share one palette. |
| **Palette tools** | Live swatch strip (click a swatch to copy its hex). *Lock palette* stops regeneration while you tweak other settings. *Export Palette / LUT* writes a 256x1 PNG, `.hex`, `.gpl` or `.pal`. *Use as LUT* saves the generated palette and switches to it, so every asset in the project gets the exact same colors. |
| **Dither** | *Ordered* threshold dithering, or *Ordered (2-Color Blend)*, which mixes each pixel's two nearest palette colors. *Error Diffusion* offers Floyd-Steinberg, Atkinson, Sierra Lite and Jarvis-Judice-Ninke, with serpentine scanning. Patterns: Bayer 2/4/8, Cluster Dot, Checker, H/V/Diagonal lines, Blue Noise, White Noise, and **Custom Image**: any grayscale image at any resolution becomes your own dither style. Other controls: strength, pattern scale and offset. |
| **Alpha & output** | **Alpha:** keep, cutout threshold, or force opaque. **Output size:** *Original Size (Blocky)*, *Pixel Grid (True Res)* (1 texel = 1 pixel, with no downscaling in another app), or *Pixel Grid x N*. **Nearest Samplers** writes NEAREST filtering into the glTF. |
| **Other channels** | Normal maps are pixelated with renormalized vectors. Metal/Roughness, Occlusion and Emissive can be pixelated, quantized, or (emissive only) run through the full filter. All channels follow the base-color grid, so pixels line up on the model. Untick a texture in the *Textures* list to leave it unchanged. |
| **Working resolution** | *Auto* (default) upscales tiny textures to at least 256 px and reduces big ones (e.g. 4096) to 1024 px, so editing stays live. You can also pick *Source* or a fixed 128–4096. Pixel Size is measured at the working resolution. |
| **Texture editor** | Open any PNG/JPG/TGA/BMP/WebP. **Seamless Tiling:** *Offset Blend* (cross-fades the edges) or *Mirror*. **View > Tile 3x3 (T):** checks for seams. **View > Image Preview Mesh:** plane, cube or sphere. |
| **Generated maps** | Similar to NormalMap-Online. **Height** from luminance/average/max/alpha, with contrast, blur/sharpen and invert. **Normal map:** strength, Sobel/Scharr/Prewitt filter, invert R, invert G (DirectX). **AO:** strength and radius. **Roughness:** base, contrast, invert. Generate from the processed (pixel-perfect) or original texture, with tileable edges. Use the toolbar *Show:* to view each map. The 3D preview is normal-mapped when *Lit Preview* is on. Maps are saved as `<name>_normal.png` etc., and for `.glb` output are embedded into the material (normal, occlusion, roughness) so Godot picks them up. |
| **Looks** | **One-Shots:** complete styles for flat-color models: *Worn Metal Prop*, *PS1 Prop (Soft Light)*, *Painted Wood / Felt*, *Dirty & Rusty*, *Toon Bands*, *Handheld 4-Color*, *Lit Only (Keep My Colors)*, *ULTRAKILL-Style* and *Boomer Shooter* (each in a *Metal* version with worn grey edges and scratches, and an *Organic* version without them, for skin, cloth and wood), *Megabonk-Style (Bright & Chunky)*, *Clean Pixelate (Palette Only)* and *Flat*. Each sets surface detail, lighting, palette and dither together (the game styles are our own settings; palettes are generated from your texture). **Go-Tos:** quick sliders for the settings you reach for most (Colors, Pixel Size, Dither, Brightness, Contrast, Saturation, Lighting, Grunge, Dirt, Edge Wear); each switches on what it needs, e.g. Colors turns on Generate Palette. |
| **Per-group settings** | The *Groups* panel (bottom left) lists the model's Blockbench groups as a tree. Select one or more groups (Ctrl/Shift+click, or click the model with the Navigate tool) and the settings panel edits just those groups: a different Look, palette, lighting or dither per part. Groups inherit every setting they don't change from their parent; groups with their own settings are shown in bold. *Reset Group* makes a group follow its parent again. Pixel size, output size and working resolution are shared by the whole model, so pixels line up across a shared texture. Groups with the same palette settings share one generated palette. Per-group settings are saved in the sidecar and in exported settings. |
| **Detail Upscale** | Blockbench textures are small. This upscales the source (Auto: to at least 256 px) so effects have room before pixelating. Pixel Size is measured in upscaled texels. |
| **Surface detail** | Generated from the mesh, for flat colors. *Edge Highlight* is a bevel on convex edges. *Edge Wear* chips paint to reveal a *Wear Color*, with adjustable breakup. *Grunge* is world-space noise, so it's seamless across faces, with its own scale and *Color Variation*. Also *Scratches*, and *Dirt* in concave corners, occluded areas and near the ground. Widths and scales are set in final pixels. |
| **Lighting bake** | A *Directional* or *Point* light (point lights give gradients across flat faces, which dither nicely), with intensity and color. Sky/ground hemisphere ambient. Raytraced *Ambient Occlusion* and *Shadows* (soft or hard). *Specular* with *Shininess*, *Rim Light*, *Height Gradient*, *Toon Bands* and *Shadow Tint*. Geometry work is cached, so most slider tweaks re-render fast. With baked lighting, preview with *Lit Preview* off; applying a Look switches it automatically. |
| **Preview** | **3D view:** orbit with left-drag, pan with right/middle-drag or Shift+left, zoom with the wheel, frame with F. Also a lit/unlit toggle (L), *Show Original* (O), and a floor grid. **Texture view:** Processed / Original / draggable Split compare, zoom around the cursor, and a pixel grid overlay (G). |
| **Painting** | Icon tools at the top-left of the views, working in both the **3D view** and the **Texture view**: **Navigate** (Esc), **Pencil** (B), **Dither brush** (D), **Bucket** (G), **Eraser** (E) and **Color picker** (I, or Alt+click with any tool). **Brush size** is counted in final pixels, so size 1 is always exactly one output pixel at any resolution. `[` and `]` resize it. Square or round shape, plus opacity. The **dither brush** uses a density and pattern, can fill gaps with the secondary color (*2-Color*), and has alt modes **Blur** and **Randomize**. **Bucket** modes: *Connected Color* (with tolerance), *Face* (one model face, Blockbench-style), *Same Color (Whole Texture)* and *Whole Model*, with an optional dither fill. **Layer:** *Over Filter* paints exact pixels on top of the result. *Under Filter* paints into the texture before the filter, so lighting, palette and dither apply to your paint. Right-drag orbits while painting, and clicking a palette swatch paints with that color. Every stroke and fill is one Ctrl+Z step. Paint is saved next to the source (`<file>.pixelh8tr_paint/`) and included in every export. *Edit > Clear All Paint* removes it. |
| **Blur** | Toolbar *Blur* or the *Blur* section. Controls: *Blur Amount* and *Gaussian Steps* (more steps = smoother, more cost). *Blur In Linear Space* and *Dither Output* (avoids banding). **Blur Across Seams (3D)** blurs through the model's surface (voxel/position based), so faces that touch on the model blend even when they're far apart in the texture. *Create Blurred Normals* also blurs the generated normal map. *Alpha Behavior* keeps or blurs alpha. An optional **Blur Mask** image controls where the blur applies, with invert and **Levels** (in/out black and white, gamma). |
| **N64 filtering** | *View > Texture Filter (Preview)* offers Nearest, Bilinear or **N64 3-Point**. *GLB Texture Filter* writes Nearest or Linear samplers. *File > Export Godot N64 3-Point Shader* saves a ready-made Godot 4 shader for the real N64 look in-game. |
| **Undo / redo** | **Ctrl+Z** / **Ctrl+Y** (or Ctrl+Shift+Z) for every change: sliders (a whole drag is one step), looks, presets, texture toggles and settings imports. This works even while typing in a number box. Up to 200 steps. |
| **Exporting** | *Save Output As / Export Model* (Ctrl+Shift+S) writes the `.glb`. *Export Texture Only (Blockbench-safe)* (Ctrl+T) saves just the PNG at **exactly the original texture's width × height**, so you can load it back into Blockbench without disturbing UVs; generated maps are saved next to it. *Export Texture Only (Current Output Size)* uses the Output Size setting instead. The **Source Size (Blockbench-safe)** output size does the same for saved models. *Export / Import Settings* writes and reads a `.json`. With *Also Save Settings With Exported Model* on, every model export writes `<model>.settings.json` beside it. |
| **Workflow** | Settings are remembered per file in `<source>.glb.pixelh8tr.json`, next to the source. **Watch Source & Auto-Export** (Ctrl+W): when Blockbench re-exports, the output is regenerated and Godot reimports it. Also: named presets, recent files, batch CLI, and tooltips on every control. |

## Blockbench → Godot

1. **In Blockbench:** File > Export > Export glTF Model. Pick **binary (.glb)** with textures embedded.
2. **In PixelH8tr:** open the `.glb`, tune the settings, then press **Ctrl+S**. By default the output is `<name>_px.glb` next to the source. Use *Save Output As* to write straight into your Godot project; the app remembers that path for this source.
3. **Optional:** turn on **File > Watch Source & Auto-Export** and keep the app open while you model.
4. **In Godot** (select the `.glb` → Import dock):
   * Leave *Nearest Samplers* enabled in PixelH8tr. Godot then picks up nearest filtering from the file.
   * For exact palette colors, set the embedded image handling to **Embed as Uncompressed**. VRAM compression shifts colors slightly.
   * *Pixel Grid (True Res)* output gives the smallest, crispest textures.

The output keeps everything except the image bytes byte-for-byte: geometry, nodes, materials, animations and extensions. It never overwrites your source unless you choose that file explicitly, and then it asks first.

## Command line / batch

```bat
:: one file with a preset
.venv\Scripts\python -m pixelh8tr --cli model.glb -p mypreset.json -o C:\godot\project\models\model.glb

:: a whole folder, with overrides
.venv\Scripts\python -m pixelh8tr --cli exports\ -o processed\ -p mypreset.json --set pixel_w=4 --set "quant_mode=Generate Palette"
```

Save presets from the app with *Presets > Save Preset*. A per-file `*.pixelh8tr.json` sidecar also works as a preset.

## Notes and limits

* Processing runs in a separate worker process, so the window stays responsive. The status bar shows elapsed time, and a change made while busy is queued and runs next.
* Pixels align to the texture/UV layout, not to screen projection.
* Lighting/surface bake: when faces share the same UV area (mirrored or reused UVs), the last face drawn decides that area. Give faces their own UV space for correct results. The same goes for per-group settings: two groups that use the same part of the texture can't look different.
* Before pixelating, each UV island's colours are extended a few pixels into the empty texture around it (UV padding), so leftover template colours or transparent pixels never bleed into face edges.
* AO and shadow raycasting is brute force. It's fine for Blockbench-sized models (hundreds to a few thousand triangles), but slow on very dense meshes.
* *Error Diffusion* is sequential. It's fast on pixel grids, but slow if you run it on a large texture with pixelation off.
* KTX2/Basis-compressed textures in a glTF are skipped (Blockbench doesn't produce them).

## Development

```
pixelh8tr/
  pipeline.py      settings + filter stages (resample, adjust, quantize, dither, output)
  palette.py       presets, palette file I/O, k-means generation, nearest-color search
  dither.py        threshold patterns, error diffusion
  color.py         sRGB / linear / CIELAB / Oklab conversions
  blur.py          2D and 3D (across UV seams, voxel) blur filter
  surface.py       mesh-based surface detail, AO/shadow ray casting, lighting bake
  texmaps.py       seamless tiling, height/normal/AO/roughness map generation
  paint.py         paint layers and brush/fill tools (cell-aligned)
  looks.py         one-click look presets
  groups.py        model group tree + per-group settings (inheritance, shared keys)
  gltf_io.py       lossless GLB/glTF reader+writer, mesh extraction
  project.py       a loaded asset + processing of all its textures
  godot_shaders.py exportable Godot shaders (N64 3-point filtering)
  cli.py           batch command line
  assets/          app icon
  ui/              PySide6 app (main window, panel, paint bar, OpenGL viewport, worker process)
tests/
  test_core.py     core tests:  .venv\Scripts\python tests\test_core.py   (or pytest)
  make_test_glb.py builds small Blockbench-style test models
```

## License

MIT. See [LICENSE](LICENSE).
