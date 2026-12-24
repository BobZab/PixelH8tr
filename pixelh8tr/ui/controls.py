"""The settings panel. Every control is bound to a field of pipeline.Settings."""
import os

from PySide6.QtCore import Signal, Qt, QObject, QEvent
from PySide6.QtWidgets import (QTabWidget, QWidget, QVBoxLayout, QFormLayout, QComboBox, QCheckBox, QSpinBox, QLabel,
                               QHBoxLayout, QLineEdit, QPushButton, QFileDialog, QListWidget, QListWidgetItem,
                               QStackedWidget, QScrollArea, QFrame, QSizePolicy, QAbstractSpinBox, QSlider,
                               QApplication)

from .. import pipeline as PL
from .. import palette as P
from .. import dither as D
from ..color import COLOR_SPACES
from ..looks import LOOKS, LOOK_NOTES, apply_look
from .. import texmaps as TM
from .widgets import SliderSpin, Section, ColorButton, PaletteStrip

TIPS = {
    "pixelate": "Enable pixelation (resampling the texture onto a coarser pixel grid).",
    "size_mode": "Pixel Size: each output pixel covers N texture pixels.\nGrid Resolution: choose how many pixels across.",
    "pixel_w": "Width of one output pixel, in source texture pixels (the X dimension).",
    "pixel_h": "Height of one output pixel (Y dimension). Only used when 'Square Pixels' is off.",
    "grid_w": "Number of output pixels across the texture (X).",
    "grid_h": "Number of output pixels down the texture (Y). Only used when 'Square Pixels' is off.",
    "lock_square": "Keep pixels square even when the texture is not square. Untick to unlock X/Y.",
    "resample": "Dominant (Keep Lines): most common color per pixel, but thin lines/details are kept\n"
                "as continuous 1-pixel lines. Only uses colors that exist in your texture (no blur).\n"
                "Dominant Color: most common color per pixel (no blur, thin lines may break).\n"
                "Nearest Neighbor: sample the center of each cell (crisp, aliased).\n"
                "Nearest Softer: average the central part of each cell (crisp but less noisy).\n"
                "Area Average: average the whole cell (smooth).\n"
                "Dominant Color: most common color in the cell (keeps hand-painted colors).",
    "softness": "How much of each cell 'Nearest Softer' averages (0 = nearest, 1 = full cell).",
    "line_threshold": "Dominant (Keep Lines): a thin detail (line, outline, lettering) that covers at least this\n"
                      "much of an output pixel claims the whole pixel, so thin lines stay continuous.\n"
                      "Lower = keeps thinner lines (lines get bolder). Higher = only keeps thicker details.",
    "brightness": "Brightness offset, applied before quantizing.",
    "contrast": "Contrast, applied before quantizing.",
    "saturation": "Saturation boost/cut, applied before quantizing.",
    "hue_shift": "Rotate hue (degrees), applied before quantizing.",
    "gamma": "Gamma. >1 brightens midtones, <1 darkens them.",
    "quant_mode": "None: keep all colors.\nPer Channel: reduce bit depth of each RGB channel.\n"
                  "Lookup Table: map to a palette (preset or your own palette/LUT image).\n"
                  "Generate Palette: analyze the texture(s) and build an optimal palette (up to 256 colors).",
    "bits_r": "Bits for red (2^bits levels). 5 bits = 15-bit / PS1 style color.",
    "bits_g": "Bits for green.",
    "bits_b": "Bits for blue.",
    "link_bits": "Use the red value for all three channels.",
    "lut_source": "Use one of the included presets or load a palette file\n(PNG/LUT image, .hex, .gpl, .pal, paint.net .txt).",
    "lut_preset": "Included palette presets.",
    "gen_count": "Number of colors to generate (2-256).",
    "gen_init": "How the initial palette colors are chosen before refinement.\n"
                "K-Means++: spread-out random seeds (good default).\nMedian Cut: classic box-splitting.\n"
                "Luminance Ramp: seeds spread evenly from dark to light.\nRandom: random pixels.\n"
                "Uniform Grid: an even grid through the color space.",
    "gen_iterations": "Refinement passes (k-means iterations). More = closer fit, slower.",
    "gen_space": "Color space used to GENERATE the palette.\nOklab and CIELAB separate brightness from color "
                 "and often keep more detail.",
    "gen_luma_weight": "Lab/Oklab only: >1 spends more colors on brightness detail, <1 on hue variety.",
    "gen_seed": "Random seed. Change it to get a different palette from the same settings.",
    "gen_sort": "Order of the colors in the palette / exported LUT.",
    "gen_shared": "Model with several textures: generate one palette shared by all of them.",
    "map_space": "Color space used to APPLY the palette (find the nearest palette color for each pixel).",
    "map_luma_weight": "Lab/Oklab only: weight of brightness vs color when matching pixels to the palette.",
    "dither_mode": "None: hard color bands.\nOrdered: patterned dither (threshold map).\n"
                   "Ordered (2-Color Blend): mixes each pixel's two closest palette colors with the pattern.\n"
                   "Error Diffusion: Floyd-Steinberg style noise (slower on big grids).",
    "dither_pattern": "Threshold pattern for ordered dithering. 'Custom Image' uses any grayscale image\n"
                      "of any resolution as your own dither style.",
    "dither_strength": "Dither blending amount. 0 = off, 1 = normal, >1 = exaggerated.",
    "dither_scale": "Size of each pattern cell in output pixels.",
    "dither_offset_x": "Shift the pattern horizontally.",
    "dither_offset_y": "Shift the pattern vertically.",
    "dither_kernel": "Error diffusion kernel.",
    "dither_serpentine": "Alternate scan direction each row (reduces directional artifacts).",
    "alpha_mode": "Keep: pixelated alpha.\nCutout: hard 0/1 alpha using the threshold (best for alpha-clip).\n"
                  "Force Opaque: ignore alpha.",
    "alpha_threshold": "Alpha threshold for Cutout mode.",
    "output_size": "Original Size: keep the texture resolution with blocky pixels.\n"
                   "Pixel Grid (True Res): downscale so 1 texel = 1 pixel (smallest file, use Nearest filter).\n"
                   "Pixel Grid x N: true res scaled up by an integer.\n"
                   "Source Size (Blockbench-safe): exactly the original texture's width x height, so the\n"
                   "texture drops back into Blockbench (or anything else) without disturbing UV mapping.",
    "output_mult": "Integer scale for 'Pixel Grid x N'.",
    "force_nearest": "Write the texture filter below into the glTF samplers (untick to keep the file's own).",
    "gltf_filter": "Nearest: crisp pixels in Godot. Linear: smooth bilinear filtering.\n"
                   "For the N64 look (3-point bilinear) use Nearest here plus the shader from\n"
                   "File > Export Godot N64 3-Point Shader.",
    "normal_mode": "Normal maps: pixelate (vectors averaged and renormalized) so shading matches the pixel grid.",
    "mr_mode": "Metallic/Roughness map handling.",
    "occlusion_mode": "Ambient occlusion map handling.",
    "emissive_mode": "Emissive map: pixelate only, or run the full color filter (palette + dither).",
    "aux_levels": "Levels per channel for 'Pixelate + Quantize' on non-color maps.",
    "working_res": "Resolution the texture is processed at (Pixel Size is measured at this resolution).\n"
                   "Auto: tiny Blockbench textures are upscaled to >= 256 px so effects have room;\n"
                   "big textures (e.g. 4096) are reduced to 1024 px so editing stays live.\n"
                   "Source: always use the original size (big textures will be slow).",
    "seamless": "Make the texture tile seamlessly (applied before everything else). Check with View > Tile 3x3.",
    "seamless_method": "Offset Blend: cross-fades each edge with the opposite side (keeps the look).\n"
                       "Mirror: mirrors into a 2x2 tile (always perfect, symmetric look).",
    "seamless_width": "Width of the blended border for Offset Blend (fraction of the texture).",
    "maps_source": "Generate maps from the Processed (pixelated) result - pixel-perfect bumps -\n"
                   "or from the Original (working-res) texture.",
    "maps_wrap": "Treat the texture as tiling when generating maps (keeps the maps seamless).",
    "height_source": "Which channel becomes height: brightness (Luminance), average, max RGB or alpha.",
    "height_contrast": "Height contrast.",
    "height_blur": "Blur (+) or sharpen (-) the height before computing normals/AO.",
    "height_invert": "Invert height (dark = raised).",
    "nm_enable": "Generate a tangent-space normal map from the height.",
    "nm_strength": "Normal map strength (bumpiness).",
    "nm_filter": "Gradient filter. Sobel: balanced. Scharr: more accurate/rotationally even. Prewitt: softer.",
    "nm_invert_r": "Flip the red (X) channel.",
    "nm_invert_g": "Flip the green (Y) channel. Godot/Blender/glTF use OpenGL (+Y);\n"
                   "tick this for DirectX-style normal maps (Unreal etc.).",
    "ao_map_enable": "Generate an ambient occlusion map from the height (cavities get darker).",
    "ao_map_strength": "AO strength.",
    "ao_map_radius": "AO spread in pixels.",
    "rough_enable": "Generate a roughness map from brightness.",
    "rough_base": "Average roughness (0 = glossy, 1 = matte).",
    "rough_contrast": "How much brightness changes roughness.",
    "rough_invert": "Invert the roughness map.",
    "embed_maps": "When saving a .glb, embed the generated normal / occlusion / roughness maps into the\n"
                  "material so Godot picks them up automatically. Images are saved as <name>_normal.png etc.",
    "blur_enable": "Blur the texture before everything else (pixelation, palette, dither).",
    "blur_amount": "How much to blur (0.5 = about 1% of the texture size, 1.0 = about 4%).",
    "blur_steps": "Gaussian steps: number of blur passes. More = smoother, closer to a true gaussian\n"
                  "(increases cost).",
    "blur_linear": "Blend in linear light (physically correct; bright colours don't get muddy at edges).",
    "blur_dither": "Add a tiny ordered dither to the result so smooth gradients don't band at 8 bits.",
    "blur_3d": "Blur across UV seams using the model's 3D surface (voxel/position-map blur), so faces that\n"
               "touch on the model blend even if they are far apart in the texture. Off = plain 2D blur.",
    "blur_normals": "Create blurred normals: also blur the generated normal map by the same amount.",
    "blur_alpha": "Keep Alpha: transparency stays crisp. Blur Alpha: transparency is blurred too.",
    "blur_mask_path": "Optional grayscale mask image (any size): white = blur, black = keep sharp.",
    "blur_mask_invert": "Invert the blur mask.",
    "lv_in_black": "Levels: mask input black point.",
    "lv_in_white": "Levels: mask input white point.",
    "lv_gamma": "Levels: mask gamma (midtones).",
    "lv_out_black": "Levels: minimum blur strength.",
    "lv_out_white": "Levels: maximum blur strength.",
    "fx_enable": "Generate surface detail from the model geometry so flat colors get texture:\n"
                 "edge highlights, edge wear, grunge noise, scratches, and dirt in corners.",
    "fx_seed": "Random seed for noise, wear and scratches.",
    "edge_width": "Width of edge effects, in final pixels.",
    "edge_highlight": "Brighten (or darken, if negative) convex edges - the classic pixel-art bevel highlight.",
    "edge_wear": "Chipped paint on convex edges revealing the Wear Color underneath.",
    "wear_breakup": "How irregular the wear is (0 = clean even band, 1 = noisy chips).",
    "wear_color": "Color revealed by edge wear and scratches (bare metal, raw wood, rust...).",
    "noise_amount": "Grunge: brightness variation from world-space noise (seamless across faces).",
    "noise_scale": "Size of grunge blotches, in final pixels.",
    "color_variation": "Subtle hue/saturation variation from noise.",
    "scratch_amount": "Random thin scratches in the Wear Color.",
    "dirt_amount": "Grime in concave corners, occluded areas and near the bottom.",
    "dirt_color": "Color of grime.",
    "dirt_height": "How much grime collects near the bottom of the model.",
    "bake": "Bake lighting into the color texture (for unlit materials or a hand-lit pixel-art look).\n"
            "Uses the model normals rasterized in UV space. Faces sharing UV space get the last face's light.",
    "light_type": "Directional: sun-like, even light per face.\nPoint: light falls off with distance, giving "
                  "gradients across flat faces (great with dithering).",
    "light_distance": "Point light distance from the model center (in model radii).",
    "light_falloff": "How quickly a point light fades with distance (more = stronger gradients).",
    "ambient_color": "Sky / ambient color for upward-facing surfaces - cool shadows are a classic look.",
    "ground_color": "Ambient color for downward-facing surfaces (bounce light from the ground).",
    "ao_amount": "Ambient occlusion: darkens crevices and contact areas (raytraced against the model).",
    "ao_distance": "How far AO looks for occluders (fraction of model size).",
    "ao_samples": "AO rays per sample point. More = smoother, slower (result is cached).",
    "shadow_amount": "Cast shadows from the light (raytraced).",
    "shadow_softness": "Soft shadow edges (0 = hard).",
    "spec_amount": "Specular highlight strength - gives shiny glints even on dark colors.",
    "spec_power": "Highlight tightness (higher = smaller, sharper glint).",
    "rim_amount": "Rim light on surfaces facing away from the viewer, in the sky color.",
    "height_gradient": "Lighten the top and darken the bottom of the model (classic retro trick).",
    "light_azimuth": "Light direction around the model (degrees).",
    "light_elevation": "Light height (degrees). 90 = straight down.",
    "light_intensity": "Light brightness.",
    "light_color": "Light color.",
    "ambient": "Ambient (shadow side) brightness.",
    "light_bands": "Number of hard toon shading bands (0 = smooth gradients).",
    "shadow_tint_amount": "Pushes shadows toward the sky color (hue-shifted shadows).",
}


class _WheelGuard(QObject):
    """Stops the mouse wheel from changing sliders/spin boxes/combos you are merely scrolling past.
    A control only takes wheel input after you click into it; otherwise the panel scrolls."""

    def __init__(self, scroll=None, parent=None):
        super().__init__(parent)
        self.scroll = scroll

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Wheel and not obj.hasFocus():
            if self.scroll is not None:
                QApplication.sendEvent(self.scroll.verticalScrollBar(), e)
            return True
        return False


def guard_wheel(root, scroll=None):
    g = _WheelGuard(scroll, root)
    root._wheel_guard = g
    for w in root.findChildren(QAbstractSpinBox) + root.findChildren(QSlider) + root.findChildren(QComboBox):
        w.setFocusPolicy(Qt.StrongFocus)
        w.installEventFilter(g)


# Go-To quick sliders: (label, setting, min, max, step, integer, settings switched on alongside, tooltip)
GOTOS = [
    ("Colors", "gen_count", 2, 256, 1, True, {"quant_mode": "Generate Palette"},
     "Number of colors. Switches quantization to Generate Palette (the palette is built from your texture)."),
    ("Pixel Size", "pixel_w", 1, 32, 1, True, {"pixelate": True, "size_mode": "Pixel Size"},
     "Size of one output pixel, in working-resolution texels. Bigger = chunkier."),
    ("Dither", "dither_strength", 0, 2, 0.01, False,
     {"dither_mode": lambda m: "Ordered (2-Color Blend)" if m == "None" else m},
     "How strongly colors are dithered together. Turns on 2-color ordered dithering if dithering was off."),
    ("Brightness", "brightness", -1, 1, 0.01, False, {}, "Overall brightness (before the palette)."),
    ("Contrast", "contrast", -1, 2, 0.01, False, {}, "Contrast (before the palette)."),
    ("Saturation", "saturation", -1, 2, 0.01, False, {}, "Color saturation (before the palette)."),
    ("Lighting", "light_intensity", 0, 3, 0.01, False, {"bake": True},
     "Strength of the baked light. Turns on the lighting bake (shadows, AO) for models."),
    ("Grunge", "noise_amount", 0, 1, 0.01, False, {"fx_enable": True},
     "World-space grunge noise. Turns on surface detail."),
    ("Dirt", "dirt_amount", 0, 1, 0.01, False, {"fx_enable": True},
     "Dirt in corners and creases. Turns on surface detail."),
    ("Edge Wear", "edge_wear", 0, 1, 0.01, False, {"fx_enable": True},
     "Chipped paint on outer edges. Turns on surface detail."),
]


class ControlPanel(QWidget):
    changed = Signal()
    exportPalette = Signal()
    paletteToLut = Signal()
    lockPalette = Signal(bool)
    sourcesChanged = Signal()
    lookApplied = Signal(str)

    def __init__(self, settings: PL.Settings, parent=None):
        super().__init__(parent)
        self.s = settings
        self._refreshers = []
        self._suspend = False
        self._stack_sized = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = self.scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget()
        self.vbox = QVBoxLayout(inner)
        self.vbox.setContentsMargins(6, 6, 6, 6)
        self.vbox.setSpacing(4)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self._build()
        guard_wheel(self, self.scroll)
        self.vbox.addStretch(1)

    # ------------------------------------------------------------------ binding helpers
    def _emit(self):
        if not self._suspend:
            self._sync_gotos()
            self.changed.emit()

    def _sync_gotos(self):
        """Go-To sliders mirror settings that also have their own control further down: keep them in step."""
        for r in getattr(self, "_goto_refreshers", []):
            r()

    def _goto(self, form, label, attr, lo, hi, step, integer, side, tip):
        """A quick slider that also switches on whatever its setting needs to have a visible effect."""
        w = SliderSpin(lo, hi, step, 2 if step >= 0.01 else 3, integer)
        w.setToolTip(tip)

        def changed(v):
            setattr(self.s, attr, int(v) if integer else float(v))
            for k, val in side.items():
                cur = getattr(self.s, k)
                if callable(val):
                    val = val(cur)
                if cur != val:
                    setattr(self.s, k, val)
            self.refresh()  # show the side effects in the full controls below
            self._emit()
        w.valueChanged.connect(changed)
        ref = (lambda: w.setValue(getattr(self.s, attr)))
        self._refreshers.append(ref)
        self._goto_refreshers.append(ref)
        lab = QLabel(label)
        lab.setToolTip(tip)
        form.addRow(lab, w)
        return w

    def _form(self, section):
        f = QFormLayout(section.body)
        f.setContentsMargins(8, 4, 4, 8)
        f.setLabelAlignment(Qt.AlignRight)
        return f

    def _row(self, form, label, w, attr=None):
        if attr and attr in TIPS:
            w.setToolTip(TIPS[attr])
        lab = QLabel(label)
        if attr and attr in TIPS:
            lab.setToolTip(TIPS[attr])
        form.addRow(lab, w)
        return lab

    def combo(self, form, label, attr, items):
        w = QComboBox()
        w.addItems(items)
        w.currentTextChanged.connect(lambda t: (setattr(self.s, attr, t), self._emit()))
        self._refreshers.append(lambda: w.setCurrentText(getattr(self.s, attr)))
        self._row(form, label, w, attr)
        return w

    def check(self, form, label, attr):
        w = QCheckBox()
        w.toggled.connect(lambda v: (setattr(self.s, attr, bool(v)), self._emit()))
        self._refreshers.append(lambda: w.setChecked(getattr(self.s, attr)))
        self._row(form, label, w, attr)
        return w

    def slider(self, form, label, attr, lo, hi, step=0.01, integer=False):
        w = SliderSpin(lo, hi, step, 2 if step >= 0.01 else 3, integer)
        w.valueChanged.connect(lambda v: (setattr(self.s, attr, int(v) if integer else float(v)), self._emit()))
        self._refreshers.append(lambda: w.setValue(getattr(self.s, attr)))
        self._row(form, label, w, attr)
        return w

    def spin(self, form, label, attr, lo, hi):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setKeyboardTracking(False)
        w.valueChanged.connect(lambda v: (setattr(self.s, attr, int(v)), self._emit()))
        self._refreshers.append(lambda: w.setValue(getattr(self.s, attr)))
        self._row(form, label, w, attr)
        return w

    def color(self, form, label, attr):
        w = ColorButton(getattr(self.s, attr))
        w.colorChanged.connect(lambda c: (setattr(self.s, attr, c), self._emit()))
        self._refreshers.append(lambda: w.set_color(getattr(self.s, attr)))
        self._row(form, label, w, attr)
        return w

    def path(self, form, label, attr, caption, filt):
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        le = QLineEdit()
        le.setReadOnly(True)
        b = QPushButton("...")
        b.setFixedWidth(28)
        h.addWidget(le, 1)
        h.addWidget(b)

        def browse():
            start = os.path.dirname(getattr(self.s, attr)) if getattr(self.s, attr) else ""
            p, _ = QFileDialog.getOpenFileName(self, caption, start, filt)
            if p:
                setattr(self.s, attr, p)
                le.setText(p)
                self._emit()
        b.clicked.connect(browse)
        self._refreshers.append(lambda: le.setText(getattr(self.s, attr)))
        self._row(form, label, box, attr)
        return box

    def refresh(self):
        """Push settings values into all widgets (after loading a preset)."""
        self._suspend = True
        for r in self._refreshers:
            r()
        self._update_visibility()
        self._suspend = False

    # ------------------------------------------------------------------ layout
    def _section(self, title, expanded=True):
        sec = Section(title, expanded)
        self.vbox.addWidget(sec)
        return sec, self._form(sec)

    def _build(self):
        # textures
        sec, f = self._section("Textures")
        self.tex_list = QListWidget()
        self.tex_list.setMaximumHeight(110)
        self.tex_list.setToolTip("Textures found in the file. Untick to leave a texture unchanged.")
        self.tex_list.itemChanged.connect(lambda *_: self.sourcesChanged.emit())
        f.addRow(self.tex_list)

        # looks: one-shot presets + go-to quick sliders
        sec, f = self._section("Looks")
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        shots = QWidget()
        sv = QVBoxLayout(shots)
        sv.setContentsMargins(0, 4, 0, 0)
        lb = QWidget()
        lh = QHBoxLayout(lb)
        lh.setContentsMargins(0, 0, 0, 0)
        self.look_combo = QComboBox()
        self.look_combo.addItems(list(LOOKS))
        self.look_combo.setToolTip("Complete styles for flat-color models: surface detail + lighting + palette + "
                                   "dither.\nApply one, then fine-tune with Go-Tos or any setting below.")
        self.look_combo.currentTextChanged.connect(lambda n: self.look_desc.setText(LOOK_NOTES.get(n, "")))
        ab = QPushButton("Apply")
        ab.clicked.connect(self._apply_look)
        lh.addWidget(self.look_combo, 1)
        lh.addWidget(ab)
        sv.addWidget(lb)
        self.look_desc = QLabel(LOOK_NOTES.get(self.look_combo.currentText(), ""))
        self.look_desc.setWordWrap(True)
        self.look_desc.setStyleSheet("color: #9aa0aa;")
        sv.addWidget(self.look_desc)
        tabs.addTab(shots, "One-Shots")
        goto = QWidget()
        gf = QFormLayout(goto)
        gf.setContentsMargins(0, 4, 0, 0)
        gf.setLabelAlignment(Qt.AlignRight)
        self._goto_refreshers = []
        for label, attr, lo, hi, step, integer, side, tip in GOTOS:
            self._goto(gf, label, attr, lo, hi, step, integer, side, tip)
        tabs.addTab(goto, "Go-Tos")
        f.addRow(tabs)

        # pixelate
        sec, f = self._section("Pixelate")
        self.combo(f, "Working Res", "working_res", PL.WORKING_RES_OPTIONS)
        self.check(f, "Enabled", "pixelate")
        self.w_size_mode = self.combo(f, "Size Mode", "size_mode", PL.SIZE_MODES)
        self.w_pw = self.spin(f, "Pixel Size X", "pixel_w", 1, 256)
        self.w_ph = self.spin(f, "Pixel Size Y", "pixel_h", 1, 256)
        self.w_gw = self.spin(f, "Grid X", "grid_w", 1, 4096)
        self.w_gh = self.spin(f, "Grid Y", "grid_h", 1, 4096)
        self.check(f, "Square Pixels", "lock_square")
        self.w_resample = self.combo(f, "Pixelate Style", "resample", PL.RESAMPLE_MODES)
        self.w_soft = self.slider(f, "Softness", "softness", 0, 1)
        self.w_lthr = self.slider(f, "Line Threshold", "line_threshold", 0.05, 0.5)
        self.grid_info = QLabel("")
        self.grid_info.setStyleSheet("color:#9ab;")
        f.addRow("", self.grid_info)

        # texture editing
        sec, f = self._section("Seamless Tiling", expanded=False)
        self.check(f, "Make Seamless", "seamless")
        self.combo(f, "Method", "seamless_method", TM.SEAMLESS_METHODS)
        self.w_seam_w = self.slider(f, "Blend Width", "seamless_width", 0.02, 0.5)

        # blur
        sec, f = self._section("Blur", expanded=False)
        self.check(f, "Enabled", "blur_enable")
        self.slider(f, "Blur Amount", "blur_amount", 0, 1)
        self.slider(f, "Gaussian Steps", "blur_steps", 1, 8, 1, True)
        self.check(f, "Blur In Linear Space", "blur_linear")
        self.check(f, "Dither Output", "blur_dither")
        self.check(f, "Blur Across Seams (3D)", "blur_3d")
        self.check(f, "Create Blurred Normals", "blur_normals")
        self.combo(f, "Alpha Behavior", "blur_alpha", ["Keep Alpha", "Blur Alpha"])
        self.path(f, "Blur Mask", "blur_mask_path", "Blur mask (grayscale image)",
                  "Images (*.png *.jpg *.jpeg *.bmp *.tga *.webp);;All files (*)")
        clr = QPushButton("Clear Mask")
        clr.clicked.connect(lambda: (setattr(self.s, "blur_mask_path", ""), self.refresh(), self._emit()))
        f.addRow("", clr)
        self.check(f, "Invert Mask", "blur_mask_invert")
        lv = QLabel("Levels (mask)")
        lv.setStyleSheet("color:#9ab; margin-top:4px;")
        f.addRow(lv)
        self.slider(f, "In Black", "lv_in_black", 0, 1)
        self.slider(f, "In White", "lv_in_white", 0, 1)
        self.slider(f, "Gamma", "lv_gamma", 0.1, 4)
        self.slider(f, "Out Black", "lv_out_black", 0, 1)
        self.slider(f, "Out White", "lv_out_white", 0, 1)

        # adjustments
        sec, f = self._section("Color Adjustments", expanded=False)
        self.slider(f, "Brightness", "brightness", -1, 1)
        self.slider(f, "Contrast", "contrast", -1, 2)
        self.slider(f, "Saturation", "saturation", -1, 2)
        self.slider(f, "Hue Shift", "hue_shift", -180, 180, 1)
        self.slider(f, "Gamma", "gamma", 0.2, 3)
        rb = QPushButton("Reset Adjustments")
        rb.clicked.connect(self._reset_adjust)
        f.addRow("", rb)

        # quantization
        sec, f = self._section("Quantization")
        self.w_qmode = self.combo(f, "Mode", "quant_mode", PL.QUANT_MODES)
        self.qstack = QStackedWidget()
        f.addRow(self.qstack)
        self.qstack.addWidget(QWidget())  # None
        # per channel
        pc = QWidget()
        pf = QFormLayout(pc)
        pf.setContentsMargins(0, 0, 0, 0)
        self.check(pf, "Link Channels", "link_bits")
        self.slider(pf, "Red Bits", "bits_r", 1, 8, 1, True)
        self.w_bg = self.slider(pf, "Green Bits", "bits_g", 1, 8, 1, True)
        self.w_bb = self.slider(pf, "Blue Bits", "bits_b", 1, 8, 1, True)
        self.qstack.addWidget(pc)
        # lut
        lut = QWidget()
        lf = QFormLayout(lut)
        lf.setContentsMargins(0, 0, 0, 0)
        self.w_lut_src = self.combo(lf, "Source", "lut_source", ["Preset", "File"])
        self.w_lut_preset = self.combo(lf, "Preset", "lut_preset", list(P.PRESETS))
        self.w_lut_path = self.path(lf, "Palette File", "lut_path", "Load palette / LUT", P.PALETTE_FILTER)
        self.combo(lf, "Apply Color Space", "map_space", COLOR_SPACES)
        self.w_map_lw1 = self.slider(lf, "Luma Weight", "map_luma_weight", 0.1, 4)
        self.qstack.addWidget(lut)
        # generate
        gen = QWidget()
        gf = QFormLayout(gen)
        gf.setContentsMargins(0, 0, 0, 0)
        self.slider(gf, "Colors", "gen_count", 2, 256, 1, True)
        self.combo(gf, "Initialize", "gen_init", P.INIT_MODES)
        self.slider(gf, "Iterations", "gen_iterations", 0, 50, 1, True)
        self.combo(gf, "Generate Space", "gen_space", COLOR_SPACES)
        self.w_gen_lw = self.slider(gf, "Gen Luma Weight", "gen_luma_weight", 0.1, 4)
        seed_box = QWidget()
        sh = QHBoxLayout(seed_box)
        sh.setContentsMargins(0, 0, 0, 0)
        self.w_seed = QSpinBox()
        self.w_seed.setRange(0, 999999)
        self.w_seed.setToolTip(TIPS["gen_seed"])
        self.w_seed.valueChanged.connect(lambda v: (setattr(self.s, "gen_seed", int(v)), self._emit()))
        self._refreshers.append(lambda: self.w_seed.setValue(self.s.gen_seed))
        rnd = QPushButton("Shuffle")
        rnd.clicked.connect(lambda: self.w_seed.setValue((self.s.gen_seed * 7919 + 13) % 999983))
        sh.addWidget(self.w_seed, 1)
        sh.addWidget(rnd)
        self._row(gf, "Seed", seed_box, "gen_seed")
        self.combo(gf, "Sort", "gen_sort", P.SORT_MODES)
        self.check(gf, "Shared Palette", "gen_shared")
        self.combo(gf, "Apply Color Space", "map_space", COLOR_SPACES)
        self.w_map_lw2 = self.slider(gf, "Apply Luma Weight", "map_luma_weight", 0.1, 4)
        self.w_lock = QCheckBox("Lock palette (stop regenerating)")
        self.w_lock.setToolTip("Freeze the current generated palette so tweaking other settings doesn't change it.")
        self.w_lock.toggled.connect(self.lockPalette.emit)
        gf.addRow("", self.w_lock)
        self.qstack.addWidget(gen)

        self.pal_strip = PaletteStrip()
        f.addRow(self.pal_strip)
        self.pal_info = QLabel("")
        self.pal_info.setStyleSheet("color:#9ab;")
        f.addRow(self.pal_info)
        pb = QWidget()
        ph = QHBoxLayout(pb)
        ph.setContentsMargins(0, 0, 0, 0)
        b1 = QPushButton("Export Palette / LUT...")
        b1.setToolTip("Save the active palette as a 256x1 LUT PNG (or .hex/.gpl/.pal) to reuse it across assets.")
        b1.clicked.connect(self.exportPalette.emit)
        b2 = QPushButton("Use as LUT")
        b2.setToolTip("Save the generated palette and switch to Lookup Table mode using it,\n"
                      "so every asset you process shares exactly these colors.")
        b2.clicked.connect(self.paletteToLut.emit)
        ph.addWidget(b1)
        ph.addWidget(b2)
        f.addRow(pb)

        # dither
        sec, f = self._section("Dither")
        self.combo(f, "Mode", "dither_mode", D.DITHER_MODES)
        self.w_dpat = self.combo(f, "Pattern", "dither_pattern", D.ORDERED_PATTERNS)
        self.w_dcustom = self.path(f, "Custom Pattern", "dither_custom_path", "Load dither pattern image",
                                   "Images (*.png *.jpg *.bmp *.tga *.webp);;All files (*)")
        self.w_dstr = self.slider(f, "Strength", "dither_strength", 0, 2)
        self.w_dscale = self.slider(f, "Pattern Scale", "dither_scale", 1, 8, 1, True)
        self.w_dox = self.spin(f, "Offset X", "dither_offset_x", 0, 63)
        self.w_doy = self.spin(f, "Offset Y", "dither_offset_y", 0, 63)
        self.w_dkern = self.combo(f, "Kernel", "dither_kernel", D.DIFFUSION_KERNELS)
        self.w_dserp = self.check(f, "Serpentine", "dither_serpentine")

        # alpha / output
        sec, f = self._section("Alpha & Output")
        self.combo(f, "Alpha", "alpha_mode", PL.ALPHA_MODES)
        self.w_athr = self.slider(f, "Alpha Threshold", "alpha_threshold", 0, 1)
        self.combo(f, "Output Size", "output_size", PL.OUTPUT_SIZES)
        self.w_omult = self.slider(f, "Multiplier", "output_mult", 1, 16, 1, True)
        self.check(f, "Write Texture Filter", "force_nearest")
        self.combo(f, "GLB Texture Filter", "gltf_filter", ["Nearest", "Linear (Bilinear)"])

        # generated maps
        sec, f = self._section("Generated Maps (Normal / Height / AO / Roughness)", expanded=False)
        self.combo(f, "Generate From", "maps_source", ["Processed", "Original"])
        self.check(f, "Tileable", "maps_wrap")
        self.combo(f, "Height From", "height_source", TM.HEIGHT_SOURCES)
        self.slider(f, "Height Contrast", "height_contrast", -1, 3)
        self.slider(f, "Blur / Sharp", "height_blur", -5, 10, 0.1)
        self.check(f, "Invert Height", "height_invert")
        self.check(f, "Normal Map", "nm_enable")
        self.slider(f, "Strength", "nm_strength", 0.1, 20, 0.1)
        self.combo(f, "Filter", "nm_filter", TM.NORMAL_FILTERS)
        self.check(f, "Invert R", "nm_invert_r")
        self.check(f, "Invert G (DirectX)", "nm_invert_g")
        self.check(f, "AO Map", "ao_map_enable")
        self.slider(f, "AO Strength", "ao_map_strength", 0, 4)
        self.slider(f, "AO Radius", "ao_map_radius", 0.5, 32, 0.5)
        self.check(f, "Roughness Map", "rough_enable")
        self.slider(f, "Base Roughness", "rough_base", 0, 1)
        self.slider(f, "Roughness Contrast", "rough_contrast", -2, 2)
        self.check(f, "Invert Roughness", "rough_invert")
        self.check(f, "Embed in GLB", "embed_maps")
        hint = QLabel("View maps: toolbar 'Show:'. The 3D preview uses the normal map when Lit Preview is on.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#9ab;")
        f.addRow(hint)

        # other channels
        sec, f = self._section("Other Channels (Normal / ORM / Emissive)", expanded=False)
        self.combo(f, "Normal", "normal_mode", ["Off", "Pixelate"])
        self.combo(f, "Metal/Rough", "mr_mode", PL.AUX_MODES)
        self.combo(f, "Occlusion", "occlusion_mode", PL.AUX_MODES)
        self.combo(f, "Emissive", "emissive_mode", PL.EMISSIVE_MODES)
        self.slider(f, "Quantize Levels", "aux_levels", 2, 64, 1, True)

        # surface detail
        sec, f = self._section("Surface Detail (for Flat Colors)", expanded=False)
        self.check(f, "Enabled", "fx_enable")
        self.slider(f, "Edge Width", "edge_width", 0.5, 6, 0.1)
        self.slider(f, "Edge Highlight", "edge_highlight", -1, 1)
        self.slider(f, "Edge Wear", "edge_wear", 0, 1)
        self.slider(f, "Wear Breakup", "wear_breakup", 0, 1)
        self.color(f, "Wear Color", "wear_color")
        self.slider(f, "Grunge", "noise_amount", 0, 1)
        self.slider(f, "Grunge Scale", "noise_scale", 0.5, 16, 0.1)
        self.slider(f, "Color Variation", "color_variation", 0, 1)
        self.slider(f, "Scratches", "scratch_amount", 0, 2)
        self.slider(f, "Dirt", "dirt_amount", 0, 1)
        self.color(f, "Dirt Color", "dirt_color")
        self.slider(f, "Dirt Near Ground", "dirt_height", 0, 1)
        self.spin(f, "Seed", "fx_seed", 0, 99999)
        self.fx_note = QLabel("Plain image: edges come from color boundaries, grime from darker areas.")
        self.fx_note.setStyleSheet("color:#9ab;")
        self.fx_note.setWordWrap(True)
        f.addRow(self.fx_note)

        # lighting bake
        sec, f = self._section("Lighting Bake", expanded=False)
        self.check(f, "Enabled", "bake")
        self.combo(f, "Light Type", "light_type", ["Directional", "Point"])
        self.slider(f, "Azimuth", "light_azimuth", -180, 180, 1)
        self.slider(f, "Elevation", "light_elevation", -90, 90, 1)
        self.w_ldist = self.slider(f, "Distance", "light_distance", 0.3, 8)
        self.w_lfall = self.slider(f, "Falloff", "light_falloff", 0, 3)
        self.slider(f, "Intensity", "light_intensity", 0, 3)
        self.color(f, "Light Color", "light_color")
        self.slider(f, "Ambient", "ambient", 0, 1.5)
        self.color(f, "Sky Color", "ambient_color")
        self.color(f, "Ground Color", "ground_color")
        self.slider(f, "Occlusion (AO)", "ao_amount", 0, 1)
        self.slider(f, "AO Distance", "ao_distance", 0.02, 1)
        self.slider(f, "AO Samples", "ao_samples", 4, 64, 1, True)
        self.slider(f, "Shadows", "shadow_amount", 0, 1)
        self.slider(f, "Shadow Softness", "shadow_softness", 0, 0.3)
        self.slider(f, "Specular", "spec_amount", 0, 2)
        self.slider(f, "Shininess", "spec_power", 1, 128, 1)
        self.slider(f, "Rim Light", "rim_amount", 0, 1)
        self.slider(f, "Height Gradient", "height_gradient", -1, 1)
        self.slider(f, "Toon Bands", "light_bands", 0, 8, 1, True)
        self.slider(f, "Shadow Tint", "shadow_tint_amount", 0, 1)
        self.bake_note = QLabel("Plain image: lit as a flat surface, with bumps from its brightness (no cast shadows).")
        self.bake_note.setStyleSheet("color:#9ab;")
        self.bake_note.setWordWrap(True)
        f.addRow(self.bake_note)

        self.changed.connect(self._update_visibility)
        self.refresh()

    def _apply_look(self):
        apply_look(self.s, self.look_combo.currentText())
        self.refresh()
        self.lookApplied.emit(self.look_combo.currentText())
        self._emit()

    def _reset_adjust(self):
        d = PL.Settings()
        for a in ("brightness", "contrast", "saturation", "hue_shift", "gamma"):
            setattr(self.s, a, getattr(d, a))
        self.refresh()
        self._emit()

    def _update_visibility(self):
        s = self.s
        grid = s.size_mode == "Grid Resolution"
        rows = [(self.w_pw, not grid), (self.w_ph, not grid and not s.lock_square), (self.w_gw, grid),
                (self.w_gh, grid and not s.lock_square), (self.w_soft, s.resample == "Nearest Softer"),
                (self.w_lthr, s.resample == PL.KEEP_LINES)]
        qi = PL.QUANT_MODES.index(s.quant_mode) if s.quant_mode in PL.QUANT_MODES else 0
        if qi != self.qstack.currentIndex() or not self._stack_sized:
            self._stack_sized = True
            self.qstack.setCurrentIndex(qi)
            for i in range(self.qstack.count()):  # stack height follows the visible page only
                pol = QSizePolicy.Preferred if i == qi else QSizePolicy.Ignored
                self.qstack.widget(i).setSizePolicy(QSizePolicy.Preferred, pol)
            self.qstack.adjustSize()
            if not self._suspend:  # shared fields (apply space) appear on several pages
                self.refresh()
                return
        self.w_bg.setEnabled(not s.link_bits)
        self.w_bb.setEnabled(not s.link_bits)
        lab_spaces = ("CIELAB", "Oklab")
        rows += [(self.w_lut_preset, s.lut_source == "Preset"), (self.w_lut_path, s.lut_source == "File"),
                 (self.w_map_lw1, s.map_space in lab_spaces), (self.w_map_lw2, s.map_space in lab_spaces),
                 (self.w_gen_lw, s.gen_space in lab_spaces)]
        ordered = s.dither_mode in ("Ordered", "Ordered (2-Color Blend)")
        diff = s.dither_mode == "Error Diffusion"
        rows += [(self.w_dpat, ordered), (self.w_dcustom, ordered and s.dither_pattern == "Custom Image"),
                 (self.w_dstr, s.dither_mode != "None"), (self.w_dscale, ordered), (self.w_dox, ordered),
                 (self.w_doy, ordered), (self.w_dkern, diff), (self.w_dserp, diff),
                 (self.w_athr, s.alpha_mode == "Cutout (Threshold)"),
                 (self.w_seam_w, s.seamless_method == "Offset Blend"),
                 (self.w_ldist, s.light_type == "Point"), (self.w_lfall, s.light_type == "Point"), (self.w_omult, s.output_size == "Pixel Grid x N")]
        for w, vis in rows:
            self._set_row_visible(w, vis)

    @staticmethod
    def _set_row_visible(w, vis):
        form = w.parentWidget().layout() if w.parentWidget() else None
        if isinstance(form, QFormLayout):
            form.setRowVisible(w, vis)
        else:
            w.setVisible(vis)

    # ------------------------------------------------------------------ data from main window
    def set_sources(self, sources):
        self.tex_list.blockSignals(True)
        self.tex_list.clear()
        for src in sources:
            h, w = src.rgba.shape[:2]
            it = QListWidgetItem(f"{src.name}   [{src.role}]  {w}x{h}")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if src.enabled else Qt.Unchecked)
            it.setData(Qt.UserRole, src.index)
            self.tex_list.addItem(it)
        self.tex_list.blockSignals(False)

    def enabled_sources(self):
        out = {}
        for i in range(self.tex_list.count()):
            it = self.tex_list.item(i)
            out[it.data(Qt.UserRole)] = it.checkState() == Qt.Checked
        return out

    def set_palette(self, pal, colors_used=None):
        self.pal_strip.set_palette(pal)
        txt = "" if pal is None else f"Palette: {len(pal)} colors"
        if colors_used is not None:
            txt += ("   |   " if txt else "") + f"Used in output: {colors_used}"
        self.pal_info.setText(txt)

    def set_grid_info(self, text):
        self.grid_info.setText(text)
