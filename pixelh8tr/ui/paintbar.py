"""Paint toolbar: pixel-art icon buttons for the tools plus the active tool's options.
Sits at the top-left of the view area and drives painting in both the 3D and Texture views."""
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor
from PySide6.QtWidgets import (QHBoxLayout, QToolButton, QButtonGroup, QLabel, QSpinBox, QComboBox, QCheckBox,
                               QColorDialog, QFrame)

from .. import paint as PT
from .. import dither as D
from .widgets import SliderSpin

# 12x12 pixel-art icons: '.' transparent, letters = palette colors
_ICON_COLORS = {"k": "#1b1b1f", "w": "#f2f2f2", "y": "#f2c14e", "o": "#d9774a", "g": "#8a8f98", "b": "#5aa9e6",
                "r": "#e05d5d", "p": "#f4a6b8", "d": "#3a3d46", "l": "#c8ccd4"}
_ICONS = {
    "navigate": ["....kk......", "...kwwk.....", "...kwwk.....", "...kwwkkk...", "...kwwkwwkk.",
                 "kk.kwwkwwkwk", "kwkkwwwwwkwk", ".kwwwwwwwwwk", "..kwwwwwwwk.", "..kwwwwwwwk.",
                 "...kwwwwwk..", "...kkkkkkk.."],
    "pencil": ["........kk..", ".......kppk.", "......kyykk.", ".....kyyyk..", "....kyyyk...",
               "...kyyyk....", "..kyyyk.....", ".kooyk......", ".klook......", "kkllk.......",
               "kkkk........", "............"],
    "dither": ["kkkkkkkkkkkk", "kw.w.w.w.w.k", "k.w.w.w.w.wk", "kw.w.w.w.w.k", "k.w.w.w.w.wk",
               "kw.w.w.w.w.k", "k.w.w.w.w.wk", "kw.w.w.w.w.k", "k.w.w.w.w.wk", "kw.w.w.w.w.k",
               "k.w.w.w.w.wk", "kkkkkkkkkkkk"],
    "bucket": [".....kk.....", "....kllk....", "...klllkk...", "..klllllkb..", ".klllllllkb.",
               "kllllllllkbb", ".klllllllkbb", "..klllllk.bb", "...klllk..bb", "....klk...b.",
               ".....k......", "............"],
    "eraser": ["............", "......kkkk..", ".....kppppk.", "....kppppppk", "...kppppppk.",
               "..kwwkpppk..", ".kwwwwkpk...", "kwwwwwwk....", ".kwwwwk.....", "..kkkk......",
               "............", "kkkkkkkkkkkk"],
    "picker": ["........kkk.", ".......kgggk", "......kgggk.", ".....kkgggk.", "....kbkkkk..",
               "...kbbk.....", "..kbbk......", ".kbbk.......", ".kbk........", "kkk.........",
               "kk..........", "............"],
}
_TIPS = {
    "navigate": "Navigate (Esc): orbit/zoom only, no painting",
    "pencil": "Pencil (B): paint pixels. Size is in final pixels. Alt+click picks a color.",
    "dither": "Dither brush (D): paints a dither pattern. Alt modes: Blur, Randomize.",
    "bucket": "Fill bucket (G): connected color, face, same color, or the whole model",
    "eraser": "Eraser (E): removes paint from the active layer (shows the filtered result again)",
    "picker": "Color picker (I): pick the color under the cursor",
}
_KEYS = {"navigate": Qt.Key_Escape, "pencil": Qt.Key_B, "dither": Qt.Key_D, "bucket": Qt.Key_G,
         "eraser": Qt.Key_E, "picker": Qt.Key_I}


def pixel_icon(name, scale=2):
    rows = _ICONS[name]
    pm = QPixmap(12 * scale, 12 * scale)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in _ICON_COLORS:
                p.fillRect(x * scale, y * scale, scale, scale, QColor(_ICON_COLORS[ch]))
    p.end()
    return QIcon(pm)


class ColorSwatch(QToolButton):
    colorChanged = Signal(tuple)

    def __init__(self, rgba, tip, parent=None):
        super().__init__(parent)
        self.setFixedSize(26, 26)
        self.setToolTip(tip)
        self.set_rgba(rgba)
        self.clicked.connect(self._pick)

    def set_rgba(self, rgba):
        self.rgba = tuple(int(v) for v in rgba)
        r, g, b, a = self.rgba
        self.setStyleSheet(f"QToolButton {{ background: rgba({r},{g},{b},{a}); border: 2px solid #111; }}")

    def _pick(self):
        c = QColorDialog.getColor(QColor(*self.rgba), self, "Paint color", QColorDialog.ShowAlphaChannel)
        if c.isValid():
            self.set_rgba((c.red(), c.green(), c.blue(), c.alpha()))
            self.colorChanged.emit(self.rgba)


class PaintBar(QFrame):
    toolChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("paintBar")
        self.setStyleSheet("#paintBar { background:#25272d; border-bottom:1px solid #111; }"
                           "QToolButton:checked { background:#d9774a; border-radius:3px; }")
        self.opt = dict(tool="navigate", size=1, shape="Square", opacity=1.0, color=(220, 60, 60, 255),
                        color2=(20, 20, 24, 255), dither_mode="Dither", density=0.5, pattern="Bayer 4x4",
                        two_color=False, fill_mode="Connected Color", tolerance=0.0, bucket_dither=False,
                        layer="over")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.setSpacing(3)
        self.group = QButtonGroup(self)
        self.buttons = {}
        for name in PT.TOOLS:
            b = QToolButton()
            b.setIcon(pixel_icon(name))
            b.setIconSize(QSize(24, 24))
            b.setCheckable(True)
            b.setToolTip(_TIPS[name])
            b.setAutoRaise(True)
            self.group.addButton(b)
            self.buttons[name] = b
            b.clicked.connect(lambda _=False, n=name: self.set_tool(n))
            lay.addWidget(b)
        self.buttons["navigate"].setChecked(True)
        lay.addSpacing(6)
        self.sw1 = ColorSwatch(self.opt["color"], "Primary color (click to change). Alt+click on the model picks.")
        self.sw2 = ColorSwatch(self.opt["color2"], "Secondary color (used by the 2-color dither)")
        self.sw1.colorChanged.connect(lambda c: self.opt.__setitem__("color", c))
        self.sw2.colorChanged.connect(lambda c: self.opt.__setitem__("color2", c))
        swap = QToolButton()
        swap.setText("⇄")
        swap.setToolTip("Swap primary / secondary (X)")
        swap.clicked.connect(self.swap_colors)
        lay.addWidget(self.sw1)
        lay.addWidget(swap)
        lay.addWidget(self.sw2)
        lay.addSpacing(6)

        # ---- per tool options
        self.size = self._spin("Size", 1, 64, self.opt["size"], "size",
                               "Brush size in final pixels ([ and ] to change)")
        self.shape = self._combo("", PT.SHAPES, "shape", "Brush shape")
        self.opacity = self._slider("Opacity", 0.05, 1.0, "opacity", 0.05, "Paint opacity")
        self.dmode = self._combo("Mode", PT.DITHER_MODES, "dither_mode",
                                 "Dither: ordered pattern. Blur: soften pixels. Randomize: jitter brightness.")
        self.density = self._slider("Density", 0.0, 1.0, "density", 0.05,
                                    "Dither: fraction of pixels painted. Randomize: amount.")
        self.pattern = self._combo("", D.ORDERED_PATTERNS[:8], "pattern", "Dither pattern")
        self.two = self._check("2-Color", "two_color", "Fill the gaps with the secondary color instead of "
                                                       "leaving the existing pixels")
        self.fill = self._combo("Fill", PT.FILL_MODES, "fill_mode", "Bucket fill mode")
        self.tol = self._slider("Tolerance", 0.0, 0.5, "tolerance", 0.01, "How different a color may be and still "
                                                                          "count as 'the same' for filling")
        self.bdither = self._check("Dither Fill", "bucket_dither", "Fill with the dither pattern")
        self.layer = self._combo("Layer", ["Over Filter", "Under Filter"], None,
                                 "Over Filter: paint exact pixels on top of the result.\n"
                                 "Under Filter: paint into the texture before the filter, so lighting,\n"
                                 "pixelation, palette and dither apply to your paint.")
        self.layer[1].currentTextChanged.connect(
            lambda t: self.opt.__setitem__("layer", "over" if t.startswith("Over") else "under"))
        self.groups = {
            "navigate": [], "picker": [],
            "pencil": [self.size, self.shape, self.opacity, self.layer],
            "dither": [self.size, self.shape, self.opacity, self.dmode, self.density, self.pattern, self.two,
                       self.layer],
            "bucket": [self.fill, self.tol, self.opacity, self.bdither, self.density, self.pattern, self.two,
                       self.layer],
            "eraser": [self.size, self.shape, self.opacity, self.layer],
        }
        self.all_opts = [self.size, self.shape, self.opacity, self.dmode, self.density, self.pattern, self.two,
                         self.fill, self.tol, self.bdither, self.layer]
        for w in self.all_opts:
            for x in w:
                lay.addWidget(x)
        self.dmode[1].currentTextChanged.connect(lambda *_: self._refresh_opts())
        self.bdither[0].toggled.connect(lambda *_: self._refresh_opts())
        lay.addStretch(1)
        self.hint = QLabel("")
        self.hint.setStyleSheet("color:#9ab;")
        lay.addWidget(self.hint)
        self._refresh_opts()
        from .controls import guard_wheel
        guard_wheel(self)

    # ------------------------------------------------------------------ option widgets (label, widget)
    def _lab(self, text, tip):
        l = QLabel(text)
        l.setToolTip(tip)
        l.setStyleSheet("color:#bbb; margin-left:6px;")
        return l

    def _spin(self, label, lo, hi, val, key, tip):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setValue(val)
        w.setToolTip(tip)
        w.valueChanged.connect(lambda v: self.opt.__setitem__(key, int(v)))
        return (self._lab(label, tip), w)

    def _combo(self, label, items, key, tip):
        w = QComboBox()
        w.addItems(list(items))
        w.setToolTip(tip)
        if key:
            w.setCurrentText(self.opt[key])
            w.currentTextChanged.connect(lambda t: self.opt.__setitem__(key, t))
        return (self._lab(label, tip), w) if label else (w,)

    def _slider(self, label, lo, hi, key, step, tip):
        w = SliderSpin(lo, hi, step, 2)
        w.setValue(self.opt[key])
        w.setFixedWidth(150)
        w.setToolTip(tip)
        w.valueChanged.connect(lambda v: self.opt.__setitem__(key, float(v)))
        return (self._lab(label, tip), w)

    def _check(self, label, key, tip):
        w = QCheckBox(label)
        w.setToolTip(tip)
        w.setChecked(self.opt[key])
        w.toggled.connect(lambda v: self.opt.__setitem__(key, bool(v)))
        return (w,)

    def _refresh_opts(self):
        show = self.groups.get(self.opt["tool"], [])
        dm = self.opt.get("dither_mode")
        for w in self.all_opts:
            vis = w in show
            if w in (self.pattern, self.two) and self.opt["tool"] == "dither" and dm != "Dither":
                vis = False
            if w in (self.density, self.pattern, self.two) and self.opt["tool"] == "bucket" and \
                    not self.opt.get("bucket_dither"):
                vis = False
            for x in w:
                x.setVisible(vis)
        hints = {"navigate": "Left-drag orbit / pan, wheel zoom",
                 "picker": "Click to pick a color",
                 "bucket": "Click to fill",
                 "pencil": "Left: paint   Right-drag: orbit   Alt+click: pick color   [ ]: size",
                 "dither": "Left: paint   Right-drag: orbit   Alt+click: pick color   [ ]: size",
                 "eraser": "Left: erase   Right-drag: orbit   [ ]: size"}
        self.hint.setText(hints.get(self.opt["tool"], ""))

    # ------------------------------------------------------------------ api
    def set_tool(self, name):
        self.opt["tool"] = name
        self.buttons[name].setChecked(True)
        self._refresh_opts()
        self.toolChanged.emit(name)

    def painting(self):
        return self.opt["tool"] != "navigate"

    def set_color(self, rgba):
        self.sw1.set_rgba(rgba)
        self.opt["color"] = tuple(rgba)

    def swap_colors(self):
        a, b = self.opt["color"], self.opt["color2"]
        self.sw1.set_rgba(b)
        self.sw2.set_rgba(a)
        self.opt["color"], self.opt["color2"] = b, a

    def bump_size(self, d):
        self.size[1].setValue(max(1, self.size[1].value() + d))

    def options(self):
        # refresh dependent visibility (dither mode / bucket dither may have changed)
        self._refresh_opts()
        return dict(self.opt)
