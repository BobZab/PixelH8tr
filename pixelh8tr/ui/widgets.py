"""Reusable widgets: slider+spin, collapsible sections, color button, palette strip, 2D texture view."""
import numpy as np
from PySide6.QtCore import Qt, Signal, QRectF, QPointF
from PySide6.QtGui import QImage, QPainter, QColor, QPen, QBrush, QPixmap
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QSlider, QDoubleSpinBox, QSpinBox, QToolButton,
                               QColorDialog, QPushButton, QSizePolicy, QApplication, QToolTip)


def np_to_qimage(rgba):
    rgba = np.ascontiguousarray(rgba)
    h, w = rgba.shape[:2]
    return QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


class SliderSpin(QWidget):
    valueChanged = Signal(float)

    def __init__(self, lo, hi, step=0.01, decimals=2, integer=False, parent=None):
        super().__init__(parent)
        self.integer = integer
        self.scale = 1 if integer else 1 / step
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(round(lo * self.scale)), int(round(hi * self.scale)))
        if integer:
            self.spin = QSpinBox()
            self.spin.setRange(int(lo), int(hi))
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(decimals)
            self.spin.setSingleStep(step)
            self.spin.setRange(lo, hi)
        self.spin.setFixedWidth(68)
        self.spin.setKeyboardTracking(False)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self._block = False

    def _from_slider(self, v):
        if self._block:
            return
        self._block = True
        self.spin.setValue(v / self.scale if not self.integer else v)
        self._block = False
        self.valueChanged.emit(self.value())

    def _from_spin(self, v):
        if self._block:
            return
        self._block = True
        self.slider.setValue(int(round(v * self.scale)))
        self._block = False
        self.valueChanged.emit(self.value())

    def value(self):
        return int(self.spin.value()) if self.integer else float(self.spin.value())

    def setValue(self, v):
        self._block = True
        self.spin.setValue(v)
        self.slider.setValue(int(round(v * self.scale)))
        self._block = False


class Section(QWidget):
    """Collapsible titled section."""

    def __init__(self, title, expanded=True, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.btn = QToolButton()
        self.btn.setText(title.replace("&", "&&"))  # '&' would otherwise become a mnemonic underline
        self.btn.setCheckable(True)
        self.btn.setChecked(expanded)
        self.btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn.setObjectName("sectionHeader")
        self.body = QWidget()
        self.body.setVisible(expanded)
        lay.addWidget(self.btn)
        lay.addWidget(self.body)
        self.btn.toggled.connect(self._toggle)

    def _toggle(self, on):
        self.btn.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)


class ColorButton(QPushButton):
    colorChanged = Signal(str)

    def __init__(self, hexcolor="#ffffff", parent=None):
        super().__init__(parent)
        self.setFixedHeight(22)
        self.set_color(hexcolor)
        self.clicked.connect(self._pick)

    def set_color(self, h):
        self._hex = h
        self.setStyleSheet(f"background:{h}; border:1px solid #222;")
        self.setText(h)

    def color(self):
        return self._hex

    def _pick(self):
        c = QColorDialog.getColor(QColor(self._hex), self)
        if c.isValid():
            self.set_color(c.name())
            self.colorChanged.emit(c.name())


class PaletteStrip(QWidget):
    """Shows palette swatches. Click a swatch to use it as the paint color (and copy its hex code)."""
    colorPicked = Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pal = None
        self.setMinimumHeight(24)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_palette(self, pal):
        self.pal = None if pal is None else np.clip(np.round(np.asarray(pal) * 255), 0, 255).astype(int)
        self.updateGeometry()
        self._fit_height()
        self.update()

    def _layout(self):
        n = 0 if self.pal is None else len(self.pal)
        cols = min(max(n, 1), 16)
        sw = max(self.width() / cols, 4)
        return n, cols, sw, 14

    def _fit_height(self):
        n, cols, sw, sh = self._layout()
        rows = max(1, int(np.ceil(n / cols))) if n else 1
        self.setFixedHeight(rows * sh + 2)

    def resizeEvent(self, e):
        self._fit_height()

    def paintEvent(self, e):
        p = QPainter(self)
        if self.pal is None or not len(self.pal):
            p.setPen(QColor("#888"))
            p.drawText(self.rect(), Qt.AlignCenter, "no palette")
            return
        n, cols, sw, sh = self._layout()
        for i, c in enumerate(self.pal):
            r, k = divmod(i, cols)
            p.fillRect(QRectF(k * sw, r * sh, sw - 1, sh - 1), QColor(*c))

    def _hit(self, pos):
        if self.pal is None:
            return None
        n, cols, sw, sh = self._layout()
        i = int(pos.y() // sh) * cols + int(pos.x() // sw)
        return i if 0 <= i < n else None

    def mouseMoveEvent(self, e):
        i = self._hit(e.position())
        if i is not None:
            c = self.pal[i]
            QToolTip.showText(e.globalPosition().toPoint(), "#%02x%02x%02x  (click: paint with it + copy hex)" % tuple(c), self)

    def mousePressEvent(self, e):
        i = self._hit(e.position())
        if i is not None:
            QApplication.clipboard().setText("#%02x%02x%02x" % tuple(self.pal[i]))
            self.colorPicked.emit(tuple(int(v) for v in self.pal[i]) + (255,))


class ImageView(QWidget):
    """Zoom/pan texture viewer with Processed / Original / Split compare and a pixel-grid overlay."""
    MODES = ["Processed", "Original", "Split"]
    paintRequest = Signal(float, float, str, bool)  # u, v (0..1 of the texture), phase, alt

    def __init__(self, parent=None):
        super().__init__(parent)
        self.paint_mode = False
        self._painting = False
        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)
        self.orig = None
        self.proc = None
        self.grid_hw = None
        self.mode = "Processed"
        self.zoom = None
        self.pan = QPointF(0, 0)
        self.split = 0.5
        self.show_grid = False
        self.tile = False
        self._drag = None
        self._checker = self._make_checker()

    @staticmethod
    def _make_checker():
        pm = QPixmap(16, 16)
        pm.fill(QColor(70, 70, 70))
        p = QPainter(pm)
        p.fillRect(0, 0, 8, 8, QColor(100, 100, 100))
        p.fillRect(8, 8, 8, 8, QColor(100, 100, 100))
        p.end()
        return pm

    def set_images(self, orig=None, proc=None, grid_hw=None, reset=False):
        # converting a 4096px texture to a QImage is expensive: only redo it when the array changes
        if orig is not None and orig is not getattr(self, "_orig_src", None):
            self.orig = np_to_qimage(orig)
            self._orig_src = orig
        if proc is not None and proc is not getattr(self, "_proc_src", None):
            self.proc = np_to_qimage(proc) if proc is not orig else self.orig
            self._proc_src = proc
        self.grid_hw = grid_hw
        if reset:
            self.zoom = None
        self.update()

    def set_proc_region(self, rgba, rect):
        """Fast partial update of the processed image while painting."""
        if self.proc is None or (self.proc.height(), self.proc.width()) != rgba.shape[:2]:
            self.set_images(proc=rgba)
            return
        y0, y1, x0, x1 = rect
        patch = np_to_qimage(np.ascontiguousarray(rgba[y0:y1, x0:x1]))
        p = QPainter(self.proc)
        p.setCompositionMode(QPainter.CompositionMode_Source)
        p.drawImage(int(x0), int(y0), patch)
        p.end()
        self._proc_src = rgba
        self.update()

    def _uv_at(self, pos):
        r = self._rect()
        u = (pos.x() - r.left()) / max(r.width(), 1e-6)
        v = (pos.y() - r.top()) / max(r.height(), 1e-6)
        if self.tile:
            u, v = u % 1.0, v % 1.0
        return u, v

    def clear(self):
        self.orig = self.proc = None
        self.update()

    def set_mode(self, m):
        self.mode = m
        self.update()

    def _base_size(self):
        img = self.proc if self.mode != "Original" and self.proc else (self.orig or self.proc)
        return (img.width(), img.height()) if img else (1, 1)

    def _fit(self):
        w, h = self._base_size()
        k = 3 if self.tile else 1
        self.zoom = max(min((self.width() - 20) / (w * k), (self.height() - 20) / (h * k)), 0.01)
        self.pan = QPointF(0, 0)

    def _rect(self):
        if self.zoom is None:
            self._fit()
        w, h = self._base_size()
        W, H = w * self.zoom, h * self.zoom
        return QRectF((self.width() - W) / 2 + self.pan.x(), (self.height() - H) / 2 + self.pan.y(), W, H)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(38, 40, 46))
        if not (self.orig or self.proc):
            p.setPen(QColor("#888"))
            p.drawText(self.rect(), Qt.AlignCenter, "Open a .glb / .gltf model or an image\n(or drag & drop it here)")
            return
        r = self._rect()
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.fillRect(r, QBrush(self._checker))
        a = self.proc if self.mode != "Original" else self.orig
        a = a or self.orig
        if self.mode == "Split" and self.orig and self.proc:
            sx = r.left() + r.width() * self.split
            p.save()
            p.setClipRect(QRectF(r.left(), r.top(), sx - r.left(), r.height()))
            p.drawImage(r, self.orig)
            p.restore()
            p.save()
            p.setClipRect(QRectF(sx, r.top(), r.right() - sx, r.height()))
            p.drawImage(r, self.proc)
            p.restore()
            p.setPen(QPen(QColor(255, 210, 60), 2))
            p.drawLine(QPointF(sx, r.top()), QPointF(sx, r.bottom()))
            ty = max(r.top(), 0) + 16
            for x, label in ((max(r.left(), 0) + 6, "Original"), (sx + 6, "Processed")):
                p.setPen(QColor(0, 0, 0))
                p.drawText(QPointF(x + 1, ty + 1), label)
                p.setPen(QColor(255, 255, 255))
                p.drawText(QPointF(x, ty), label)
        elif a:
            if self.tile:  # 3x3 tiling to check seams
                for ty in (-1, 0, 1):
                    for tx in (-1, 0, 1):
                        rr = r.translated(tx * r.width(), ty * r.height())
                        p.fillRect(rr, QBrush(self._checker))
                        p.drawImage(rr, a)
                p.setPen(QPen(QColor(255, 210, 60, 120), 1, Qt.DashLine))
                p.drawRect(r)
            else:
                p.drawImage(r, a)
        if self.show_grid and self.grid_hw:
            gh, gw = self.grid_hw
            if r.width() / gw >= 4:
                p.setPen(QPen(QColor(0, 0, 0, 90), 1))
                for i in range(1, gw):
                    x = r.left() + r.width() * i / gw
                    p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                for j in range(1, gh):
                    y = r.top() + r.height() * j / gh
                    p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setPen(QColor(200, 200, 200))
        w, h = self._base_size()
        info = f"{w}x{h}   zoom {self.zoom * 100:.0f}%"
        if self.proc and (self.proc.width(), self.proc.height()) != (w, h):
            info += f"   output {self.proc.width()}x{self.proc.height()}"
        p.drawText(8, self.height() - 8, info)

    def wheelEvent(self, e):
        if self.zoom is None:
            self._fit()
        old = self.zoom
        self.zoom = float(np.clip(self.zoom * 1.2 ** (e.angleDelta().y() / 120), 0.05, 128))
        # zoom around the cursor
        c = QPointF(self.width() / 2, self.height() / 2) + self.pan
        m = e.position()
        self.pan += (m - c) * (1 - self.zoom / old)
        self.update()

    def mousePressEvent(self, e):
        if self.paint_mode and e.button() == Qt.LeftButton and (self.orig or self.proc):
            u, v = self._uv_at(e.position())
            if 0 <= u < 1 and 0 <= v < 1:
                self._painting = True
                self.paintRequest.emit(u, v, "press", bool(e.modifiers() & Qt.AltModifier))
            return
        r = self._rect()
        if self.mode == "Split" and e.button() == Qt.LeftButton and \
                abs(e.position().x() - (r.left() + r.width() * self.split)) < 8:
            self._drag = "split"
        else:
            self._drag = e.position()

    def mouseMoveEvent(self, e):
        if self._painting:
            u, v = self._uv_at(e.position())
            if 0 <= u < 1 and 0 <= v < 1:
                self.paintRequest.emit(u, v, "move", bool(e.modifiers() & Qt.AltModifier))
            return
        if self._drag == "split":
            r = self._rect()
            self.split = float(np.clip((e.position().x() - r.left()) / max(r.width(), 1), 0, 1))
            self.update()
        elif isinstance(self._drag, QPointF):
            self.pan += e.position() - self._drag
            self._drag = e.position()
            self.update()

    def mouseReleaseEvent(self, e):
        if self._painting and e.button() == Qt.LeftButton:
            self._painting = False
            u, v = self._uv_at(e.position())
            self.paintRequest.emit(u, v, "release", False)
            return
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        self._fit()
        self.update()

    def resizeEvent(self, e):
        self.zoom = None
