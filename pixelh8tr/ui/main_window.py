"""PixelH8tr main window."""
import json
import os
import time
import traceback

import numpy as np
from PySide6.QtCore import Qt, QEvent, QTimer, QThread, QObject, Signal, Slot, QSettings, QFileSystemWatcher, QUrl, QStandardPaths
from PySide6.QtGui import QAction, QKeySequence, QDesktopServices, QActionGroup
from PySide6.QtWidgets import (QMainWindow, QSplitter, QTabWidget, QFileDialog, QMessageBox, QLabel, QComboBox,
                               QToolBar, QWidget, QVBoxLayout, QApplication)

from .. import __version__
from dataclasses import asdict

from .. import pipeline as PL
from .. import palette as P
from .. import groups as GR
from ..project import Project, MODEL_EXTS, IMAGE_EXTS
from .controls import ControlPanel
from .viewport import Viewport, preview_mesh, PREVIEW_MESHES, FILTERS
from .paintbar import PaintBar
from .grouppanel import GroupPanel
from .. import paint as PT
from .widgets import ImageView

OPEN_FILTER = "Models & Images (*.glb *.gltf *.png *.jpg *.jpeg *.tga *.bmp *.webp);;glTF (*.glb *.gltf);;" \
              "Images (*.png *.jpg *.jpeg *.tga *.bmp *.webp);;All files (*)"
SIDECAR = ".pixelh8tr.json"


def presets_dir():
    d = os.path.join(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation), "presets")
    os.makedirs(d, exist_ok=True)
    return d


class Worker(QObject):
    done = Signal(int, object)
    failed = Signal(int, str)

    @Slot(int, object, object, object, object)
    def run(self, job, project, settings, locked, groups):
        try:
            self.done.emit(job, project.process(settings, locked, compose_over=False, groups=groups))
        except Exception:
            self.failed.emit(job, traceback.format_exc())


class MainWindow(QMainWindow):
    request = Signal(int, object, object, object, object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"PixelH8tr {__version__}")
        self.resize(1500, 900)
        self.setAcceptDrops(True)
        self.qs = QSettings("PixelH8tr", "PixelH8tr")
        self.settings = PL.Settings()  # every file starts clean unless it has its own saved settings
        # per-group overrides {group path: {key: value}} (see groups.py); the panel edits self.settings for the
        # whole model, or self.group_edit (effective settings of the selected groups) when groups are selected
        self.groups = {}
        self.sel_groups = [GR.ROOT]
        self.group_edit = None
        self._edit_ref = None
        self.project = None
        self.output = None
        self.out_path = None
        self.locked_palette = None
        self.show_original = False
        self._syncing_quick = False
        self.undo_stack = []        # entries: ("settings", snapshot) or ("paint", dict)
        self.base_out = {}          # worker results before 'over' paint is composited
        self._stroke = None
        self._under_wait = None     # job number whose result will include the latest 'under' paint
        self._rng = np.random.default_rng()
        self.redo_stack = []
        self._committed = None
        self._restoring = False
        self.preview_kind = "Plane"
        self._job = 0
        self._busy = False
        self._pending = False

        # worker thread
        self.thread = QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.request.connect(self.worker.run)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.thread.start()
        self.client = None
        self._start_client()

        self.debounce = QTimer(self, singleShot=True, interval=120)
        self.debounce.timeout.connect(self._kick)
        self.undo_timer = QTimer(self, singleShot=True, interval=350)  # groups a slider drag into one step
        self.undo_timer.timeout.connect(self._commit_undo)
        self.busy_timer = QTimer(self, interval=200)
        self.busy_timer.timeout.connect(self._tick)
        self._t_start = 0.0
        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self._on_source_changed)
        self.watch_timer = QTimer(self, singleShot=True, interval=600)
        self.watch_timer.timeout.connect(self._reload_from_watch)

        # widgets
        self.viewport = Viewport()
        self.imgview = ImageView()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.viewport, "3D Preview")
        tex_page = QWidget()
        tl = QVBoxLayout(tex_page)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.imgview)
        self.tabs.addTab(tex_page, "Texture")
        self.panel = ControlPanel(self.settings)
        self.panel.setMinimumWidth(380)
        self.paintbar = PaintBar()
        self.paintbar.toolChanged.connect(self._tool_changed)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        ll.addWidget(self.paintbar)
        ll.addWidget(self.tabs, 1)
        self.group_panel = GroupPanel()
        self.group_panel.selectionChanged.connect(self._groups_selected)
        self.group_panel.resetRequested.connect(self._reset_groups)
        self.group_panel.highlightToggled.connect(self._toggle_outline)
        self.group_panel.setVisible(False)
        self.left_split = QSplitter(Qt.Vertical)
        self.left_split.addWidget(left)
        self.left_split.addWidget(self.group_panel)
        self.left_split.setStretchFactor(0, 1)
        self.left_split.setCollapsible(0, False)
        self.left_split.setSizes([700, 190])
        self.viewport.meshClicked.connect(self._mesh_clicked)
        self.viewport.paintRequest.connect(self._paint_from_3d)
        self.imgview.paintRequest.connect(self._paint_from_2d)
        split = QSplitter()
        split.addWidget(self.left_split)
        split.addWidget(self.panel)
        split.setStretchFactor(0, 1)
        split.setSizes([1080, 420])
        self.splitter = split
        self.setCentralWidget(split)

        self.panel.changed.connect(self._panel_changed)
        self.panel.changed.connect(self.schedule)
        self.panel.changed.connect(self._note_change)
        self.panel.changed.connect(self._sync_quick)
        self.panel.sourcesChanged.connect(self._sources_toggled)
        self.panel.exportPalette.connect(self.export_palette)
        self.panel.paletteToLut.connect(self.palette_to_lut)
        self.panel.lockPalette.connect(self._lock_palette)
        self.panel.pal_strip.colorPicked.connect(self._palette_color)
        self.panel.lookApplied.connect(self._look_applied)

        self.status = QLabel("Open a model or image to start.")
        self.statusBar().addWidget(self.status, 1)
        self._build_menus()
        QApplication.instance().installEventFilter(self)
        geo = self.qs.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    # ------------------------------------------------------------------ menus / toolbar
    def _act(self, menu, text, slot, shortcut=None, checkable=False, tip=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setCheckable(checkable)
        if tip:
            a.setStatusTip(tip)
            a.setToolTip(tip)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self.a_open = self._act(m, "&Open...", self.open_dialog, "Ctrl+O", tip="Open a .glb/.gltf model or an image")
        self.recent_menu = m.addMenu("Open &Recent")
        self._refresh_recent()
        self.a_reload = self._act(m, "&Reload Source", self.reload, "F5", tip="Reload the source file from disk")
        m.addSeparator()
        self.a_save = self._act(m, "&Save Output", self.save, "Ctrl+S",
                                tip="Write the processed model (.glb, embedded textures) to the output path")
        self.a_save_as = self._act(m, "Save Output &As / Export Model...", self.save_as, "Ctrl+Shift+S",
                                   tip="Export the processed model (.glb) or image to a new file")
        m.addSeparator()
        self.a_tex_bb = self._act(m, "Export &Texture Only (Blockbench-safe)...", lambda: self.export_texture(True),
                                  "Ctrl+T", tip="Save just the processed texture PNG at the exact size of the "
                                               "original, so Blockbench's UV mapping stays the same")
        self._act(m, "Export Texture Only (Current Output Size)...", lambda: self.export_texture(False),
                  tip="Save just the processed texture PNG at the size chosen in Alpha & Output")
        self.a_export = self._act(m, "&Export All Textures && Maps (PNG)...", self.export_pngs, "Ctrl+E",
                                  tip="Export every processed texture and generated map to a folder")
        m.addSeparator()
        self._act(m, "Export Godot N64 3-Point Shader...", self.export_n64_shader,
                  tip="Save a Godot 4 shader that gives textures the N64 3-point bilinear look")
        self._act(m, "Export Settings to File...", self.export_settings_file,
                  tip="Save the current settings as a .json file next to your exported model")
        self._act(m, "Import Settings from File...", self.load_preset_dialog,
                  tip="Load settings from a .json file (exported settings, presets or sidecars)")
        self.a_settings_with_model = self._act(m, "Also Save Settings With Exported Model", lambda v: None, None, True,
                                               tip="Write <model>.settings.json next to every exported model")
        self.a_settings_with_model.setChecked(True)
        m.addSeparator()
        self.a_watch = self._act(m, "&Watch Source && Auto-Export", self._toggle_watch, "Ctrl+W", True,
                                 tip="When Blockbench re-exports the source, reload it and write the output automatically")
        m.addSeparator()
        self._act(m, "E&xit", self.close, "Ctrl+Q")

        m = mb.addMenu("&Edit")
        self.a_undo = self._act(m, "&Undo", self.undo, None, tip="Undo the last change (Ctrl+Z)")
        self.a_undo.setShortcuts([QKeySequence("Ctrl+Z")])
        self.a_redo = self._act(m, "&Redo", self.redo, None, tip="Redo (Ctrl+Y / Ctrl+Shift+Z)")
        self.a_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        for a in (self.a_undo, self.a_redo):
            a.setShortcutContext(Qt.ApplicationShortcut)
        m.addSeparator()
        self._act(m, "Clear All Paint...", self.clear_paint, tip="Remove all painted pixels (undoable)")
        self._update_undo_actions()

        m = mb.addMenu("&Presets")
        self._act(m, "&Load Preset...", self.load_preset_dialog)
        self._act(m, "&Save Preset...", self.save_preset_dialog)
        self._act(m, "Open Presets Folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(presets_dir())))
        self._act(m, "Reset All Settings", self.reset_settings)
        m.addSeparator()
        self.preset_menu = m
        self.preset_actions = []
        m.aboutToShow.connect(self._refresh_presets)

        m = mb.addMenu("&View")
        self.a_lit = self._act(m, "&Lit Preview", lambda v: self.viewport.set_lit(v), "L", True,
                               tip="Toggle viewport shading (unlit shows pure texture colors)")
        self.a_lit.setChecked(True)
        self.a_orig = self._act(m, "Show &Original", self._toggle_original, "O", True,
                                tip="Compare with the unprocessed texture")
        self.a_grid = self._act(m, "Pixel &Grid Overlay", self._toggle_grid, "Shift+G", True)
        self.a_tile = self._act(m, "&Tile 3x3 (check seams)", self._toggle_tile, "T", True,
                                tip="Show the texture tiled 3x3 to check that it is seamless")
        pm = m.addMenu("Image &Preview Mesh")
        grp_mesh = QActionGroup(self)
        for kind in PREVIEW_MESHES:
            a = self._act(pm, kind, lambda _=False, k=kind: self._set_preview_mesh(k), None, True)
            grp_mesh.addAction(a)
            a.setChecked(kind == "Plane")
        fm = m.addMenu("Texture &Filter (Preview)")
        grp_f = QActionGroup(self)
        for fname in FILTERS:
            a = self._act(fm, fname, lambda _=False, f=fname: self.viewport.set_filter(f), None, True)
            grp_f.addAction(a)
            a.setChecked(fname == "Nearest")
        self.a_floor = self._act(m, "&Floor Grid", self._toggle_floor, None, True)
        self.a_floor.setChecked(True)
        self._act(m, "&Frame Model", lambda: self.viewport.frame(), "F")
        m.addSeparator()
        grp = QActionGroup(self)
        for i, mode in enumerate(ImageView.MODES):
            a = self._act(m, f"Texture View: {mode}", lambda _=False, mo=mode: self._set_view_mode(mo),
                          f"Ctrl+{i + 1}", True)
            grp.addAction(a)
            if mode == "Processed":
                a.setChecked(True)

        m = mb.addMenu("&Help")
        self._act(m, "Godot / Blockbench Workflow", self.show_workflow_help)
        self._act(m, "&About", lambda: QMessageBox.about(
            self, "PixelH8tr", f"PixelH8tr {__version__}\nStandalone pixel-art texture filter for glTF/GLB models."))

        from .paintbar import _KEYS
        for tname, key in _KEYS.items():
            a = QAction(self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(lambda _=False, t=tname: self.paintbar.set_tool(t))
            self.addAction(a)
        for key, fn in ((Qt.Key_BracketLeft, lambda: self.paintbar.bump_size(-1)),
                        (Qt.Key_BracketRight, lambda: self.paintbar.bump_size(1)),
                        (Qt.Key_X, self.paintbar.swap_colors)):
            a = QAction(self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(fn)
            self.addAction(a)

        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)
        for a in (self.a_open, self.a_reload, self.a_save, self.a_save_as, self.a_tex_bb):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.a_undo)
        tb.addAction(self.a_redo)
        tb.addSeparator()
        tb.addAction(self.a_watch)
        tb.addSeparator()
        # quick texture tools (same settings as the panel; undoable)
        self.a_seamless = QAction("Make Seamless", self, checkable=True)
        self.a_seamless.setToolTip("Make the texture tile seamlessly (settings: panel > Seamless Tiling). "
                                   "Press T to view it tiled 3x3.")
        self.a_seamless.toggled.connect(lambda v: self._quick_set(seamless=v))
        self.a_normal = QAction("Normal Map", self, checkable=True)
        self.a_normal.setToolTip("Generate a normal map from the texture (settings: panel > Generated Maps). "
                                 "Shown on the 3D preview with Lit Preview on; Show: Normal to view it.")
        self.a_normal.toggled.connect(lambda v: self._quick_set(nm_enable=v))
        self.a_blur = QAction("Blur", self, checkable=True)
        self.a_blur.setToolTip("Blur the texture (across UV seams on models). Settings: panel > Blur.")
        self.a_blur.toggled.connect(lambda v: self._quick_set(blur_enable=v))
        tb.addAction(self.a_seamless)
        tb.addAction(self.a_normal)
        tb.addAction(self.a_blur)
        tb.addSeparator()
        self.a_panel = QAction("Hide Panel", self, checkable=True)
        self.a_panel.setShortcut(QKeySequence("Ctrl+P"))
        self.a_panel.setToolTip("Show / hide the settings panel on the right (Ctrl+P)")
        self.a_panel.toggled.connect(self._toggle_panel)
        tb.addAction(self.a_panel)

        # second row: view controls
        self.addToolBarBreak()
        tb = QToolBar("View")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction(self.a_lit)
        tb.addAction(self.a_orig)
        tb.addAction(self.a_grid)
        tb.addSeparator()
        tb.addWidget(QLabel(" Texture: "))
        self.tex_combo = QComboBox()
        self.tex_combo.setMinimumWidth(160)
        self.tex_combo.currentIndexChanged.connect(lambda *_: self._update_image_view(reset=True))
        tb.addWidget(self.tex_combo)
        tb.addWidget(QLabel("  Compare: "))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(ImageView.MODES)
        self.mode_combo.currentTextChanged.connect(self._set_view_mode)
        tb.addWidget(self.mode_combo)
        tb.addWidget(QLabel("  Show: "))
        self.show_combo = QComboBox()
        self.show_combo.addItems(["Color", "Normal", "Height", "AO", "Roughness"])
        self.show_combo.setToolTip("Which map to show in the Texture tab")
        self.show_combo.currentTextChanged.connect(lambda *_: (self._update_image_view(), self.tabs.setCurrentIndex(1)))
        tb.addWidget(self.show_combo)
        tb.addAction(self.a_tile)

    # ------------------------------------------------------------------ quick toggles / panel
    def _quick_set(self, **kw):
        if self._syncing_quick:
            return
        changed = False
        target = self.panel.s
        for k, v in kw.items():
            if getattr(target, k) != v:
                setattr(target, k, v)
                changed = True
        if not changed:
            return
        self._panel_changed()
        if kw.get("nm_enable"):
            self.status.setText("Normal map on - it shows on the 3D preview with Lit Preview; "
                                "toolbar Show: Normal to view it; tune in panel > Generated Maps.")
            self._open_section("Generated Maps")
        if kw.get("blur_enable"):
            self.status.setText("Blur on - amount, steps, 3D seam blending, mask and levels in panel > Blur.")
            self._open_section("Blur")
        if kw.get("seamless"):
            self.status.setText("Seamless on - press T (Tile 3x3) to check the seams; "
                                "method/width in panel > Seamless Tiling.")
            self._open_section("Seamless Tiling")
        self.panel.refresh()
        self.schedule(immediate=True)
        self._note_change(immediate=True)

    def _sync_quick(self):
        """Keep the toolbar toggles in step with the settings (panel edits, undo, presets, looks)."""
        if not hasattr(self, "a_seamless"):
            return
        self._syncing_quick = True
        try:
            self.a_seamless.setChecked(bool(self.panel.s.seamless))
            self.a_normal.setChecked(bool(self.panel.s.nm_enable))
            self.a_blur.setChecked(bool(self.panel.s.blur_enable))
        finally:
            self._syncing_quick = False

    def _open_section(self, title_start):
        from .widgets import Section
        for sec in self.panel.findChildren(Section):
            if sec.btn.text().startswith(title_start):
                sec.btn.setChecked(True)
                if self.a_panel.isChecked():
                    self.a_panel.setChecked(False)
                self.panel.scroll.ensureWidgetVisible(sec)
                return

    def _toggle_panel(self, hidden):
        self.panel.setVisible(not hidden)
        self.a_panel.setText("Show Panel" if hidden else "Hide Panel")

    def _refresh_recent(self):
        self.recent_menu.clear()
        for p in self._recent():
            a = QAction(p, self)
            a.triggered.connect(lambda _=False, path=p: self.open_path(path))
            self.recent_menu.addAction(a)
        if not self._recent():
            self.recent_menu.addAction("(empty)").setEnabled(False)

    def _recent(self):
        r = self.qs.value("recent", [])
        if isinstance(r, str):
            r = [r]
        return [p for p in (r or []) if os.path.exists(p)]

    def _add_recent(self, path):
        r = [path] + [p for p in self._recent() if os.path.normcase(p) != os.path.normcase(path)]
        self.qs.setValue("recent", r[:12])
        self._refresh_recent()

    def _refresh_presets(self):
        for a in self.preset_actions:
            self.preset_menu.removeAction(a)
        self.preset_actions = []
        for f in sorted(os.listdir(presets_dir())):
            if f.lower().endswith(".json"):
                a = QAction(os.path.splitext(f)[0], self)
                a.triggered.connect(lambda _=False, p=os.path.join(presets_dir(), f): self.load_preset(p))
                self.preset_menu.addAction(a)
                self.preset_actions.append(a)

    # ------------------------------------------------------------------ opening
    def open_dialog(self):
        start = os.path.dirname(self.project.path) if self.project else ""
        p, _ = QFileDialog.getOpenFileName(self, "Open model or image", start, OPEN_FILTER)
        if p:
            self.open_path(p)

    def open_path(self, path, keep_view=False):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            proj = Project(path)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Open failed", f"Could not open {path}\n\n{e}")
            return
        finally:
            if QApplication.overrideCursor():
                QApplication.restoreOverrideCursor()
        if not proj.sources:
            QMessageBox.warning(self, "No textures", "This file has no readable embedded/linked textures.")
        old = self.project
        self.project = proj
        self._stroke = None
        self._under_preview = False
        if self.client is not None:
            self.client.open(proj.path)
            for (pidx, pname), lay in proj.paint.layers.items():
                if pname == "under":
                    self.client.send_layer(pidx, "under", 0, 0, lay, lay.shape[:2])
        if old and keep_view:  # keep paint layers on reload (e.g. Blockbench re-export) if sizes match
            for (pidx, pname), lay in old.paint.layers.items():
                ps = proj.source(pidx)
                if ps is not None and ps.rgba.shape[:2] == lay.shape[:2]:
                    proj.paint.layers[(pidx, pname)] = lay
            proj.paint.version = old.paint.version + 1
        elif not keep_view:
            self._load_paint(proj)
        if old and keep_view:  # keep enabled flags on reload
            flags = {s.index: s.enabled for s in old.sources}
            for s in proj.sources:
                s.enabled = flags.get(s.index, True)
        self.locked_palette = None if not keep_view else self.locked_palette
        sidecar = proj.path + SIDECAR
        open_note = ""
        if not keep_view:
            self.out_path = proj.default_output_path()
            loaded = False
            self.groups = {}
            self.sel_groups = [GR.ROOT]
            self._set_group_target()
            if os.path.exists(sidecar):
                try:
                    d = json.load(open(sidecar))
                    self.groups = GR.clean(d.get("groups", {}))
                    self._apply_settings(PL.Settings.from_dict(d.get("settings", {})))
                    if d.get("output"):
                        self.out_path = d["output"]
                    loaded = True
                    open_note = "Loaded this model's saved settings (Presets > Reset All Settings to start fresh)."
                except Exception as e:
                    print("sidecar load failed:", e)
            if not loaded:
                self._apply_settings(PL.Settings())
                open_note = "Opened with default settings - pick a Look or adjust the panel."
            self.locked_palette = None
            self.panel.w_lock.setChecked(False)
        self.panel.set_sources(proj.sources)
        self._load_group_tree(proj, keep_view)
        self.tex_combo.blockSignals(True)
        self.tex_combo.clear()
        for s in proj.sources:
            self.tex_combo.addItem(f"{s.name} [{s.role}]", s.index)
        self.tex_combo.blockSignals(False)
        if proj.kind == "model":
            meshes = proj.meshes
        else:
            h, w = proj.sources[0].rgba.shape[:2]
            meshes = preview_mesh(self.preview_kind, w / h)
        if not keep_view:
            self.viewport.set_meshes(meshes)
        else:
            self.viewport.meshes = meshes
            self.viewport._mesh_dirty = True
            self.viewport._pick_tris = None
        for s in proj.sources:
            self.viewport.set_image(s.index, s.rgba)
        self.panel.bake_note.setVisible(not proj.meshes)
        self.panel.fx_note.setVisible(not proj.meshes)
        self.output = None
        self._update_image_view(reset=not keep_view)
        if not keep_view:
            self._add_recent(proj.path)
        self._rewatch()
        self.setWindowTitle(f"PixelH8tr {__version__} - {os.path.basename(path)}")
        if not keep_view:
            self._reset_undo()
        self.schedule(immediate=True)
        if open_note:
            self._open_note = open_note
            QTimer.singleShot(50, lambda: self.status.setText(self._open_note))

    def reload(self):
        if self.project:
            self.open_path(self.project.path, keep_view=True)

    def _start_client(self):
        """Separate worker process (keeps the UI responsive); falls back to a thread if it can't start."""
        try:
            from .procworker import ProcessClient
            self.client = ProcessClient(self)
            self.client.done.connect(self._on_done)
            self.client.failed.connect(self._on_client_failed)
            if self.project:
                self.client.open(self.project.path)
        except Exception:
            traceback.print_exc()
            self.client = None

    def _on_client_failed(self, job, msg):
        if job == -1 and self.client is not None and not self.client.alive():
            # worker died (e.g. out of memory): restart it and retry once
            self.client = None
            self._busy = False
            self.busy_timer.stop()
            self.status.setText("Processing worker restarted - retrying...")
            self._start_client()
            self.schedule(immediate=True)
            return
        self._on_failed(job, msg)

    def _sources_toggled(self):
        if not self.project:
            return
        flags = self.panel.enabled_sources()
        for s in self.project.sources:
            s.enabled = flags.get(s.index, True)
        self.schedule()
        self._note_change()

    # ------------------------------------------------------------------ undo / redo
    def _snapshot(self):
        en = {str(src.index): src.enabled for src in self.project.sources} if self.project else {}
        return json.dumps({"settings": json.loads(self.settings.to_json()), "enabled": en,
                           "groups": GR.clean(self.groups)}, sort_keys=True)

    def _note_change(self, immediate=False):
        if self._restoring or self._committed is None:
            return
        if immediate:
            self._commit_undo()
        else:
            self.undo_timer.start()

    def _commit_undo(self):
        self.undo_timer.stop()
        if self._committed is None:
            return
        cur = self._snapshot()
        if cur != self._committed:
            self.undo_stack.append(("settings", self._committed))
            del self.undo_stack[:-200]
            self.redo_stack.clear()
            self._committed = cur
        self._update_undo_actions()

    def _reset_undo(self):
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._committed = self._snapshot()
        self._update_undo_actions()

    def _restore(self, snap):
        self._restoring = True
        try:
            d = json.loads(snap)
            self.groups = GR.clean(d.get("groups", {}))
            self._apply_settings(PL.Settings.from_dict(d["settings"]))
            if self.project:
                for src in self.project.sources:
                    src.enabled = d["enabled"].get(str(src.index), True)
                self.panel.set_sources(self.project.sources)
            self.group_panel.set_overrides(self.groups)
            self._committed = self._snapshot()  # normalised form of what was actually applied
        finally:
            self._restoring = False
        self.schedule(immediate=True)
        self._update_undo_actions()

    def undo(self):
        self._commit_undo()  # include an in-progress slider drag
        if self._stroke is not None:
            return
        if not self.undo_stack:
            self.status.setText("Nothing to undo")
            return
        kind, data = self.undo_stack.pop()
        if kind == "settings":
            self.redo_stack.append(("settings", self._committed))
            self._restore(data)
        else:
            self._apply_paint_entry(data, "before")
            self.redo_stack.append((kind, data))
        self._update_undo_actions()
        self.status.setText(f"Undo ({len(self.undo_stack)} more)")

    def redo(self):
        self._commit_undo()
        if self._stroke is not None:
            return
        if not self.redo_stack:
            self.status.setText("Nothing to redo")
            return
        kind, data = self.redo_stack.pop()
        if kind == "settings":
            self.undo_stack.append(("settings", self._committed))
            self._restore(data)
        else:
            self._apply_paint_entry(data, "after")
            self.undo_stack.append((kind, data))
        self._update_undo_actions()
        self.status.setText(f"Redo ({len(self.redo_stack)} more)")

    def _push_paint_undo(self, entry):
        self._commit_undo()
        self.undo_stack.append(("paint", entry))
        del self.undo_stack[:-200]
        self.redo_stack.clear()
        self._update_undo_actions()

    def _apply_paint_entry(self, e, which):
        if not self.project:
            return
        src = self.project.source(e["src"])
        if src is None:
            return
        y0, y1, x0, x1 = e["rect"]
        self.project.paint.apply_patch(e["src"], e["layer"], y0, x0, e[which], src.rgba.shape[:2])
        if e["layer"] == "under":
            self._send_under(e["src"], e["rect"])
        self._refresh_display_src(e["src"], e["rect"])

    # ------------------------------------------------------------------ painting
    def _palette_color(self, rgba):
        self.paintbar.set_color(rgba)
        if self.paintbar.opt["tool"] in ("navigate", "picker"):
            self.paintbar.set_tool("pencil")
        self.status.setText("Paint color #%02x%02x%02x (copied)" % rgba[:3])

    def _tool_changed(self, name):
        on = name != "navigate"
        self.viewport.paint_mode = on
        self.imgview.paint_mode = on
        cur = Qt.CrossCursor if on else Qt.ArrowCursor
        self.viewport.setCursor(cur)
        self.imgview.setCursor(cur)

    def _paint_from_3d(self, idx, u, v, phase, alt):
        # 3D: the viewport already samples the stroke densely along the mouse path. Neighbouring faces can
        # live far apart in the texture, so never draw a connecting line across a jump in UV space.
        self._paint(idx, u % 1.0, v % 1.0, phase, alt, max_join=2)

    def _paint_from_2d(self, u, v, phase, alt):
        src = self._current_source()
        if src is not None:
            # 2D: straight lines in texture space are correct, except across a tile-view wrap
            self._paint(src.index, u, v, phase, alt, max_join=None)

    def _paint_target(self, idx):
        """(source, grid_hw, display image) if this texture can be painted right now."""
        if not self.project or self.output is None or self.show_original:
            return None
        src = self.project.source(idx)
        if src is None or idx not in self.output.grids or idx not in self.output.images:
            return None
        return src, self.output.grids[idx].shape[:2], self.output.images[idx]

    def _canvas(self, idx, grid_hw):
        return PT.sample_cells(self.output.images[idx], grid_hw)

    def _paint(self, idx, u, v, phase, alt, max_join=None):
        if phase == "release":
            self._end_stroke()
            return
        tgt = self._paint_target(idx if idx >= 0 else -1)
        if tgt is None:
            if phase == "press":
                self.status.setText("Painting needs a processed color texture (turn off 'Show Original', "
                                    "wait for processing, and paint on a base-color texture).")
            return
        src, grid_hw, disp = tgt
        gh, gw = grid_hw
        cell = (min(int(v * gh), gh - 1), min(int(u * gw), gw - 1))
        opt = self.paintbar.options()
        tool = opt["tool"]
        if alt or tool == "picker":  # eyedropper
            if phase == "press" or tool == "picker":
                c = self._canvas(idx, grid_hw)[cell]
                self.paintbar.set_color(tuple(int(x) for x in c))
                self.status.setText("Picked #%02x%02x%02x" % tuple(int(x) for x in c[:3]))
            return
        if tool == "bucket":
            if phase != "press":
                return
            face_map, covered = self._face_map(src, grid_hw)
            r = PT.op_bucket(cell[0], cell[1], opt, grid_hw, self._canvas(idx, grid_hw), face_map, covered)
            if r is None:
                return
            self._begin_stroke(src, opt["layer"])
            self._apply_op(src, r, opt, grid_hw)
            self._end_stroke()
            return
        if phase == "move" and (self._stroke is None or self._stroke["src"] != src.index):
            # stroke started off the model (or moved onto another texture): start painting here
            self._end_stroke()
            phase = "press"
        if phase == "press":
            self._begin_stroke(src, opt["layer"])
            cells = [cell]
        else:
            if cell == self._stroke["last"]:
                return
            ly, lx = self._stroke["last"]
            jump = max(abs(cell[0] - ly), abs(cell[1] - lx))
            limit = max_join if max_join is not None else max(gh, gw) // 2
            if max_join is not None:
                limit = max(max_join, int(opt["size"]) + 1)
            # only join nearby samples; a big jump means we crossed onto another UV island
            cells = PT.line_cells(self._stroke["last"], cell)[1:] if jump <= limit else [cell]
        self._stroke["last"] = cell
        for cy, cx in cells:
            if tool == "dither":
                r = PT.op_dither(cy, cx, opt, grid_hw, self._canvas(idx, grid_hw), self._rng)
            else:
                r = PT.op_pencil(cy, cx, opt, grid_hw)
            if r is not None:
                self._apply_op(src, r, opt, grid_hw, erase=(tool == "eraser"))

    def _face_map(self, src, grid_hw):
        if not self.project.meshes:
            return None, None
        r = self.project.raster_for(src, *grid_hw)
        gid = self.project.geometry().groups()[0]
        fm = np.where(r.core, gid[np.maximum(r.tid, 0)], -1)
        return fm, r.core

    def _begin_stroke(self, src, layer):
        lay = self.project.paint.get(src.index, layer, src.rgba.shape[:2], create=True)
        self._stroke = {"src": src.index, "layer": layer, "before": lay.copy(), "rect": None, "last": None}

    def _apply_op(self, src, r, opt, grid_hw, erase=False):
        rect, colors, cover = r
        res = PT.write_cells(self.project.paint, src.index, self._stroke["layer"], rect, colors, cover, grid_hw,
                             src.rgba.shape[:2], erase=erase)
        if res is None:
            return
        srect = res[0]
        sr = self._stroke["rect"]
        self._stroke["rect"] = srect if sr is None else (min(sr[0], srect[0]), max(sr[1], srect[1]),
                                                        min(sr[2], srect[2]), max(sr[3], srect[3]))
        if self._stroke["layer"] == "under":
            self._under_preview = True
        self._refresh_display_src(src.index, srect)

    def _end_stroke(self):
        st = self._stroke
        self._stroke = None
        if st is None or st["rect"] is None:
            return
        y0, y1, x0, x1 = st["rect"]
        lay = self.project.paint.get(st["src"], st["layer"])
        entry = {"src": st["src"], "layer": st["layer"], "rect": st["rect"],
                 "before": st["before"][y0:y1, x0:x1].copy(), "after": lay[y0:y1, x0:x1].copy()}
        self._push_paint_undo(entry)
        if st["layer"] == "under":
            self._send_under(st["src"], st["rect"])

    def _send_under(self, idx, rect):
        """Ship the changed part of an 'under' layer to the worker and re-run the filter."""
        src = self.project.source(idx)
        lay = self.project.paint.get(idx, "under")
        if lay is None or src is None:
            return
        y0, y1, x0, x1 = rect
        if self.client is not None:
            self.client.send_layer(idx, "under", y0, x0, lay[y0:y1, x0:x1].copy(), src.rgba.shape[:2])
        self._under_preview = True
        self._under_wait = self._job + 1
        self.schedule(immediate=True)

    def _refresh_display_src(self, idx, srect):
        """Recomposite the displayed texture for a source-pixel rect and push it to both views."""
        if self.output is None or idx not in self.output.images or idx not in self.base_out:
            return
        src = self.project.source(idx)
        disp = self.output.images[idx]
        base = self.base_out[idx]
        if base.shape != disp.shape:
            return
        H, W = src.rgba.shape[:2]
        Hd, Wd = disp.shape[:2]
        y0, y1, x0, x1 = srect
        dy0, dy1 = (y0 * Hd) // H, min(Hd, -(-y1 * Hd // H) + 1)
        dx0, dx1 = (x0 * Wd) // W, min(Wd, -(-x1 * Wd // W) + 1)
        if dy1 <= dy0 or dx1 <= dx0:
            return
        ys = np.minimum((np.arange(dy0, dy1) * H) // Hd, H - 1)
        xs = np.minimum((np.arange(dx0, dx1) * W) // Wd, W - 1)
        patch = base[dy0:dy1, dx0:dx1]
        layers = ["over"]
        if getattr(self, "_under_preview", False):
            layers = ["under", "over"]
        for name in layers:
            lay = self.project.paint.get(idx, name)
            if lay is not None:
                patch = PT.alpha_over(patch, lay[ys[:, None], xs[None, :]])
        disp[dy0:dy1, dx0:dx1] = patch
        rect = (dy0, dy1, dx0, dx1)
        self.viewport.set_image_region(idx, disp, rect)
        cur = self._current_source()
        if cur is not None and cur.index == idx and self.show_combo.currentText() == "Color":
            self.imgview.set_proc_region(disp, rect)

    def _update_undo_actions(self):
        if hasattr(self, "a_undo"):
            self.a_undo.setEnabled(bool(self.undo_stack) or self.undo_timer.isActive())
            self.a_redo.setEnabled(bool(self.redo_stack))
            self.a_undo.setText(f"Undo ({len(self.undo_stack)})" if self.undo_stack else "Undo")
            self.a_redo.setText(f"Redo ({len(self.redo_stack)})" if self.redo_stack else "Redo")

    # ------------------------------------------------------------------ processing
    def schedule(self, immediate=False):
        if not self.project:
            return
        if immediate:
            self._kick()
        else:
            self.debounce.start()

    def _kick(self):
        if not self.project:
            return
        if self._busy:
            self._pending = True
            self._tick()
            return
        self._busy = True
        self._pending = False
        self._job += 1
        self._t_start = time.perf_counter()
        self._tick()
        self.busy_timer.start()
        if self.client is not None:
            enabled = {src.index: src.enabled for src in self.project.sources}
            self.client.process(self._job, json.loads(self.settings.to_json()), enabled, self.locked_palette,
                                GR.clean(self.groups))
        else:
            self.request.emit(self._job, self.project, self.settings.copy(), self.locked_palette,
                              json.loads(json.dumps(GR.clean(self.groups))))

    def _tick(self):
        if not self._busy:
            return
        el = time.perf_counter() - self._t_start
        msg = f"Processing... {el:.1f} s"
        if self._pending:
            msg += "   (your latest change is queued and runs next)"
        if el > 3:
            msg += "   - first run of AO/shadows on a big texture or dense mesh is slow; later tweaks are cached"
        self.status.setText(msg)

    def _on_done(self, job, out):
        self._busy = False
        self.busy_timer.stop()
        # always show the newest finished result, even if more changes are queued
        self.base_out = {k: v.copy() for k, v in out.images.items()}
        self.project.composite_over(out)
        if self._under_wait is not None and job >= self._under_wait:
            self._under_preview = False
            self._under_wait = None
        if getattr(self, "_under_preview", False):  # filtered 'under' paint not back yet: show it raw
            for idx in out.images:
                lay = self.project.paint.get(idx, "under")
                if lay is not None:
                    out.images[idx] = PT.alpha_over(out.images[idx], PT.layer_at(lay, out.images[idx].shape[:2]))
        self.output = out
        self._push_output()
        self._update_status()
        if self._pending:
            self._kick()

    def _on_failed(self, job, msg):
        self._busy = False
        self.busy_timer.stop()
        print(msg)
        try:
            log = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "PixelH8tr", "error.log")
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "a", encoding="utf-8") as f:
                f.write(msg + chr(10))
        except OSError:
            pass
        self.status.setText("Error: " + msg.strip().splitlines()[-1] + "  (details in " + log + ")")
        if self._pending:
            self._kick()

    def _push_output(self):
        if not self.project:
            return
        for s in self.project.sources:
            img = s.rgba if (self.show_original or self.output is None) else self.output.images.get(s.index, s.rgba)
            self.viewport.set_image(s.index, img)
            nm = None
            if self.output is not None and not self.show_original:
                nm = self.output.maps.get(s.index, {}).get("normal")
            self.viewport.set_normal_map(s.index, nm)
        pal = self.output.palette if self.output else None
        if self.output is not None and self.sel_groups != [GR.ROOT]:
            pal = self.output.group_palettes.get(self.sel_groups[0], pal)
        if self.panel.s.quant_mode == "None":
            pal = None
        self.panel.set_palette(pal, self.output.colors if self.output else None)
        self._update_image_view()

    def _update_status(self):
        s = self.settings
        o = self.output
        first = self.project.color_sources(s)
        grid_txt = ""
        if first:
            h, w = first[0].rgba.shape[:2]
            wh, ww = PL.working_size(h, w, s)
            gh, gw = PL.grid_dims(wh, ww, s)
            grid_txt = f"Grid {gw} x {gh}"
            up = f", working {ww} x {wh}" if (wh, ww) != (h, w) else ""
            self.panel.set_grid_info(f"{grid_txt} pixels (source {w} x {h}{up})")
        model_txt = ""
        if self.project.meshes:
            ntri = sum(len(m["idx"]) // 3 for m in self.project.meshes)
            model_txt = f"{ntri} tris"
        parts = [os.path.basename(self.project.path), model_txt, grid_txt, f"{o.colors} colors" if o else "",
                 f"{o.ms:.0f} ms" if o else "", f"Output: {self.out_path}" if self.out_path else ""]
        if self.a_watch.isChecked():
            parts.append("[watching]")
        self.status.setText("   |   ".join(p for p in parts if p))

    def _current_source(self):
        if not self.project or not self.project.sources:
            return None
        idx = self.tex_combo.currentData()
        for s in self.project.sources:
            if s.index == idx:
                return s
        return self.project.sources[0]

    def _update_image_view(self, reset=False):
        src = self._current_source()
        if src is None:
            self.imgview.clear()
            return
        proc = self.output.images.get(src.index) if self.output else None
        grid = self.output.grids.get(src.index) if self.output else None
        if self.show_original or proc is None:
            proc = src.rgba
        show = self.show_combo.currentText().lower()
        if show != "color":
            m = self.output.maps.get(src.index, {}).get(show) if self.output else None
            if m is None:
                self.status.setText(f"No {show} map yet - enable it in 'Generated Maps'.")
            else:
                proc = m
        self.imgview.set_images(src.rgba, proc, grid.shape[:2] if grid is not None else None, reset=reset)

    # ------------------------------------------------------------------ view toggles
    def _toggle_original(self, v):
        self.show_original = v
        self._push_output()

    def _toggle_tile(self, v):
        self.imgview.tile = v
        self.imgview.zoom = None
        self.imgview.update()
        self.tabs.setCurrentIndex(1)

    def _set_preview_mesh(self, kind):
        self.preview_kind = kind
        if self.project and self.project.kind == "image":
            h, w = self.project.sources[0].rgba.shape[:2]
            self.viewport.set_meshes(preview_mesh(kind, w / h))
            self.tabs.setCurrentIndex(0)

    def _toggle_grid(self, v):
        self.imgview.show_grid = v
        self.imgview.update()

    def _toggle_floor(self, v):
        self.viewport.show_grid = v
        self.viewport.update()

    def _set_view_mode(self, mode):
        self.imgview.set_mode(mode)
        if self.mode_combo.currentText() != mode:
            self.mode_combo.setCurrentText(mode)
        self.tabs.setCurrentIndex(1)

    # ------------------------------------------------------------------ saving
    def _fresh_output(self):
        """Process synchronously with the exact current settings (used for saving)."""
        return self.project.process(self.settings.copy(), self.locked_palette, groups=GR.clean(self.groups))

    def save(self):
        if not self.project:
            return
        if not self.out_path:
            return self.save_as()
        self._write(self.out_path)

    def save_as(self):
        if not self.project:
            return
        filt = "Binary glTF (*.glb)" if self.project.kind == "model" else "PNG (*.png)"
        p, _ = QFileDialog.getSaveFileName(self, "Save output", self.out_path or "", filt)
        if p:
            if self.project.kind == "model" and not p.lower().endswith(".glb"):
                p += ".glb"
            if os.path.normcase(os.path.abspath(p)) == os.path.normcase(self.project.path):
                if QMessageBox.question(self, "Overwrite source?",
                                        "This overwrites your source file. Processing it again later would "
                                        "pixelate already-pixelated textures.\n\nContinue?") != QMessageBox.Yes:
                    return
            self.out_path = p
            self._write(p)

    def _write(self, path):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            out = self._fresh_output()
            self.project.save(out, path, self.settings)
            self._save_sidecar()
            self._save_paint()
            if self.a_settings_with_model.isChecked():
                self.export_settings_file(os.path.splitext(path)[0] + ".settings.json")
            self.status.setText(f"Saved {path}")
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "Save failed", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def _paint_dir(self, proj):
        return proj.path + ".pixelh8tr_paint"

    def _save_paint(self):
        """Paint layers are kept as PNGs next to the source so they survive restarts."""
        if not self.project:
            return
        from PIL import Image
        d = self._paint_dir(self.project)
        layers = {k: v for k, v in self.project.paint.layers.items() if v[..., 3].any()}
        if not layers and not os.path.isdir(d):
            return
        os.makedirs(d, exist_ok=True)
        keep = set()
        for (idx, name), lay in layers.items():
            fn = f"{idx}_{name}.png"
            Image.fromarray(lay, "RGBA").save(os.path.join(d, fn))
            keep.add(fn)
        for fn in os.listdir(d):
            if fn.endswith(".png") and fn not in keep:
                os.remove(os.path.join(d, fn))

    def _load_paint(self, proj):
        from PIL import Image
        d = self._paint_dir(proj)
        if not os.path.isdir(d):
            return
        for fn in os.listdir(d):
            try:
                idx, name = os.path.splitext(fn)[0].split("_", 1)
                src = proj.source(int(idx))
                lay = np.asarray(Image.open(os.path.join(d, fn)).convert("RGBA")).copy()
                if src is not None and lay.shape[:2] == src.rgba.shape[:2] and name in PT.LAYERS:
                    proj.paint.layers[(int(idx), name)] = lay
            except Exception as e:
                print("paint layer load failed:", fn, e)
        proj.paint.version += 1

    def clear_paint(self):
        if not self.project or not self.project.paint.layers:
            return
        if QMessageBox.question(self, "Clear paint", "Remove all painted pixels from every texture?\n"
                                "(This can be undone with Ctrl+Z.)") != QMessageBox.Yes:
            return
        for (idx, name), lay in list(self.project.paint.layers.items()):
            entry = {"src": idx, "layer": name, "rect": (0, lay.shape[0], 0, lay.shape[1]),
                     "before": lay.copy(), "after": np.zeros_like(lay)}
            self._push_paint_undo(entry)
            self._apply_paint_entry(entry, "after")

    def export_n64_shader(self):
        from ..godot_shaders import N64_3POINT
        start = os.path.join(os.path.dirname(self.out_path or (self.project.path if self.project else "")),
                             "n64_3point.gdshader")
        p, _ = QFileDialog.getSaveFileName(self, "Export Godot shader", start, "Godot shader (*.gdshader)")
        if p:
            with open(p, "w") as f:
                f.write(N64_3POINT)
            self.status.setText(f"Shader saved: {p} - use it in a ShaderMaterial, set albedo_texture.")

    def _save_sidecar(self):
        try:
            with open(self.project.path + SIDECAR, "w") as f:
                json.dump({"settings": json.loads(self.settings.to_json()), "groups": GR.clean(self.groups),
                           "output": self.out_path}, f, indent=2)
        except OSError as e:
            print("sidecar save failed:", e)

    def export_texture(self, source_size=True):
        """Save only the processed color texture(s). source_size=True keeps the exact original width x height
        (Blockbench-safe: UVs are stored relative to the texture, so a same-size PNG maps identically)."""
        if not self.project:
            return
        srcs = self.project.color_sources(self.settings)
        if not srcs:
            QMessageBox.information(self, "No texture", "No enabled color texture to export.")
            return
        s = self.settings.copy()
        if source_size:
            s.output_size = PL.SOURCE_SIZE
        if len(srcs) == 1:
            stem = os.path.splitext(srcs[0].name)[0] if self.project.kind == "model" else \
                os.path.splitext(os.path.basename(self.project.path))[0]
            start = os.path.join(os.path.dirname(self.out_path or self.project.path), f"{stem}_px.png")
            p, _ = QFileDialog.getSaveFileName(self, "Export texture", start, "PNG image (*.png)")
            if not p:
                return
            if not p.lower().endswith(".png"):
                p += ".png"
            targets = {srcs[0].index: p}
        else:
            folder = QFileDialog.getExistingDirectory(self, "Export textures to folder",
                                                      os.path.dirname(self.out_path or self.project.path))
            if not folder:
                return
            targets = {src.index: os.path.join(folder, f"{os.path.splitext(src.name)[0]}_px.png") for src in srcs}
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from PIL import Image
            out = self.project.process(s, self.locked_palette, groups=GR.clean(self.groups))
            written = []
            for idx, path in targets.items():
                img = out.images[idx]
                Image.fromarray(img, "RGBA").save(path)
                written.append(path)
                for kind, m in out.maps.get(idx, {}).items():
                    if kind != "roughness_orm":
                        mp = os.path.splitext(path)[0] + f"_{kind}.png"
                        Image.fromarray(m, "RGBA").save(mp)
            src0 = next(x for x in srcs if x.index in targets)
            h, w = out.images[src0.index].shape[:2]
            note = " (same size as source - Blockbench-safe)" if (h, w) == src0.rgba.shape[:2] else ""
            self.status.setText(f"Saved {len(written)} texture(s) {w}x{h}{note}: {written[0]}")
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "Export failed", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def export_settings_file(self, path=None):
        if path is None:
            base = os.path.splitext(self.out_path or self.project.default_output_path())[0] if self.project \
                else os.path.join(presets_dir(), "settings")
            path, _ = QFileDialog.getSaveFileName(self, "Export settings", base + ".settings.json",
                                                  "PixelH8tr settings (*.json)")
            if not path:
                return
            if not path.lower().endswith(".json"):
                path += ".json"
        with open(path, "w") as f:
            json.dump({"pixelh8tr": __version__, "source": self.project.path if self.project else None,
                       "settings": json.loads(self.settings.to_json()), "groups": GR.clean(self.groups)}, f, indent=2)
        self.status.setText(f"Settings saved: {path}")
        return path

    def export_pngs(self):
        if not self.project:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export textures to folder",
                                                  os.path.dirname(self.out_path or self.project.path))
        if folder:
            paths = self.project.export_textures(self._fresh_output(), folder)
            self.status.setText(f"Exported {len(paths)} texture(s) to {folder}")

    # ------------------------------------------------------------------ palettes
    def _active_palette(self):
        if self.output is not None and self.output.palette is not None:
            return self.output.palette
        if self.settings.quant_mode == "Lookup Table":
            return PL.resolve_lut(self.settings)
        return None

    def export_palette(self):
        pal = self._active_palette()
        if pal is None:
            QMessageBox.information(self, "No palette", "Choose Lookup Table or Generate Palette quantization first.")
            return None
        start = os.path.splitext(self.project.path)[0] + "_palette.png" if self.project else "palette.png"
        p, _ = QFileDialog.getSaveFileName(self, "Export palette", start,
                                           "LUT image 256x1 (*.png);;Lospec HEX (*.hex);;GIMP palette (*.gpl);;"
                                           "JASC palette (*.pal)")
        if p:
            if not os.path.splitext(p)[1]:
                p += ".png"
            P.save_palette(p, pal)
            self.status.setText(f"Palette saved: {p}")
            return p
        return None

    def palette_to_lut(self):
        p = self.export_palette()
        if p:
            self.panel.s.quant_mode = "Lookup Table"
            self.panel.s.lut_source = "File"
            self.panel.s.lut_path = p
            self._panel_changed()
            self.panel.refresh()
            self.schedule(immediate=True)
            self._note_change(immediate=True)

    def _look_applied(self, name):
        # baked lighting is already in the texture: preview unlit so it isn't lit twice
        self.a_lit.setChecked(not self.panel.s.bake)
        self.viewport.set_lit(not self.panel.s.bake)
        self.status.setText(f"Applied look: {name}")

    def _lock_palette(self, on):
        self.locked_palette = self.output.palette if (on and self.output is not None) else None
        self.schedule()

    # ------------------------------------------------------------------ groups
    def _load_group_tree(self, proj, keep_view):
        tree = proj.group_tree()[0] if proj.kind == "model" and proj.meshes else None
        self.group_panel.set_tree(tree)
        has = self.group_panel.has_groups()
        self.group_panel.setVisible(has)
        if not has:
            self.groups = {}
        keep = [p for p in self.sel_groups if tree and p in tree] if keep_view else []
        self.group_panel.select(keep or [GR.ROOT])  # -> _groups_selected
        self.group_panel.set_overrides(self.groups)

    def _set_group_target(self):
        """Point the settings panel at the whole model or at the selected groups' effective settings."""
        if self.sel_groups == [GR.ROOT] or not self.project:
            self.group_edit = None
            self._edit_ref = None
            self.panel.s = self.settings
        else:
            self.group_edit = GR.resolve(self.settings, GR.clean(self.groups), self.sel_groups[0])
            self._edit_ref = asdict(self.group_edit)
            self.panel.s = self.group_edit

    def _panel_changed(self):
        """Fold edits made to the selected groups back into the per-group overrides (global keys - pixel
        grid, output, maps - always go to the whole model)."""
        if self.group_edit is None or self.panel.s is not self.group_edit:
            return
        cur = asdict(self.group_edit)
        diff = {k: v for k, v in cur.items() if v != self._edit_ref.get(k)}
        if not diff:
            return
        for k, v in diff.items():
            if k in GR.GLOBAL_KEYS:
                setattr(self.settings, k, v)
            else:
                for path in self.sel_groups:
                    self.groups.setdefault(path, {})[k] = v
        self._edit_ref = cur
        self.group_panel.set_overrides(self.groups)

    def _groups_selected(self, paths):
        self._panel_changed()  # don't lose an edit made just before switching
        self.sel_groups = list(paths) or [GR.ROOT]
        self._set_group_target()
        self.panel.refresh()
        self._sync_quick()
        self._update_highlight()
        self._push_output()
        if self.sel_groups != [GR.ROOT]:
            self.status.setText("Editing the selected group(s): changes apply only to them (bold = own settings). "
                                "Pixel size and output size are shared by the whole model.")

    def _mesh_clicked(self, mesh_idx, additive):
        if not self.project or not self.group_panel.has_groups() or mesh_idx < 0:
            return
        path = self.project.group_tree()[1][mesh_idx]
        self.group_panel.select([path], additive=additive)

    def _reset_groups(self, paths):
        changed = False
        for p in paths:
            if self.groups.pop(p, None):
                changed = True
        if not changed:
            return
        self.group_panel.set_overrides(self.groups)
        self._set_group_target()
        self.panel.refresh()
        self.schedule(immediate=True)
        self._note_change(immediate=True)

    def _update_highlight(self):
        if not self.project or self.sel_groups == [GR.ROOT] or not self.group_panel.has_groups():
            self.viewport.set_highlight([])
            return
        tree, _ = self.project.group_tree()
        meshes = set()
        for p in self.sel_groups:
            for q in GR.subtree(tree, p):
                meshes.update(tree[q].meshes)
        self.viewport.set_highlight(meshes)

    def _toggle_outline(self, on):
        self.viewport.show_highlight = on
        self.viewport.update()

    # ------------------------------------------------------------------ presets
    def _apply_settings(self, s, _sync=True):
        for k, v in vars(s).items():
            setattr(self.settings, k, v)
        self._set_group_target()
        self.panel.refresh()
        if _sync:
            self._sync_quick()

    def load_preset_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load preset", presets_dir(), "PixelH8tr preset (*.json)")
        if p:
            self.load_preset(p)

    def load_preset(self, p):
        try:
            d = json.load(open(p))
            if "groups" in d:  # exported settings / sidecars carry per-group settings
                self.groups = GR.clean(d["groups"])
            self._apply_settings(PL.Settings.from_dict(d.get("settings", d)))
            self.schedule(immediate=True)
            self._note_change(immediate=True)
            self.status.setText(f"Loaded settings {os.path.basename(p)}")
        except Exception as e:
            QMessageBox.critical(self, "Preset", f"Could not load preset:\n{e}")

    def save_preset_dialog(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save preset", presets_dir(), "PixelH8tr preset (*.json)")
        if p:
            if not p.lower().endswith(".json"):
                p += ".json"
            open(p, "w").write(self.settings.to_json())

    def reset_settings(self):
        self.groups = {}
        self._apply_settings(PL.Settings())
        self.schedule(immediate=True)
        self._note_change(immediate=True)

    # ------------------------------------------------------------------ watch / auto export
    def _toggle_watch(self, on):
        self._rewatch()
        if on and self.project:
            self.status.setText(f"Watching {self.project.path} -> auto-export to {self.out_path}")

    def _rewatch(self):
        if self.watcher.files():
            self.watcher.removePaths(self.watcher.files())
        if self.a_watch.isChecked() and self.project:
            self.watcher.addPath(self.project.path)

    def _on_source_changed(self, path):
        self.watch_timer.start()  # debounce: exporters often write in several steps

    def _reload_from_watch(self):
        if not self.project or not os.path.exists(self.project.path):
            self.watch_timer.start()
            return
        try:
            self.open_path(self.project.path, keep_view=True)
            if self.out_path:
                self._write(self.out_path)
        except Exception as e:
            self.status.setText(f"Auto-export failed: {e}")
        self._rewatch()

    # ------------------------------------------------------------------ misc
    def show_workflow_help(self):
        QMessageBox.information(self, "Workflow", (
            "Blockbench -> PixelH8tr -> Godot\n\n"
            "1. In Blockbench: File > Export > Export glTF Model, choose Binary (.glb) with textures embedded.\n"
            "2. Open the .glb here (or drag it in), tweak settings with the live preview.\n"
            "3. Save Output (Ctrl+S). Default output is <name>_px.glb next to the source; use Save As to\n"
            "   write straight into your Godot project folder.\n"
            "4. Turn on File > Watch Source & Auto-Export: every time Blockbench re-exports, the output\n"
            "   is regenerated and Godot reimports it automatically.\n\n"
            "Settings are remembered per source file (<source>.glb.pixelh8tr.json).\n\n"
            "Godot import tips (select the .glb > Import dock):\n"
            " - 'Nearest Samplers' writes NEAREST filtering into the file so Godot materials use\n"
            "   nearest filtering for crisp pixels.\n"
            " - For exact palette colors set Meshes/Materials embedded image handling to\n"
            "   'Embed as Uncompressed' (VRAM compression shifts colors).\n"
            " - Use 'Pixel Grid (True Res)' output for the smallest, sharpest textures."))

    def eventFilter(self, obj, e):
        # text fields inside spin boxes claim Ctrl+Z for their own text undo; route it to app-wide undo instead
        if e.type() == QEvent.ShortcutOverride and e.modifiers() & Qt.ControlModifier and \
                e.key() in (Qt.Key_Z, Qt.Key_Y):
            return True  # don't let the widget override; our ApplicationShortcut fires
        return super().eventFilter(obj, e)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(MODEL_EXTS + IMAGE_EXTS):
                self.open_path(p)
                break

    def closeEvent(self, e):
        try:
            self._save_paint()
        except Exception as ex:
            print("paint save failed:", ex)
        self.qs.setValue("last_settings", self.settings.to_json())
        self.qs.setValue("geometry", self.saveGeometry())
        self.thread.quit()
        self.thread.wait(3000)
        if self.client is not None:
            self.client.close()
        super().closeEvent(e)
