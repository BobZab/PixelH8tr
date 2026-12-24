"""Group list (bottom-left): pick which of the model's groups the settings panel edits.

Mirrors the Blockbench outliner. 'Whole Model' edits the base settings; selecting one or more groups makes
the settings panel edit just those groups (children inherit anything they don't set themselves)."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QBrush
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QTreeWidget, QTreeWidgetItem, QLabel,
                               QPushButton, QAbstractItemView, QCheckBox)

from .. import groups as GR

_ACCENT = QColor("#e89a6c")


class GroupPanel(QWidget):
    selectionChanged = Signal(list)    # selected group paths ([""] = whole model)
    resetRequested = Signal(list)      # clear the overrides of these groups
    highlightToggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = {}
        self._quiet = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)
        head = QHBoxLayout()
        title = QLabel("<b>Groups</b>")
        title.setToolTip("Apply different settings to parts of the model.\n"
                         "Select a group (Ctrl/Shift+click for several, or click the model with the Navigate "
                         "tool) and the settings panel edits just those groups. Groups inherit everything they "
                         "don't change from their parent; 'Whole Model' is the base for all of them.\n"
                         "Pixel size, output size and working resolution are shared by the whole model.")
        head.addWidget(title)
        self.editing = QLabel("")
        self.editing.setStyleSheet("color: #e89a6c;")
        head.addWidget(self.editing, 1)
        self.w_hl = QCheckBox("Outline")
        self.w_hl.setChecked(True)
        self.w_hl.setToolTip("Outline the selected groups in the 3D view")
        self.w_hl.toggled.connect(self.highlightToggled)
        head.addWidget(self.w_hl)
        self.btn_reset = QPushButton("Reset Group")
        self.btn_reset.setToolTip("Clear the selected groups' own settings so they follow their parent again")
        self.btn_reset.clicked.connect(lambda: self.resetRequested.emit(self.selected()))
        head.addWidget(self.btn_reset)
        lay.addLayout(head)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setUniformRowHeights(True)
        self.tree.itemSelectionChanged.connect(self._on_selection)
        lay.addWidget(self.tree, 1)
        self.set_tree(None)

    # ------------------------------------------------------------------
    def set_tree(self, groups):
        """groups: {path: Group} from Project.group_tree(), or None for a plain image / no groups."""
        self._quiet = True
        self.tree.clear()
        self._items = {}
        if groups:
            def add(path, parent_item):
                g = groups[path]
                it = QTreeWidgetItem([g.name])
                it.setData(0, Qt.UserRole, path)
                if parent_item is None:
                    self.tree.addTopLevelItem(it)
                else:
                    parent_item.addChild(it)
                self._items[path] = it
                for c in g.children:
                    add(c, it)
            add(GR.ROOT, None)
            self.tree.expandAll()
            self._items[GR.ROOT].setSelected(True)
        self._quiet = False
        self._update_label()

    def has_groups(self):
        return len(self._items) > 1

    def selected(self):
        paths = [it.data(0, Qt.UserRole) for it in self.tree.selectedItems()]
        return paths or [GR.ROOT]

    def select(self, paths, additive=False):
        self._quiet = True
        if not additive:
            self.tree.clearSelection()
        for p in paths:
            it = self._items.get(p)
            if it is not None:
                it.setSelected(not it.isSelected() if additive else True)
                self.tree.scrollToItem(it)
        if not self.tree.selectedItems() and GR.ROOT in self._items:
            self._items[GR.ROOT].setSelected(True)
        self._quiet = False
        self._on_selection()

    def set_overrides(self, overrides, base_keys_label=None):
        """Mark groups that have their own settings (bold, accent colour, tooltip lists them)."""
        for path, it in self._items.items():
            own = (overrides or {}).get(path, {})
            f = QFont(it.font(0))
            f.setBold(bool(own))
            it.setFont(0, f)
            it.setForeground(0, QBrush(_ACCENT) if own else QBrush())
            if path == GR.ROOT:
                it.setToolTip(0, "Base settings for the whole model")
            elif own:
                keys = ", ".join(sorted(own))
                it.setToolTip(0, f"Own settings: {keys}\n(everything else is inherited)")
            else:
                it.setToolTip(0, "Inherits all settings from its parent")

    # ------------------------------------------------------------------
    def _on_selection(self):
        if self._quiet:
            return
        sel = self.selected()
        # 'Whole Model' together with groups is ambiguous: the groups win
        if len(sel) > 1 and GR.ROOT in sel:
            self._quiet = True
            self._items[GR.ROOT].setSelected(False)
            self._quiet = False
            sel = [p for p in sel if p != GR.ROOT]
        self._update_label()
        self.selectionChanged.emit(sel)

    def _update_label(self):
        sel = self.selected()
        self.btn_reset.setEnabled(sel != [GR.ROOT])
        if sel == [GR.ROOT]:
            self.editing.setText("editing: Whole Model")
        else:
            names = [self._items[p].text(0) for p in sel if p in self._items]
            txt = ", ".join(names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else "")
            self.editing.setText(f"editing: {txt}")
