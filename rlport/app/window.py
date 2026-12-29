"""Main window."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time

import numpy as np
from PyQt6.QtCore import QByteArray, QObject, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPixmap, QShortcut, QSurfaceFormat
from PyQt6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QFontComboBox, QFormLayout, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QSlider, QSpinBox, QSplitter, QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from .. import __version__, paths
from ..blender import bridge
from ..core import oodle
from ..core.install import detect, validate
from ..gl import shared
from . import style as st
from .inspector import SIZES, Inspector
from .jobs import Job, Queue
from .items import GaragePage, ItemPanel, ItemView, Pictures, ProductPage, Swatches, Worker
from .pages import EnvironmentPage, HistoryPage, InstallPage, ListPage, MapsPage, TexturesPage, button, label, recolour, reveal, size_text
from .store import Store
from .viewport import Viewport

VIEWS = [("final", "Final", "The game's materials, baked light, fog and image pass"), ("color", "Base colour", "Textures and materials without lighting"),
         ("light", "Lighting", "Baked lighting on its own"), ("studio", "Studio", "Materials under a neutral light"), ("normal", "Normals", "Surface directions"), ("wire", "Wireframe", "Edges only")]


class Call(QObject):
    """Runs one function off the interface thread."""
    done = pyqtSignal(object, str)
    alive: set = set()

    def __init__(self, fn, then):
        super().__init__()
        self.fn = fn
        self.done.connect(then)
        self.done.connect(lambda *_: QTimer.singleShot(0, lambda: Call.alive.discard(self)))
        Call.alive.add(self)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            out = self.fn(), ""
        except Exception as ex:
            out = None, str(ex)
        try:
            self.done.emit(*out)
        except RuntimeError:
            pass                             # the window was closed


class Picture(QLabel):
    """Keeps its aspect ratio while filling the space."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(80, 60)
        self.q = None

    def show_file(self, path):
        self.q = QPixmap(path) if path else None
        self.update()

    def paintEvent(self, e):
        if self.q is None or self.q.isNull():
            return super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        s = self.q.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        p.drawPixmap((self.width() - s.width()) // 2, (self.height() - s.height()) // 2, s.width(), s.height(), self.q)


class Stack(QStackedWidget):
    """Only the page on screen decides how narrow it can get."""

    def minimumSizeHint(self):
        w = self.currentWidget()
        return w.minimumSizeHint() if w else super().minimumSizeHint()


class Card(QWidget):
    """Shown while the chosen arena is not extracted."""

    def __init__(self, extract, scan):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(32, 24, 32, 24)
        v.setSpacing(10)
        self.pic, self.title = Picture(), label("ROCKET LEAGUE PORTING", "big")
        self.text = label("Scan the game files, choose an arena on the left and extract it to see it here in 3D.", "muted")
        self.go = button("Extract Map", extract, "primary", "extract")
        self.scan = button("Scan Game Files", scan, "primary", "scan")
        self.pic.hide()
        v.addWidget(self.pic, 1)
        self.gap = QWidget()
        v.addWidget(self.gap, 1)
        v.addWidget(self.title)
        v.addWidget(self.text)
        h = QHBoxLayout()
        h.addWidget(self.go)
        h.addWidget(self.scan)
        h.addStretch(1)
        v.addLayout(h)
        self.low = QWidget()
        v.addWidget(self.low, 1)
        self.go.hide()

    def show_map(self, title, text, picture, can):
        self.title.setText(title)
        self.text.setText(text)
        self.pic.show_file(picture)
        self.pic.setVisible(bool(picture))
        for g in (self.gap, self.low):
            g.setVisible(not picture)
        self.go.setVisible(can)
        self.scan.hide()


class TextureView(QWidget):
    back = pyqtSignal()

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("viewbar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 5, 8, 5)
        h.addWidget(button("Back to the arena", self.back.emit, "flat"))
        self.group = QButtonGroup(self)
        for i, t in enumerate(("RGB", "R", "G", "B", "A")):
            b = button(t, self._show, "flat", tip={"RGB": "Colour"}.get(t, f"Only the {dict(R='red', G='green', B='blue', A='alpha')[t] if t != 'RGB' else ''} channel"))
            b.setCheckable(True)
            b.setChecked(i == 0)
            self.group.addButton(b, i)
            h.addWidget(b)
        self.info = label("", "muted", False)
        h.addSpacing(12)
        h.addWidget(self.info, 1)
        h.addWidget(button("Show file", lambda: reveal(self.path), icon="folder"))
        v.addWidget(bar)
        self.scene, self.view = QGraphicsScene(), QGraphicsView()
        self.view.setScene(self.scene)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.view.setStyleSheet(f"background: {st.BG}; border: none;")
        self.view.wheelEvent = self._zoom
        v.addWidget(self.view, 1)
        self.path, self.a = "", None

    def _zoom(self, e):
        k = 1.2 ** (e.angleDelta().y() / 120)
        self.view.scale(k, k)

    def open(self, folder, t):
        from ..gl.textures import read_image
        self.path = os.path.join(folder, t["file"]) if t.get("file") else ""
        self.a = None
        size = f"{t['width']} × {t['height']}" if t.get("width") else ""
        saved = f"saved at {t['out_width']} × {t['out_height']}" if t.get("out_width") and t.get("width") and t["out_width"] != t["width"] else ""
        self.info.setText("   ".join(x for x in (t["name"], size, saved, (t.get("format") or t.get("kind", "")).removeprefix("PF_"), "sRGB" if t.get("srgb") else "linear",
                                                " / ".join(dict.fromkeys(t.get("address") or [])), t.get("error", "")) if x))
        self.info.setToolTip(t["path"])
        self.scene.clear()
        if self.path and os.path.exists(self.path):
            try:
                a = read_image(self.path)
                if a.dtype != np.uint8:
                    rgb = np.clip(a[..., :3] / (1 + a[..., :3]), 0, 1) ** (1 / 2.2) * 255
                    a = np.dstack([rgb, np.full(a.shape[:2], 255)]).astype(np.uint8)
                self.a = np.ascontiguousarray(a)
            except (OSError, ValueError) as ex:
                self.info.setText(f"{t['name']}: {ex}")
        self._show(True)

    def _show(self, fit=False):
        if self.a is None:
            return
        k, (h, w) = self.group.checkedId(), self.a.shape[:2]
        if k == 0:
            b = np.ascontiguousarray(self.a[..., :3])
            q = QImage(b.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)
        else:
            q = QImage(self.a[..., k - 1].tobytes(), w, h, w, QImage.Format.Format_Grayscale8)
        self.scene.clear()
        self.scene.addPixmap(QPixmap.fromImage(q.copy()))
        self.scene.setSceneRect(0, 0, w, h)
        if fit:
            self.view.resetTransform()
            QTimer.singleShot(0, lambda: self.view.fitInView(0, 0, w, h, Qt.AspectRatioMode.KeepAspectRatio))


class SettingsDialog(QDialog):
    look = pyqtSignal(dict)                 # shown at once, kept with Save

    def __init__(self, parent, store):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(500)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 12, 16, 16)
        self.tabs = QTabWidget()
        v.addWidget(self.tabs)
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(6, 16, 6, 6)
        f.setVerticalSpacing(12)
        self.parallel = QSpinBox()
        self.parallel.setRange(1, 4)
        self.parallel.setValue(store.settings["parallel"])
        self.tex = QComboBox()
        for n, t in SIZES[1:]:
            self.tex.addItem(t, n)
        self.tex.setCurrentIndex(max(0, self.tex.findData(store.settings["preview_texture"])))
        self.animate = QCheckBox("Play animations in the preview")
        self.animate.setChecked(store.settings["animate"])
        f.addRow("Tasks running at once", self.parallel)
        f.addRow("Preview textures", self.tex)
        f.addRow(self.animate)
        f.addRow(label("Folders, Blender and package keys are on the Game Installation page.", "muted"))
        f.addRow(label(f"Version {__version__}. Oodle: {oodle.available() or 'not found, materials are rebuilt from their textures'}", "muted"))
        self.tabs.addTab(w, "General")
        self.tabs.addTab(self._customize({**st.DEFAULT, **st.upgrade(store.settings["look"])}), "Customize")
        self.tabs.addTab(self._credits(), "Contact and Credits")
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        v.addWidget(b)

    def _credits(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 16, 8, 8)
        v.setSpacing(10)
        pic, r = QLabel(), self.devicePixelRatioF()
        q = QPixmap(os.path.join(paths.ROOT, "assets", "F2K.png"))
        if not q.isNull():
            q = q.scaledToHeight(round(22 * r), Qt.TransformationMode.SmoothTransformation)
            q.setDevicePixelRatio(r)
            pic.setPixmap(q)
            pic.setAccessibleName("Fusuro2K")
            v.addWidget(pic)
        v.addWidget(label("Developed and tested by Fusuro2K", "head"))
        v.addWidget(label("This program is free of use, any questions contact me on discord: Fusuro2K"))
        v.addWidget(label("Decryption repositories by ShinyEmii", "head"))
        for n in ("Toga-Files", "Toga-Assets"):
            u = f"https://github.com/ShinyEmii/{n}"
            t = label(f'<a href="{u}" style="color: {st.ACCENT_HOVER}">github.com/ShinyEmii/{n}</a>')
            t.setOpenExternalLinks(True)
            v.addWidget(t)
        v.addWidget(label("Rocket League is a trademark of Psyonix LLC. This program is not made or endorsed by Psyonix.", "muted"))
        v.addStretch(1)
        return w

    def _customize(self, k):
        self.k = k
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(6, 16, 6, 6)
        f.setVerticalSpacing(12)
        self.theme = QComboBox()
        self.theme.addItems(list(st.THEMES))
        self.theme.currentTextChanged.connect(lambda t: self._set(theme=t))
        f.addRow("Theme", self.theme)
        self.colours = Swatches(9, 26)
        self.colours.chosen.connect(lambda c: self._set(accent=c))
        h = QHBoxLayout()
        h.addWidget(self.colours, 1)
        h.addWidget(button("Other", lambda: self._ask("accent"), tip="Choose any accent colour"))
        f.addRow("Accent colour", h)
        self.family = QFontComboBox()
        self.family.setEditable(False)
        self.family.currentFontChanged.connect(lambda q: self._set(family=q.family()))
        f.addRow("Font", self.family)
        self.numbers = {}
        for key, t, lo, hi, unit in (("font", "Text size", 12, 18, " px"), ("density", "Spacing", 2, 12, ""), ("radius", "Corner roundness", 0, 14, " px")):
            x, n = QSlider(Qt.Orientation.Horizontal), label("", "muted", False)
            x.setRange(lo, hi)
            x.setAccessibleName(t)
            n.setMinimumWidth(40)
            x.valueChanged.connect(lambda v, key=key, n=n, unit=unit: (n.setText(f"{v}{unit}"), self._set(**{key: v})))
            h = QHBoxLayout()
            h.addWidget(x, 1)
            h.addWidget(n)
            f.addRow(t, h)
            self.numbers[key] = x
        self.side = QComboBox()
        self.side.addItem("Left", "left")
        self.side.addItem("Right", "right")
        self.side.currentIndexChanged.connect(lambda _: self._set(side=self.side.currentData()))
        f.addRow("Menu side", self.side)
        self.names = QCheckBox("Show names in the menu")
        self.names.toggled.connect(lambda v: self._set(nav_text=v))
        f.addRow(self.names)
        h = QHBoxLayout()
        self.stage = Swatches(6, 26)
        self.stage.chosen.connect(lambda c: self._set(stage=c))
        h.addWidget(self.stage, 1)
        h.addWidget(button("Other", lambda: self._ask("stage"), tip="Choose any background for the item preview"))
        f.addRow("Item preview background", h)
        f.addRow(button("Restore the original look", self._reset))
        self._show()
        return w

    def _show(self):
        """Controls from values, without announcing changes."""
        k, self.k = self.k, None
        self.theme.setCurrentText(k["theme"])
        self.family.setCurrentFont(QFont(k["family"]))
        for key, x in self.numbers.items():
            x.setValue(k[key])
        self.side.setCurrentIndex(self.side.findData(k["side"]))
        self.names.setChecked(k["nav_text"])
        self.k = k
        self._colours()

    def _colours(self):
        """The swatches, with a chosen colour of the user's own at the end."""
        for w, key, preset in ((self.colours, "accent", st.ACCENTS), (self.stage, "stage", ("#23272e", "#000000", "#4b5563", "#9aa4b2", "#dfe3e8"))):
            own = [] if self.k[key] in preset else [self.k[key]]
            w.fill([(c, c, c) for c in (*preset, *own)])
            w.select(self.k[key])

    def _set(self, **v):
        if self.k is None:
            return
        self.k.update(v)
        self.look.emit(dict(self.k))
        if "accent" in v or "stage" in v or "theme" in v:
            QTimer.singleShot(0, self._colours)

    def _ask(self, key):
        q = QColorDialog.getColor(QColor(self.k[key]), self, "Colour")
        if q.isValid():
            self._set(**{key: q.name()})

    def _reset(self):
        self.k = dict(st.DEFAULT)
        self._show()
        self._set(theme=self.k["theme"])

    def values(self):
        return {"parallel": self.parallel.value(), "preview_texture": self.tex.currentData(), "animate": self.animate.isChecked(), "look": self.k}


class JobRow(QWidget):
    def __init__(self, job):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(12, 3, 8, 3)
        self.t, self.bar, self.m = label(job.title, "", False), QProgressBar(), label("Waiting", "muted", False)
        self.t.setFixedWidth(230)
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(220)
        h.addWidget(self.t)
        h.addWidget(self.bar)
        h.addWidget(self.m, 1)
        h.addWidget(button("Cancel", job.cancel, "flat"))
        job.progress.connect(lambda f, m: (self.bar.setValue(int(f * 1000)), self.m.setText(f"{f * 100:.0f}%  {m}")))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rocket League Porting")
        self.resize(1560, 940)
        self.store, self.queue = Store(), None
        self.queue = Queue(self.store.settings["parallel"])
        self.worker = Worker(self._base)
        self.pictures = Pictures(self.worker)
        self.wanted = self.building = self.item = None       # item preview: waiting, being built, on screen
        self.current, self.scene_path, self.inspected, self.material_users = None, "", {}, {}
        os.makedirs(os.path.join(paths.DATA_DIR, "logs"), exist_ok=True)
        self.log_path = os.path.join(paths.DATA_DIR, "logs", time.strftime("%Y-%m-%d.log"))
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._toolbar())
        self.split = QSplitter()
        self.split.setHandleWidth(1)
        self.split.setChildrenCollapsible(False)
        self.left = self._left()
        self.split.addWidget(self.left)
        self.split.addWidget(self._center())
        self.inspector = Inspector(self.store)
        self.inspector.setMinimumWidth(320)
        self.look = {**st.DEFAULT, **st.upgrade(self.store.settings["look"])}
        self.panel = ItemPanel(self.store)
        self.right = QStackedWidget()
        self.right.addWidget(self.inspector)
        self.right.addWidget(self.panel)
        self.split.addWidget(self.right)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([700, 500, 350])
        v.addWidget(self.split, 1)
        v.addWidget(self._footer())
        i = self.inspector
        i.visibility.connect(self._visibility)
        i.save.connect(self.export)
        i.send.connect(self.send)
        i.isolate.connect(self.toggle_isolate)
        i.hide_selection.connect(self.hide_selection)
        for key, fn in (("I", self.toggle_isolate), ("H", self.hide_selection), ("Alt+H", self.show_all), ("Escape", self.clear_selection), ("Ctrl+F", self._focus_search)):
            QShortcut(QKeySequence(key), self, activated=fn)
        self.panel.controls.connect(self.itemview.controls)
        self.panel.export.connect(self.export_item)
        self.panel.send.connect(lambda o: self.export_item(o, True))
        w = self.worker
        w.catalogue.connect(self._catalogue)
        w.built.connect(self._built)
        w.failed.connect(self._build_failed)
        w.log.connect(self.log)
        w.progress.connect(lambda f, m: self.status.setText(f"{m}, {f * 100:.0f}%") if self.building and f < 1 else None)
        self.itemview.vp.loaded.connect(self._item_loaded)
        self.itemview.vp.failed.connect(lambda m: self.fail("Preview", m))
        self.apply_look(self.look)
        self._show_target()
        g = self.store.settings["geometry"]
        if g:
            self.restoreGeometry(QByteArray.fromHex(g.encode()))
        self.log("info", f"Rocket League Porting {__version__}")
        # An error in one action must be reported, not close the program.
        sys.excepthook = self._crash
        QTimer.singleShot(0, self.scan)

    # -- layout ------------------------------------------------------------
    def _toolbar(self):
        w = QWidget()
        w.setObjectName("bar")
        h = QHBoxLayout(w)
        h.setContentsMargins(14, 9, 14, 9)
        h.setSpacing(8)
        self.mark = QLabel()
        h.addWidget(self.mark)
        h.addWidget(st.caps(label("", "brand", False), 1.0))
        h.addSpacing(18)
        self.b_scan = button("Scan Game Files", self.scan, icon="scan")
        self.b_extract = button("Extract Map", self.extract_current, "primary", "extract")
        self.b_export = button("Export to Blender", lambda: self.export(self.inspector.scope.currentData()), icon="export")
        self.b_extract.setEnabled(False)
        self.b_export.setEnabled(False)
        self.target = QComboBox()
        for k, t in bridge.TARGETS.items():
            self.target.addItem(t, k)
        self.target.setCurrentIndex(max(0, self.target.findData(self.store.settings["target"])))
        self.target.setToolTip("Program the exports are made for")
        self.target.setAccessibleName("Export to")
        self.target.activated.connect(self._target)
        for b in (self.b_scan, self.b_extract, self.b_export):
            h.addWidget(b)
        h.addStretch(1)
        h.addWidget(label("Export to", "muted", False))
        h.addWidget(self.target)
        h.addSpacing(10)
        h.addWidget(button("Settings", self.settings, icon="settings"))
        return w

    def _left(self):
        w = QWidget()
        self.left_box = h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.pages = QStackedWidget()
        self.pages.setMinimumWidth(330)
        self.p_install = InstallPage(self.store, self.install_addon, self.update_keys)
        self.p_maps = MapsPage()
        self.p_car = GaragePage(self.store, self.pictures)
        self.p_ball = ProductPage("ball", "Balls", "Every ball of the game: the standard one and those of modes and events.", self.pictures, self.store)
        self.p_boost = ProductPage("boost", "Boost Trails", "Choose a boost. In Blender it follows a path you can edit.", self.pictures, self.store)
        self.p_goal = ProductPage("explosion", "Goal Explosions", "Choose an explosion to see it play.", self.pictures, self.store)
        self.p_power = ProductPage("power", "Rumble Powers", "Every power as it acts in a match, with stand-in cars and ball.", self.pictures, self.store)
        self.p_meshes = ListPage("Static Meshes", "Open an extracted arena to see its meshes.")
        self.p_tex = TexturesPage()
        self.p_mats = ListPage("Materials", "Open an extracted arena to see its materials.")
        self.p_env = EnvironmentPage()
        self.p_hist = HistoryPage(self.store)
        self.item_pages = (self.p_car, self.p_ball, self.p_boost, self.p_goal, self.p_power)
        self.nav, self.nav2 = QListWidget(), QListWidget()
        main = (("Maps", "maps", self.p_maps), ("Vehicles", "car", self.p_car), ("Balls", "ball", self.p_ball), ("Boost Trails", "boost", self.p_boost), ("Goal Explosions", "burst", self.p_goal), ("Rumble Powers", "power", self.p_power),
                ("Export History", "history", self.p_hist), ("Game Installation", "game", self.p_install))
        small = (("Static Meshes", "mesh", self.p_meshes), ("Textures", "texture", self.p_tex), ("Materials", "material", self.p_mats), ("Environment Assets", "env", self.p_env))
        self.nav_rows = []
        for nav, name, rows, size in ((self.nav, "nav", main, 18), (self.nav2, "nav2", small, 14)):
            nav.setObjectName(name)
            nav.setIconSize(QSize(size, size))
            nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            for t, ic, p in rows:
                i = QListWidgetItem(st.icon(ic, st.MUTED), t)
                i.setToolTip(t)
                i.setData(Qt.ItemDataRole.UserRole, p)
                i.setFont(st.caps(QLabel(), 0.4).font()) if nav is self.nav else None
                nav.addItem(i)
                self.nav_rows.append((i, t, ic))
                self.pages.addWidget(p)
            nav.itemClicked.connect(lambda i: self.go(i.data(Qt.ItemDataRole.UserRole)))
            nav.itemActivated.connect(lambda i: self.go(i.data(Qt.ItemDataRole.UserRole)))
            nav.currentItemChanged.connect(lambda i, _, n=nav: self.go(i.data(Qt.ItemDataRole.UserRole)) if i is not None and n.hasFocus() else None)
        self.nav2.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side = QWidget()
        side.setObjectName("side")
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.nav, 1)
        self.navhead = label("Open arena", "navhead", False)
        v.addWidget(self.navhead)
        v.addWidget(self.nav2)
        self.side = side
        self.p_install.changed.connect(self._install_changed)
        self.p_maps.selected.connect(self.choose)
        self.p_maps.extract.connect(self.extract)
        self.p_meshes.chosen.connect(self._meshes_chosen)
        self.p_mats.chosen.connect(self._materials_chosen)
        self.p_tex.chosen.connect(self._texture_chosen)
        self.p_env.chosen.connect(lambda ids: self.isolate(ids))
        self.p_env.located.connect(self._locate)
        self.p_hist.redo.connect(self._redo)
        for p in self.item_pages:
            p.want.connect(self._want)
        self.nav.setCurrentRow(0)
        h.addWidget(self.side)
        h.addWidget(self.pages, 1)
        return w

    def _center(self):
        self.stack = Stack()
        self.stack.currentChanged.connect(lambda _: self.stack.updateGeometry())
        self.card = Card(self.extract_current, self.scan)
        self.stack.addWidget(self.card)
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("viewbar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 5, 8, 5)
        h.setSpacing(2)
        self.view_group = QButtonGroup(self)
        for i, (k, t, tip) in enumerate(VIEWS):
            b = button(t, self._view_mode, "flat", tip=tip)
            b.setCheckable(True)
            b.setChecked(i == 0)
            self.view_group.addButton(b, i)
            h.addWidget(b)
        self.edges = button("Edges", self._view_mode, "flat", tip="Draw the edges on top")
        self.edges.setCheckable(True)
        h.addWidget(self.edges)
        h.addStretch(1)
        self.compare = QComboBox()
        self.compare.setMinimumWidth(150)
        self.compare.setToolTip("Compare with the game's own picture or another extracted arena")
        self.compare.activated.connect(self._compare)
        h.addWidget(self.compare)
        h.addWidget(button("", lambda: self.vp.frame() if self.vp.r and self.vp.r.selected else self.vp.home(), "flat", "frame", "Frame the selection or the whole arena (F)"))
        v.addWidget(bar)
        self.vsplit = QSplitter()
        self.vsplit.setHandleWidth(2)
        self.vp = Viewport(self.store.settings["animate"])
        self.vp.picked.connect(self._picked)
        self.vp.loaded.connect(self._loaded)
        self.vp.failed.connect(lambda m: self.fail("Preview", m))
        self.vp.streaming.connect(self._streaming)
        self.vsplit.addWidget(self.vp)
        self.other = QStackedWidget()
        self.ref = Picture()
        self.other.addWidget(self.ref)
        self.vp2 = None
        self.other.hide()
        self.vsplit.addWidget(self.other)
        v.addWidget(self.vsplit, 1)
        self.diff = label("", "muted")
        self.diff.setContentsMargins(12, 6, 12, 6)
        self.diff.hide()
        v.addWidget(self.diff)
        self.stack.addWidget(w)
        self.texview = TextureView()
        self.texview.back.connect(lambda: self._view(1))
        self.stack.addWidget(self.texview)
        self.itemview = ItemView(self.store)
        self.stack.addWidget(self.itemview)
        return self.stack

    def _footer(self):
        w = QWidget()
        w.setObjectName("foot")
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(0)
        v.addLayout(self.rows)
        self.logbox = QWidget()
        lv = QVBoxLayout(self.logbox)
        lv.setContentsMargins(12, 4, 12, 4)
        h = QHBoxLayout()
        self.level = QComboBox()
        self.level.addItems(["All messages", "Warnings and errors", "Errors"])
        self.level.currentIndexChanged.connect(self._show_log)
        h.addWidget(self.level)
        h.addStretch(1)
        h.addWidget(button("Open log file", lambda: reveal(self.log_path), icon="folder"))
        lv.addLayout(h)
        self.logview = QPlainTextEdit()
        self.logview.setReadOnly(True)
        self.logview.setMaximumBlockCount(3000)
        self.logview.setFixedHeight(170)
        lv.addWidget(self.logview)
        self.logbox.hide()
        v.addWidget(self.logbox)
        s = QWidget()
        sh = QHBoxLayout(s)
        sh.setContentsMargins(12, 3, 8, 3)
        self.status = label("Ready", "muted", False)
        sh.addWidget(self.status, 1)
        self.hint = label("Drag to orbit, right drag to look, middle drag to pan, wheel to zoom, W A S D to fly", "muted", False)
        sh.addWidget(self.hint)
        self.b_log = button("Log", lambda: self.logbox.setVisible(self.b_log.isChecked()), "flat")
        self.b_log.setCheckable(True)
        sh.addWidget(self.b_log)
        v.addWidget(s)
        self.messages = []
        return w

    # -- log and tasks -----------------------------------------------------
    def log(self, level, text):
        line = time.strftime("%H:%M:%S"), level, text
        self.messages = (self.messages + [line])[-3000:]
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write("  ".join((line[0], level.upper().ljust(7), text)) + "\n")
        if self._wanted(level):
            self.logview.appendPlainText(f"{line[0]}  {text}" if level == "info" else f"{line[0]}  {level.upper()}: {text}")
        if level == "error":
            self.b_log.setText("Log (errors)")

    def _wanted(self, level):
        return {"info": 0, "warning": 1, "error": 2}.get(level, 0) >= self.level.currentIndex()

    def _show_log(self):
        self.logview.setPlainText("\n".join(f"{t}  {m}" if lv == "info" else f"{t}  {lv.upper()}: {m}" for t, lv, m in self.messages if self._wanted(lv)))

    def _crash(self, kind, value, tb):
        import traceback
        text = "".join(traceback.format_exception(kind, value, tb))
        sys.stderr.write(text) if sys.stderr else None
        self.log("error", text)
        self.status.setText(f"Something went wrong: {value}. Details are in the log.")

    def fail(self, what, why):
        self.log("error", f"{what}: {why}")
        self.status.setText(f"{what} failed: {why.splitlines()[0][:160] if why else 'see the log'}")

    def run(self, job, then, quiet=False):
        """Queue a task with a progress row; ``then(ok, job)`` runs at the end."""
        row = None if quiet else JobRow(job)
        if row:
            self.rows.addWidget(row)
        job.log.connect(self.log)

        def end(ok):
            if row:
                self.rows.removeWidget(row)
                row.deleteLater()
            if job.state == "cancelled":
                self.log("info", f"{job.title}: cancelled")
                self.status.setText(f"{job.title}: cancelled")
            elif not ok:
                self.fail(job.title, job.error)
            then(ok, job)
        job.finished.connect(end)
        return self.queue.add(job)

    def _base(self):
        s = self.store.settings
        return [*(["--game", s["game"]] if s["game"] else []), *(["--keys", s["keys"]] if s["keys"] and os.path.isfile(s["keys"]) else [])]

    # -- game --------------------------------------------------------------
    def scan(self):
        s = self.store.settings
        found = detect()
        root = validate(s["game"]) if s["game"] else (found[0].root if found else None)
        if not root:
            self.go(self.p_install)
            self._status(None)
            self.fail("Scan", "Rocket League was not found. Choose its folder on the Game Installation page.")
            return
        self.p_install.rows["game"].setPlaceholderText(root)
        self.b_scan.setEnabled(False)

        def done(ok, job):
            self.b_scan.setEnabled(True)
            if ok:
                self.p_maps.set_maps(job.result["maps"])
                self._extracted()
                n = len(job.result["maps"])
                self.status.setText(f"{n} arenas found in {root}")
                self.log("info", f"{n} arenas found in {root}")
                self._status(root)
                self._pictures()
                if not self.current and s["map"]:
                    self.p_maps.select(s["map"])
        self.run(Job("Scanning game files", [*self._base(), "maps"]), done)

    def _pictures(self):
        job = Job("Loading arena pictures", [*self._base(), "pictures", "--out", os.path.join(paths.CACHE_DIR, "pictures")])

        def have(d):
            self.p_maps.pictures[d["map"]] = d["file"]
            low = d["map"].lower()
            for m in self.p_maps.maps:
                if m["package"].lower() == low:
                    self.p_maps.pictures[m["package"]] = d["file"]
            self.p_maps.list.viewport().update()
        job.item.connect(have)

        def done(ok, _):
            if self.current and self.arena_view() == 0:
                self._card()
        self.run(job, done, quiet=True)

    def _status(self, root):
        rows = [("ok", f"Rocket League: {root}") if root else ("bad", "Rocket League was not found")]
        if self.p_maps.maps:
            n, lock = len(self.p_maps.maps), sum(m["state"] == "locked" for m in self.p_maps.maps)
            rows.append(("ok", f"{n - lock} arenas can be read"))
            from ..core import toga
            rows.append(("ok", f"{toga.count()} decryption keys from ShinyEmii's lists") if toga.count() else ("warn", "No keys downloaded yet: press Update decryption keys"))
            if lock:
                rows.append(("warn", f"{lock} arenas are encrypted with other keys"))
        o = oodle.available()
        rows.append(("ok", "Oodle library found: materials come from the game's shaders") if o else
                    ("warn", "Oodle library not found: put oo2core_9_win64.dll in the tools folder. Until then materials are rebuilt from their textures"))
        exe = self.blender()

        def have(v, _):
            if not exe:
                rows.append(("warn", "Blender was not found"))
            else:
                t = ".".join(map(str, v)) if v else "unknown version"
                rows.append(("ok" if v and v >= (5, 0, 0) else "bad", f"Blender {t}" + ("" if v and v >= (5, 0, 0) else ": 5.0 or newer is needed")))
            self.p_install.show_status(rows)
        self.p_install.rows["blender"].setPlaceholderText(exe or "Not found")
        Call(lambda: bridge.version(exe) if exe else None, have)

    def _install_changed(self, d):
        if "exports" in d:
            self._extracted()
        else:
            if self.worker.p is not None and set(d) & {"game", "keys"}:
                self.worker.restart()
            self.scan()

    def blender(self):
        s = self.store.settings["blender"]
        return s if s and os.path.isfile(s) else next(iter(bridge.find_blenders()), "")

    def install_addon(self):
        exe = self.blender()
        if not exe:
            return self.fail("Add-on", "Choose Blender on this page first")
        self.run(Job("Installing the Blender add-on", ["addon", "--blender", exe]),
                 lambda ok, j: self.status.setText(f"Add-on installed in Blender {j.result['blender']}") if ok else None)

    def update_keys(self):
        """Ask the public lists for keys and names again, then read the game with them."""
        def done(ok, j):
            if ok:
                self.status.setText(f"{j.result['keys']} keys and {j.result['names']} item names ready")
                self.worker.restart()
                self.scan()
        self.run(Job("Updating decryption keys", ["keys"]), done)

    def _exports(self):
        return self.store.settings["exports"] or paths.DEFAULT_EXPORTS

    def _extracted(self):
        self.p_maps.extracted = {m["package"] for m in self.p_maps.maps if os.path.isfile(self._scene_of(m["package"]))}
        self.p_maps.refresh()
        whole = [m for m in self.p_maps.maps if m["package"] in self.p_maps.extracted and "part_of" not in m]
        self.itemview.arenas({m["name"]: self._scene_of(m["package"]) for m in whole})
        self._compare_items()

    def _map(self, package) -> dict:
        return next((m for m in self.p_maps.maps if m["package"] == package), {"package": package, "name": package})

    def _scene_of(self, package) -> str:
        """Folders carry the arena's name; version 0.2 used the package's."""
        new = os.path.join(self._exports(), self._map(package)["name"], "scene.json")
        old = os.path.join(self._exports(), package, "scene.json")
        return old if os.path.isfile(old) and not os.path.isfile(new) else new

    # -- choosing and extracting --------------------------------------------
    def choose(self, m):
        same = self.current and self.current["package"] == m["package"]
        self.current = m
        self.b_extract.setEnabled(m["state"] == "ok")
        done = m["package"] in self.p_maps.extracted
        self.b_extract.setText("Extract Again" if done else "Extract Map")
        if done:
            if not (same and self.scene_path):
                self.open(m["package"])
            return
        self.scene_path = ""
        self.b_export.setEnabled(False)
        self.vp.close_scene()
        self._clear_pages()
        self._card()
        if m["state"] == "ok" and m["package"] not in self.inspected:
            job = Job("Counting contents", [*self._base(), "inspect", m["package"]])

            def have(ok, j):
                if ok:
                    self.inspected[m["package"]] = j.result
                    if self.current is m and not self.scene_path:
                        self._card()
            self.run(job, have, quiet=True)

    def _clear_pages(self):
        self.inspector.set_scene(None)
        self.p_meshes.fill([], [])
        self.p_mats.fill([], [])
        self.p_tex.fill("", [])
        self.p_env.tree.clear()
        self.p_env.say("Open an extracted arena to see its lighting.")

    def _card(self):
        m = self.current
        if self.status.text().startswith("Preparing textures"):
            self.status.setText("")
        if m["state"] == "locked":
            text = "This arena is encrypted with a key this program does not have. If you have the key, add it in a text file on the Game Installation page."
        elif m["state"] != "ok":
            text = f"This package cannot be read: {m['state']}"
        else:
            d = self.inspected.get(m["package"])
            text = ("The game loads this arena as one piece of " + self._map(m["part_of"])["name"] + ". Extract that arena to get everything together." if "part_of" in m
                    else "Extract this arena to see it in 3D and export it.") + (
                f"\n{d['objects'] - d['hidden']} objects, {d['meshes']} static meshes, {d['lights']} lights, {len(d['levels'])} levels." if d else "")
        self.card.show_map(" ".join(x for x in (m["title"], m["variant"]) if x), text, self.p_maps.pictures.get(m["package"]), m["state"] == "ok")
        d = self.inspected.get(m["package"])
        self.inspector.set_map(m, extra=[("Size on disk", size_text(m["size"]))] + ([(k, n) for k, n in d["categories"].items()] if d else []))
        self._view(0)

    def extract_current(self):
        if self.current and self.current["state"] == "ok":
            self.extract([self.current["package"]])

    def extract(self, maps, values=None):
        v = values or self.inspector.values()
        busy = {j.args[-1] for j in self.queue.jobs if "extract" in j.args}
        for m in maps:
            if m in busy:
                continue
            args = [*self._base(), "extract", "--out", self._exports(), "--max-texture", str(v["max_texture"])]
            args += [f for k, f in (("lods", "--lods"), ("no_hidden", "--no-hidden"), ("no_baked", "--no-baked"), ("scripted_levels", "--scripted-levels")) if v[k]]

            def done(ok, job, m=m, v=v):
                if job.state == "cancelled":
                    return
                files = [i["scene"] for i in job.items]
                self.store.add_history("extract", f"Extracted {self._map(m)['name']}", ok, files, f"{job.items[0]['seconds']} s" if files else job.error[:80], {"do": "extract", "map": m, "values": v})
                self.p_hist.refresh()
                self._extracted()
                if ok:
                    self.status.setText(f"{self._map(m)['name']} extracted in {job.items[0]['seconds']} s")
                    if self.current and self.current["package"] == m:
                        self.b_extract.setText("Extract Again")
                        self.open(m)
            self.run(Job(f"Extracting {self._map(m)['name']}", [*args, m]), done)

    def open(self, package):
        path = self._scene_of(package)
        again = path == self.scene_path
        self.scene_path = path
        self._view(1)
        self.status.setText(f"Opening {self._map(package)['name']}")
        self.vp.open(path, self.store.settings["preview_texture"], keep_view=again)
        self.store.set(map=package)

    def _loaded(self):
        d = self.vp.data
        self.doc = d.doc
        d.doc["map"] = self._map(d.doc.get("package") or d.doc["map"])["name"]       # 0.2 stored the name of the package
        self._view_mode()
        self.inspector.set_scene(d.doc, d.missing)
        m = self.current
        self.inspector.name.setText(" ".join(x for x in (m["title"], m["variant"]) if x) if m else d.doc["map"])
        self.b_export.setEnabled(True)
        if self.arena_view() == 0:
            self._view(1)
        uses, cats, self.material_users = {}, {}, {}
        for o in d.doc["objects"]:
            uses[o["mesh"]] = uses.get(o["mesh"], 0) + len(o.get("instances") or [0])
            cats.setdefault(o["mesh"], set()).add("Hidden" if o["hidden"] else o["category"])
            for p in o["materials"]:
                self.material_users.setdefault(p, set()).add(o["id"])
        self.p_meshes.fill([(x["name"], f"{x['tris']:,} triangles, used {uses.get(k, 0)}×", k, cats.get(k, set()), None) for k, x in sorted(d.doc["meshes"].items(), key=lambda kv: kv[1]["name"].lower())],
                           sorted({c for s in cats.values() for c in s}))

        def swatch(x):
            c = x.get("simple", {}).get("color") or [0, 0, 0]
            top = max(1.0, *c)
            return [int(255 * (max(0, v) / top) ** (1 / 2.2)) for v in c]
        blend = lambda x: x["blend"][6:]
        self.p_mats.fill([(x["name"], f"{blend(x)}, {'game shader' if x['source'] == 'shader' else 'rebuilt from textures'}", k, {blend(x), "Approximated" if x.get("notes") or x["source"] != "shader" else ""}, swatch(x))
                          for k, x in sorted(d.doc["materials"].items(), key=lambda kv: kv[1]["name"].lower())], [*sorted({blend(x) for x in d.doc["materials"].values()}), "Approximated"])
        self.p_tex.fill(d.dir, list(d.doc["textures"].values()))
        self.p_env.fill(d.doc, shared.settings(d.doc))
        for f in d.missing:
            self.log("warning", f"Missing file: {f}")
        self.status.setText(f"{d.doc['map']} opened")
        if self.compare.currentIndex() > 0:
            self._compare()

    def _streaming(self, f):
        if self.vp.data is None:
            return
        self.status.setText(f"Preparing textures and materials, {f * 100:.0f}%" if f < 1 else f"{self.vp.data.doc['map']} ready")
        if f >= 1:
            for e in self.vp.r.errors:
                self.log("warning", e)
            self.vp.r.errors = []

    # -- viewing -----------------------------------------------------------
    def go(self, page):
        """Show a page with the centre and right side that belong to it."""
        for nav in (self.nav, self.nav2):
            nav.blockSignals(True)
            row = next((i for i in range(nav.count()) if nav.item(i).data(Qt.ItemDataRole.UserRole) is page), -1)
            nav.setCurrentRow(row)
            if row < 0:
                nav.clearSelection()
            nav.blockSignals(False)
        self.pages.setCurrentWidget(page)
        items = page in self.item_pages
        for b in (self.b_extract, self.b_export):
            b.setVisible(not items)
        self.right.setCurrentIndex(int(items))
        self._proportions(items)
        if items:
            if self.stack.currentIndex() != 3:
                self._arena_view = self.stack.currentIndex()
            self.stack.setCurrentIndex(3)
            self.worker.start()
            kind = self._kind(page)
            if page.cat is None:
                self.status.setText("Reading the item list")
            elif not self.item or self.item[0] != kind:
                self.panel.set_doc(None)
                self.panel.set_item("", kind, {})
                self.itemview.clear()
                if self.building is self.item:       # it was still loading
                    self.building = None
                self.item = None
                page.again()
        else:
            if self.stack.currentIndex() == 3:
                self.stack.setCurrentIndex(self._arena_view)
            if self.stack.currentIndex() == 2 and page is not self.p_tex:
                self.stack.setCurrentIndex(1)

    def _proportions(self, items):
        """Items get a wide list and a narrow preview, arenas the other way round. Sizes the user drags are kept for each."""
        total = sum(self.split.sizes())
        if items == self._wide or total < 600:
            return
        at = [self.split.indexOf(x) for x in (self.left, self.stack, self.right)]
        if self._wide is not None:
            now = self.split.sizes()
            self._sizes[self._wide] = [now[i] / total for i in at]
        self._wide = items
        side = 360 / total
        want = self._sizes.get(items) or [540 / total, 0.0, side]
        if not self._sizes.get(items):
            centre = 0.30 if items else 1 - want[0] - side
            want = [1 - side - centre, centre, side]
        out = [0, 0, 0]
        for i, x in zip(at, want):
            out[i] = round(x * total)
        for x, k in zip((self.left, self.stack), (1, 0) if items else (0, 1)):
            self.split.setStretchFactor(self.split.indexOf(x), k)
        self.split.setSizes(out)

    _wide = None
    _sizes: dict = {}

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, lambda: self._proportions(self.pages.currentWidget() in self.item_pages))

    def _kind(self, page):
        return {self.p_car: "car", self.p_ball: "ball", self.p_boost: "boost", self.p_goal: "explosion", self.p_power: "power"}.get(page)

    _arena_view = 0

    def _view(self, i):
        """Centre view of the arena side; waits while an item page is open."""
        if self.stack.currentIndex() == 3:
            self._arena_view = i
        else:
            self.stack.setCurrentIndex(i)

    def arena_view(self) -> int:
        return self._arena_view if self.stack.currentIndex() == 3 else self.stack.currentIndex()

    # -- items ---------------------------------------------------------------
    def _catalogue(self, c):
        for p in self.item_pages:
            p.set_catalogue(c)
        self.status.setText(f"{sum(i['state'] == 'ok' for i in c['items'])} items can be read")
        if self.pages.currentWidget() in self.item_pages and self.item is None and self.wanted is None:
            self.pages.currentWidget().again()

    def _want(self, kind, spec, title):
        self.wanted = kind, spec, title
        self._build()

    def _build(self):
        """Start the newest waiting preview once the last one is on screen."""
        if self.wanted and not self.building and not self.itemview.vp.loading:
            self.building, self.wanted = self.wanted, None
            kind, spec, title = self.building
            self.status.setText(f"Preparing {title}")
            self.worker.preview(kind, spec, min(self.store.settings["preview_texture"], 2048))
        elif self.wanted and not self.building:
            QTimer.singleShot(100, self._build)

    def _built(self, _, path, seconds):
        if not self.building:
            return
        if self._kind(self.pages.currentWidget()) not in (None, self.building[0]):       # another section was opened meanwhile
            self.building = None
            return self._build()
        same = self.item is not None and self.item[0] == self.building[0]
        self.item = self.building
        self.itemview.vp.open(path, self.store.settings["preview_texture"], keep_view=same, reuse=same)

    def _item_loaded(self):
        d, (kind, spec, title) = self.itemview.vp.data, self.item
        self.building = None
        self.doc_item = d.doc
        page = self.pages.currentWidget()
        self.panel.set_item(title, kind, spec, getattr(page, "item", None))
        self.panel.set_doc(d.doc)
        if kind == "car":
            self.itemview.controls(self.panel.values())
        self.itemview.title.setText(title)
        self.status.setText(f"{title} ready")
        for m in d.doc["report"]["problems"]:
            self.log("warning", m)
        QTimer.singleShot(0, self._build)

    def _build_failed(self, _, why):
        name = self.building[2] if self.building else "Item list"
        self.building = None
        self.fail(name, why)
        self._build()

    def export_item(self, o, send=False):
        """Extract the chosen item at full quality, then hand it to Blender."""
        if not self.item:
            return
        kind, spec, _ = self.item
        exe = self.blender()
        if not send and not exe:
            return self.fail("Export", "Blender was not found. Choose it on the Game Installation page.")
        f = tempfile.NamedTemporaryFile("w", suffix=".json", prefix="rlport_", delete=False, encoding="utf-8")
        with f:
            json.dump(spec, f)
        args = [*self._base(), "item", kind, *([] if kind == "car" else [spec["name"]]), "--name", o["name"], "--out", self._exports(), "--max-texture", str(o["max_texture"])]
        args += ["--spec", "@" + f.name] if kind == "car" else ["--paint", str(spec.get("paint", 0)), "--team", str(spec.get("team", 0))]
        options = {"mode": o["mode"], "pack": o["pack"]}

        def done(ok, job):
            try:
                os.remove(f.name)
            except OSError:
                pass
            if not ok:
                return
            scene = job.items[0]["scene"]
            if send:
                self._send(scene, options, o["name"], o["bake"])
            else:
                self.export("all", {**self.inspector.values(), **options, "formats": o["formats"]}, scene, [])
        self.run(Job(f"Extracting {o['name']}", args), done)

    def _send(self, scene, options, name, size=1024):
        if self.target.currentData() == "octane" and "target" not in options:       # plain pictures of the materials first
            return self.run(Job(f"Preparing {name} for Octane", ["bake", scene, "--bake-size", str(size)]),
                            lambda ok, _: self._send(scene, {**options, "target": "OCTANE"}, name) if ok else None)
        self.status.setText("Looking for an open Blender")

        def done(_, error):
            if error:
                self.fail("Send to Blender", error + ". Open Blender with the add-on installed, or save a .blend file instead.")
            else:
                self.status.setText(f"Sent. Blender is importing {name}.")
                self.store.add_history("export", f"Sent {name} to Blender", True, [scene])
                self.p_hist.refresh()
        Call(lambda: bridge.send(scene, options), done)

    def _target(self):
        self.store.set(target=self.target.currentData())
        self._show_target()

    def _show_target(self):
        """Buttons say what they make for the chosen program."""
        k, t = self.target.currentData(), self.target.currentText()
        self.b_export.setText(f"Export to {t}")
        self.inspector.set_target(k)
        self.panel.set_target(k)

    # -- look ------------------------------------------------------------------
    def apply_look(self, look):
        self.look = look
        st.theme(look)
        app = QApplication.instance()
        app.setStyleSheet(st.sheet())
        recolour()
        names = look["nav_text"]
        for i, t, ic in self.nav_rows:
            icon = st.icon(ic, st.MUTED)
            icon.addPixmap(st.icon(ic, "#ffffff").pixmap(36, 36), QIcon.Mode.Selected)
            i.setIcon(icon)
            i.setText(t if names else "")
        self.navhead.setVisible(names)
        self.side.setFixedWidth(150 + 4 * look["font"] if names else 54)
        self.nav2.doItemsLayout()
        self.nav2.setFixedHeight(sum(self.nav2.sizeHintForRow(k) for k in range(self.nav2.count())) + 18)
        right = look["side"] == "right"
        self.left_box.setDirection(QHBoxLayout.Direction.RightToLeft if right else QHBoxLayout.Direction.LeftToRight)
        first = self.split.indexOf(self.right)
        if (first == 0) != right:
            sizes = self.split.sizes()
            order = (self.right, self.stack, self.left) if right else (self.left, self.stack, self.right)
            for k, x in enumerate(order):
                self.split.insertWidget(k, x)
            self.split.setSizes(sizes[::-1])
        self.texview.view.setStyleSheet(f"background: {st.BG}; border: none;")
        self.p_car.paint._fill()
        icon = logo()
        app.setWindowIcon(icon)
        self.setWindowIcon(icon)
        self.mark.setPixmap(mark(24, self.devicePixelRatioF()))
        self.store.settings["look"] = look
        self.itemview._look()

    def _focus_search(self):
        s = getattr(self.pages.currentWidget(), "search", None)
        if s:
            s.setFocus()

    def _view_mode(self):
        for v in (self.vp, self.vp2):
            if v is not None and v.r is not None:
                v.r.mode, v.r.wire = VIEWS[self.view_group.checkedId()][0], self.edges.isChecked()
                v.update()

    def _visibility(self, cats, hidden):
        if self.vp.r:
            self.vp.r.hidden_categories, self.vp.r.show_hidden = set(cats), hidden
            self.vp.update()

    def _select(self, ids):
        if self.vp.r:
            self.vp.r.selected = set(ids)
            self.inspector.set_selection(list(ids))
            self.vp.update()

    def _picked(self, i, add):
        ids = set(self.vp.r.selected) if add else set()
        if i is not None:
            ids ^= {i}
        self._select(ids)
        if i is not None:
            o = next(o for o in self.doc["objects"] if o["id"] == i)
            self.status.setText(f"{o['name']}: {o['mesh'].split('.')[-1]}")

    def isolate(self, ids):
        r = self.vp.r
        if not r or r.data is None:
            return
        ids = set(ids)
        self._view(1)
        r.isolate = ids or None
        self._select(set())
        self.inspector.set_selection(list(ids))
        self.vp.frame(ids) if ids else self.vp.home()

    def toggle_isolate(self):
        r = self.vp.r
        if r and r.data is not None:
            if r.isolate is not None:
                r.isolate = None
                self.vp.update()
            elif r.selected:
                self.isolate(r.selected)

    def hide_selection(self):
        r = self.vp.r
        if r and r.data is not None:
            r.hidden_ids |= r.selected or r.isolate or set()
            r.isolate = None
            self._select(set())

    def show_all(self):
        r = self.vp.r
        if r:
            r.hidden_ids, r.isolate = set(), None
            self.vp.update()

    def clear_selection(self):
        if self.vp.r:
            self.vp.r.isolate = None
            self._select(set())

    def _meshes_chosen(self, keys):
        k = set(keys)
        if keys and self.vp.data:
            # one placed copy is enough to look at a mesh
            first = {}
            for o in self.doc["objects"]:
                if o["mesh"] in k and (o["mesh"] not in first or not o["hidden"]):
                    first.setdefault(o["mesh"], o["id"])
            self.isolate(first.values())

    def _materials_chosen(self, keys):
        if keys and self.vp.data:
            ids = set().union(*(self.material_users.get(k, set()) for k in keys))
            self.isolate(ids)
            if len(keys) == 1:
                self.inspector.set_material(self.doc["materials"][keys[0]], len(ids))

    def _texture_chosen(self, t):
        if t:
            self._view(2)
            self.texview.open(os.path.dirname(self.scene_path), t)

    def _locate(self, p):
        self._view(1)
        self.vp.target, self.vp.dist = np.array(p, float), 12.0
        self.vp.r.isolate = None
        self.vp._changed()

    # -- comparing -----------------------------------------------------------
    def _compare_items(self):
        c, now = self.compare, self.compare.currentData()
        c.clear()
        c.addItem("Compare: off", "")
        c.addItem("The game's picture", "picture")
        for p in sorted(self.p_maps.extracted, key=lambda p: self._map(p)["name"]):
            c.addItem(self._map(p)["name"], p)
        i = c.findData(now)
        c.setCurrentIndex(max(0, i))

    def _compare(self):
        k = self.compare.currentData()
        self.other.setVisible(bool(k))
        self.diff.setVisible(bool(k) and k != "picture")
        if not k:
            if self.vp2:
                self.vp2.close_scene()
            return
        half = max(200, self.vsplit.width() // 2)
        self.vsplit.setSizes([half, half])
        if k == "picture":
            self.ref.show_file(self.p_maps.pictures.get(self.current["package"]) if self.vp.data and self.current else None)
            if not self.ref.q or self.ref.q.isNull():
                self.ref.setText("The game has no picture of this arena")
            self.other.setCurrentWidget(self.ref)
            return
        if self.vp2 is None:
            self.vp2 = Viewport(self.store.settings["animate"])
            self.other.addWidget(self.vp2)
            self.vp.moved.connect(self.vp2.set_view)
            self.vp2.moved.connect(self.vp.set_view)
            self.vp2.loaded.connect(self._compared)
            self.vp2.failed.connect(lambda m: self.fail("Comparison", m))
        self.other.setCurrentWidget(self.vp2)
        self.vp2.open(self._scene_of(k), min(1024, self.store.settings["preview_texture"]))

    def _compared(self):
        self.vp2.set_view((self.vp.target, self.vp.yaw, self.vp.pitch, self.vp.dist))
        self._view_mode()
        if self.vp.data is None:
            return
        a, b = self.vp.data.doc, self.vp2.data.doc
        b["map"] = self._map(b.get("package") or b["map"])["name"]
        parts = []
        for k, t in (("meshes", "meshes"), ("materials", "materials"), ("textures", "textures")):
            x, y = set(a[k]), set(b[k])
            parts.append(f"{t}: {len(x & y)} shared, {len(x - y)} only in {a['map']}, {len(y - x)} only in {b['map']}")
        self.diff.setText("   |   ".join(parts))

    # -- exporting ---------------------------------------------------------
    def _scope(self, scope):
        """Object ids to export, or None for everything."""
        r = self.vp.r
        if scope == "all" or r is None:
            return []
        if scope == "selection":
            ids = r.selected or r.isolate or set()
            if not ids:
                QMessageBox.information(self, "Export", "Nothing is selected. Click an object in the arena first.")
                return None
            return sorted(ids)
        return sorted({d.obj["id"] for d in r.draws if r.visible(d)})

    def _options(self, v, ids):
        return {**{k: v[k] for k in ("mode", "hidden", "lights", "fog", "post", "captures", "pack")}, "objects": ids}

    def export(self, scope="all", values=None, scene=None, ids=None):
        scene = scene or self.scene_path
        if not scene:
            return
        v = values or self.inspector.values()
        exe = self.blender()
        if not exe:
            return self.fail("Export", "Blender was not found. Choose it on the Game Installation page.")
        target = v.get("target") or self.target.currentData()
        v = {**v, "target": target}
        if not v["formats"] and target != "c4d":
            return self.fail("Export", "Choose at least one file type in Export configuration")
        ids = self._scope(scope) if ids is None else ids
        if ids is None:
            return
        name = os.path.basename(os.path.dirname(scene))
        f = tempfile.NamedTemporaryFile("w", suffix=".json", prefix="rlport_", delete=False, encoding="utf-8")
        with f:
            json.dump(self._options(v, ids), f)
        args = ["export", scene, "--formats", ",".join(v["formats"]), "--mode", v["mode"], "--options", "@" + f.name, "--blender", exe, "--bake-size", str(v["bake_size"]), "--target", target]
        if ids:
            args += ["--name", f"{name}_{'selection' if scope == 'selection' else 'part'}"]

        def done(ok, job):
            try:
                os.remove(f.name)
            except OSError:
                pass
            if job.state == "cancelled":
                return
            files = [i["file"] for i in job.items]
            size = sum(i["size"] for i in job.items)
            self.store.add_history("export", f"Exported {name} for {bridge.TARGETS[target]}" + (f": {', '.join(v['formats'])}" if target != "c4d" else ""), ok, files, size_text(size) if ok else job.error[:80],
                                   {"do": "export", "scene": scene, "values": v, "ids": ids, "scope": scope})
            self.p_hist.refresh()
            if ok:
                self.status.setText(f"Saved in {os.path.dirname(files[0])}. In Cinema 4D choose Extensions > User Scripts > Run Script and open {os.path.basename(files[0])}" if target == "c4d" else
                                    f"Saved {len(files)} file{'s' if len(files) != 1 else ''} in {os.path.dirname(files[0])}")
        self.run(Job(f"Exporting {name}", args), done)

    def send(self, scope="all"):
        ids = self._scope(scope)
        if ids is None or not self.scene_path:
            return
        v = self.inspector.values()
        self._send(self.scene_path, self._options(v, ids), os.path.basename(os.path.dirname(self.scene_path)), v["bake_size"])

    def _redo(self, d):
        if d["do"] == "extract":
            self.extract([d["map"]], d["values"])
        else:
            self.export(d["scope"], d["values"], d["scene"], d["ids"])

    # -- window ------------------------------------------------------------
    def settings(self):
        d, before = SettingsDialog(self, self.store), dict(self.look)
        d.look.connect(self.apply_look)
        if not d.exec():
            if self.look != before:
                self.apply_look(before)
            return
        v = d.values()
        again = v["preview_texture"] != self.store.settings["preview_texture"]
        self.store.set(**v)
        self.queue.limit = v["parallel"]
        for x in (self.vp, self.vp2, self.itemview.vp):
            if x:
                x.animate = v["animate"]
        if again and self.scene_path and self.current:
            self.open(self.current["package"])

    def closeEvent(self, e):
        busy = [j for j in self.queue.jobs if j.title.startswith(("Extracting", "Exporting"))]
        if busy and QMessageBox.question(self, "Close", f"{len(busy)} task{'s are' if len(busy) > 1 else ' is'} still running. Stop and close?") != QMessageBox.StandardButton.Yes:
            return e.ignore()
        self.queue.cancel_all()
        self.worker.stop()
        self.store.set(geometry=bytes(self.saveGeometry().toHex()).decode())
        super().closeEvent(e)


TILE = "#151a21"


def logo_picture():
    """The program's logo without its empty margin, and how bright it is (0 to 1): any picture
    called logo in the assets folder. None when there is none."""
    for e in ("ico", "png", "svg", "jpg", "jpeg", "webp"):
        f = os.path.join(paths.ROOT, "assets", "RLP." + e)
        if os.path.isfile(f):
            i = QIcon(f).pixmap(1024, 1024).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            if i.isNull():
                continue
            a = np.frombuffer(i.constBits().asarray(i.sizeInBytes()), np.uint8).reshape(i.height(), i.bytesPerLine())[:, :i.width() * 4].reshape(i.height(), i.width(), 4)
            y, x = np.nonzero(a[..., 3] > 8)
            if len(x):
                light = float(a[y, x, :3].mean() / 255)
                return i.copy(int(x.min()), int(y.min()), int(np.ptp(x)) + 1, int(np.ptp(y)) + 1), light
    return None


def mark(height, ratio=1.0) -> QPixmap:
    """The logo for the top bar. One that would vanish against the bar takes the colour of the text."""
    found = logo_picture()
    if found is None:
        return st.icon("maps", st.ACCENT).pixmap(height, height)
    image, light = found
    wide = image.width() > 1.4 * image.height()
    p = QPixmap.fromImage(image.scaledToHeight(max(1, round((0.75 if wide else 1.0) * height * ratio)), Qt.TransformationMode.SmoothTransformation))
    if abs(light - QColor(st.PANEL).lightnessF()) < 0.25:
        q = QPainter(p)
        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        q.fillRect(p.rect(), QColor(st.TEXT))
        q.end()
    p.setDevicePixelRatio(ratio)
    return p


def logo() -> QIcon:
    """The logo as a square icon. A light one gets a dark tile, or it could not be seen on a light desktop."""
    found = logo_picture()
    if found is None:
        return st.icon("maps", st.ACCENT)
    image, light = found
    n = 256
    p = QPixmap(n, n)
    p.fill(Qt.GlobalColor.transparent)
    q = QPainter(p)
    q.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    room = n
    if light > 0.7:
        q.setBrush(QColor(TILE))
        q.setPen(Qt.PenStyle.NoPen)
        q.drawRoundedRect(0, 0, n, n, 44, 44)
        room = n - 28
    small = image.scaled(room, room, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    q.drawImage((n - small.width()) // 2, (n - small.height()) // 2, small)
    q.end()
    icon = QIcon()
    for size in (16, 20, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(p.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
    return icon


def make_app():
    from ..gl.api import surface_format
    QSurfaceFormat.setDefaultFormat(surface_format())
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Rocket League Porting")
    app.setStyle("Fusion")
    st.fonts()
    return app


def main() -> int:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("rlport.app")
    app = make_app()
    w = Window()
    w.show()
    return app.exec()
