"""Pages of the left sidebar."""
from __future__ import annotations

import collections
import os
import weakref

from PyQt6.QtCore import QAbstractListModel, QItemSelectionModel, QModelIndex, QObject, QRect, QRunnable, QSize, Qt, QThreadPool, pyqtSignal
from PyQt6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem,
                             QPushButton, QStyle, QStyledItemDelegate, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import style as st


def label(text="", name="", wrap=True) -> QLabel:
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


_icons: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def recolour() -> None:
    """Draw the button icons again after a change of theme."""
    for b, (icon, name) in list(_icons.items()):
        b.setIcon(st.icon(icon, st.ON_ACCENT if name == "primary" else st.TEXT))


def button(text, slot, name="", icon=None, tip="") -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(name)
    b.clicked.connect(lambda _=False: slot())
    if icon:
        b.setIcon(st.icon(icon, st.ON_ACCENT if name == "primary" else st.TEXT))
        _icons[b] = icon, name
    b.setToolTip(tip)
    b.setAccessibleName(text or tip)
    return b


def size_text(n) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


class Page(QWidget):
    def __init__(self, title, note=""):
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(12, 12, 12, 12)
        self.box.setSpacing(8)
        self.box.addWidget(st.caps(label(title, "title")))
        self.note = label(note, "muted")
        self.box.addWidget(self.note)
        self.note.setVisible(bool(note))

    def say(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))


class InstallPage(Page):
    changed = pyqtSignal(dict)

    def __init__(self, store, install_addon, update_keys):
        super().__init__("Game Installation")
        self.store, f = store, QFormLayout()
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.rows = {}
        for key, title, pick in (("game", "Rocket League folder", "dir"), ("exports", "Extracted arenas are saved in", "dir"),
                                 ("blender", "Blender program", "exe"), ("keys", "Package keys file (optional)", "txt")):
            line = QLineEdit(store.settings[key])
            line.setPlaceholderText({"game": "Found automatically", "blender": "Found automatically"}.get(key, "None"))
            line.editingFinished.connect(lambda k=key, l=line: self._set(k, l.text().strip()))
            h = QHBoxLayout()
            h.addWidget(line)
            h.addWidget(button("", lambda k=key, l=line, p=pick: self._browse(k, l, p), icon="folder", tip=f"Choose: {title}"))
            f.addRow(label(title, "", False), h)
            self.rows[key] = line
        self.box.addLayout(f)
        self.box.addWidget(label("Status", "head"))
        self.status = label("Not scanned yet", "muted")
        self.status.setTextFormat(Qt.TextFormat.RichText)
        self.box.addWidget(self.status)
        self.box.addWidget(button("Update decryption keys", update_keys, icon="scan", tip="Reads the newest keys and item names from ShinyEmii's Toga-Files and Toga-Assets"))
        self.box.addWidget(button("Install add-on in Blender", install_addon, tip="Installs or updates the RL Porting panel in the Blender chosen above"))
        self.box.addStretch(1)

    def _set(self, key, value):
        if value != self.store.settings[key]:
            self.store.set(**{key: value})
            self.changed.emit({key: value})

    def _browse(self, key, line, kind):
        start = line.text() or os.path.expanduser("~")
        if kind == "dir":
            p = QFileDialog.getExistingDirectory(self, "Choose a folder", start)
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Choose a file", start, "Blender (blender.exe)" if kind == "exe" else "Text files (*.txt);;All files (*)")
        if p:
            line.setText(os.path.normpath(p))
            self._set(key, os.path.normpath(p))

    def show_status(self, rows):
        color = {"ok": st.GOOD, "warn": st.WARN, "bad": st.BAD}
        self.status.setText("<br>".join(f'<span style="color:{color[s]}">●</span>&nbsp; {t}' for s, t in rows))


# -- maps ------------------------------------------------------------------
class MapDelegate(QStyledItemDelegate):
    def __init__(self, page):
        super().__init__(page)
        self.page, self.thumbs = page, {}

    def sizeHint(self, o, i):
        return QSize(200, 66)

    def paint(self, p: QPainter, o, i):
        m = i.data(Qt.ItemDataRole.UserRole)
        r = o.rect.adjusted(2, 2, -2, -2)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        sel, hov = o.state & QStyle.StateFlag.State_Selected, o.state & QStyle.StateFlag.State_MouseOver
        if sel or hov:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(st.SELECT if sel else st.RAISED))
            p.drawRoundedRect(r, 6, 6)
        t = QRect(r.x() + 5, r.y() + 4, 104, 52)
        path = QPainterPath()
        path.addRoundedRect(t.x(), t.y(), t.width(), t.height(), 4, 4)
        pix = self.thumb(m["package"])
        p.save()
        p.setClipPath(path)
        p.fillRect(t, QColor(st.RAISED))
        if pix:
            p.setOpacity(0.35 if m["state"] != "ok" else 1)
            p.drawPixmap(t, pix)
        p.restore()
        x, w = t.right() + 10, r.right() - t.right() - 16
        f = p.font()
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(st.TEXT if m["state"] == "ok" else st.MUTED))
        p.drawText(x, r.y() + 18, QFontMetrics(f).elidedText(m["title"], Qt.TextElideMode.ElideRight, w))
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor(st.MUTED))
        p.drawText(x, r.y() + 35, QFontMetrics(f).elidedText(m["variant"] or "Standard", Qt.TextElideMode.ElideRight, w))
        s, c = ("Encrypted", st.WARN) if m["state"] == "locked" else ("Unreadable", st.BAD) if m["state"] != "ok" else \
            ("Extracted", st.GOOD) if m["package"] in self.page.extracted else ("Part of " + next((x["name"] for x in self.page.maps if x["package"] == m["part_of"]), "another arena"), st.FAINT) if "part_of" in m else (size_text(m["size"]), st.FAINT)
        p.setPen(QColor(c))
        p.drawText(x, r.y() + 52, s)
        p.restore()

    def thumb(self, name):
        if name not in self.thumbs:
            f = self.page.pictures.get(name)
            if not f:
                return None
            q = QPixmap(f)
            self.thumbs[name] = q.scaled(208, 104, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
        return self.thumbs[name]


class MapsPage(Page):
    selected = pyqtSignal(dict)
    extract = pyqtSignal(list)

    def __init__(self):
        super().__init__("Maps", "Scan the game files to list the available arenas.")
        self.maps, self.extracted, self.pictures = [], set(), {}
        h = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search arenas")
        self.search.setClearButtonEnabled(True)
        self.filter = QComboBox()
        self.filter.addItems(["All", "Extracted", "Not extracted", "Encrypted"])
        self.search.textChanged.connect(self.refresh)
        self.filter.currentIndexChanged.connect(self.refresh)
        h.addWidget(self.search, 1)
        h.addWidget(self.filter)
        self.box.addLayout(h)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setMouseTracking(True)
        self.delegate = MapDelegate(self)
        self.list.setItemDelegate(self.delegate)
        self.list.itemSelectionChanged.connect(self._sel)
        self.list.itemDoubleClicked.connect(lambda i: self.extract.emit([i.data(Qt.ItemDataRole.UserRole)["package"]])
                                            if i.data(Qt.ItemDataRole.UserRole)["package"] not in self.extracted else None)
        self.box.addWidget(self.list, 1)
        self.batch = button("Extract selected", lambda: self.extract.emit(self.chosen()), icon="extract")
        self.batch.setEnabled(False)
        self.box.addWidget(self.batch)

    def chosen(self):
        return [m["package"] for m in (i.data(Qt.ItemDataRole.UserRole) for i in self.list.selectedItems()) if m["state"] == "ok"]

    def _sel(self):
        n = len(self.chosen())
        self.batch.setEnabled(n > 0)
        self.batch.setText("Extract selected" if n < 2 else f"Extract {n} arenas")
        items = self.list.selectedItems()
        if len(items) == 1:
            self.selected.emit(items[0].data(Qt.ItemDataRole.UserRole))

    def set_maps(self, maps):
        self.maps = maps
        self.refresh()

    def refresh(self):
        keep = {i.data(Qt.ItemDataRole.UserRole)["package"] for i in self.list.selectedItems()}
        t, f = self.search.text().lower(), self.filter.currentIndex()
        self.list.blockSignals(True)
        self.list.clear()
        for m in self.maps:
            done = m["package"] in self.extracted
            if t and t not in f"{m['title']} {m['variant']}".lower() or (f == 1 and not done) or (f == 2 and (done or m["state"] != "ok")) or (f == 3 and m["state"] != "locked"):
                continue
            i = QListWidgetItem()
            i.setData(Qt.ItemDataRole.UserRole, m)
            i.setData(Qt.ItemDataRole.AccessibleTextRole, f"{m['title']} {m['variant']}")
            i.setToolTip(m["name"] + (": encrypted with a key this program does not have" if m["state"] == "locked" else ""))
            self.list.addItem(i)
            i.setSelected(m["package"] in keep)
        self.list.blockSignals(False)
        locked = sum(m["state"] == "locked" for m in self.maps)
        if self.maps:
            self.say(f"{self.list.count()} of {len(self.maps)} arenas" + (f", {locked} encrypted" if locked else ""))

    def select(self, package):
        for r in range(self.list.count()):
            i = self.list.item(r)
            if i.data(Qt.ItemDataRole.UserRole)["package"] == package:
                self.list.setCurrentItem(i, QItemSelectionModel.SelectionFlag.ClearAndSelect)
                self.list.scrollToItem(i)
                return True
        return False


# -- lists of the open arena -------------------------------------------------
class ListPage(Page):
    """Searchable list; rows are (name, detail, key, colour or None)."""
    chosen = pyqtSignal(object)

    def __init__(self, title, empty):
        super().__init__(title, empty)
        self.empty = empty
        h = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.group = QComboBox()
        self.group.currentIndexChanged.connect(self._filter)
        h.addWidget(self.search, 1)
        h.addWidget(self.group)
        self.box.addLayout(h)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setUniformItemSizes(True)
        self.list.itemSelectionChanged.connect(lambda: self.chosen.emit([i.data(Qt.ItemDataRole.UserRole) for i in self.list.selectedItems()]))
        self.box.addWidget(self.list, 1)
        self.rows = []

    def fill(self, rows, groups):
        self.rows = rows
        self.group.blockSignals(True)
        self.group.clear()
        self.group.addItems(["All", *groups])
        self.group.blockSignals(False)
        self._filter()

    def _filter(self):
        t, g = self.search.text().lower(), self.group.currentText()
        self.list.blockSignals(True)
        self.list.clear()
        n = 0
        for name, detail, key, group, color in self.rows:
            if (t and t not in f"{name} {key}".lower()) or (g not in ("", "All") and g not in group):
                continue
            i = QListWidgetItem(f"{name}\n{detail}")
            i.setData(Qt.ItemDataRole.UserRole, key)
            i.setToolTip(str(key))
            if color is not None:
                p = QPixmap(28, 28)
                p.fill(QColor(*color))
                i.setIcon(st.QIcon(p))
            self.list.addItem(i)
            n += 1
        self.list.blockSignals(False)
        self.say(f"{n} of {len(self.rows)}" if self.rows else self.empty)


class _Signals(QObject):
    done = pyqtSignal(int, str, QImage)


class _Thumb(QRunnable):
    def __init__(self, gen, key, path, size, sig):
        super().__init__()
        self.a = gen, key, path, size, sig

    def run(self):
        import numpy as np
        from PIL import Image
        gen, key, path, size, sig = self.a
        try:
            if path.endswith(".hdr"):
                from ..gl.textures import read_hdr
                a = read_hdr(path)
                im = Image.fromarray((np.clip(a / (1 + a), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
            else:
                im = Image.open(path)
                im.draft("RGB", (size, size))
                im = im.convert("RGB")
            im.thumbnail((size, size))
            q = QImage(im.tobytes(), im.width, im.height, im.width * 3, QImage.Format.Format_RGB888).copy()
            sig.done.emit(gen, key, q)
        except (OSError, ValueError, RuntimeError):
            pass


class TextureModel(QAbstractListModel):
    def __init__(self):
        super().__init__()
        self.rows, self.pix, self.gen, self.asked = [], {}, 0, set()
        self.sig = _Signals()
        self.sig.done.connect(self._have)
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(4)

    def fill(self, folder, rows):
        self.beginResetModel()
        self.pool.clear()
        self.gen += 1
        self.folder, self.rows, self.pix, self.asked = folder, rows, {}, set()
        self.index_of = {r["path"]: i for i, r in enumerate(rows)}
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self.rows)

    def _have(self, gen, key, img):
        if gen == self.gen:
            self.pix[key] = QPixmap.fromImage(img)
            i = self.index(self.index_of[key])
            self.dataChanged.emit(i, i)

    def data(self, i, role=Qt.ItemDataRole.DisplayRole):
        r = self.rows[i.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return r["name"]
        if role == Qt.ItemDataRole.UserRole:
            return r
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{r['path']}\n{r.get('width', '?')} x {r.get('height', '?')}  {r.get('format', r.get('kind'))}"
        if role == Qt.ItemDataRole.DecorationRole:
            if r["path"] in self.pix:
                return self.pix[r["path"]]
            if r.get("file") and r["path"] not in self.asked:
                self.asked.add(r["path"])
                self.pool.start(_Thumb(self.gen, r["path"], os.path.join(self.folder, r["file"]), 192, self.sig))
        return None


class TextureDelegate(QStyledItemDelegate):
    def sizeHint(self, o, i):
        return QSize(104, 128)

    def paint(self, p, o, i):
        r = o.rect.adjusted(3, 3, -3, -3)
        p.save()
        if o.state & (QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_MouseOver):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(st.SELECT if o.state & QStyle.StateFlag.State_Selected else st.RAISED))
            p.drawRoundedRect(r, 6, 6)
        box = QRect(r.x() + 5, r.y() + 5, r.width() - 10, r.width() - 10)
        p.fillRect(box, QColor(st.BG))
        q = i.data(Qt.ItemDataRole.DecorationRole)
        if q:
            s = q.size().scaled(box.size(), Qt.AspectRatioMode.KeepAspectRatio)
            p.drawPixmap(QRect(box.x() + (box.width() - s.width()) // 2, box.y() + (box.height() - s.height()) // 2, s.width(), s.height()), q)
        elif not i.data(Qt.ItemDataRole.UserRole).get("file"):
            p.setPen(QColor(st.MUTED))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, i.data(Qt.ItemDataRole.UserRole).get("kind", "none"))
        p.setPen(QColor(st.TEXT))
        p.drawText(QRect(box.x(), box.bottom() + 4, box.width(), 18), Qt.AlignmentFlag.AlignVCenter, p.fontMetrics().elidedText(i.data(), Qt.TextElideMode.ElideMiddle, box.width()))
        p.restore()


class TexturesPage(Page):
    chosen = pyqtSignal(dict)

    def __init__(self):
        super().__init__("Textures", "Open an extracted arena to see its textures.")
        h = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.setClearButtonEnabled(True)
        self.kind = QComboBox()
        self.kind.addItems(["All", "Colour", "Data", "Normal maps", "Lightmaps", "Cube maps", "Missing"])
        h.addWidget(self.search, 1)
        h.addWidget(self.kind)
        self.box.addLayout(h)
        self.model, self.all = TextureModel(), []
        self.view = QListView()
        self.view.setModel(self.model)
        self.view.setItemDelegate(TextureDelegate(self.view))
        self.view.setViewMode(QListView.ViewMode.IconMode)
        self.view.setResizeMode(QListView.ResizeMode.Adjust)
        self.view.setMovement(QListView.Movement.Static)
        self.view.setUniformItemSizes(True)
        self.view.setMouseTracking(True)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.selectionModel().currentChanged.connect(lambda i, _: self.chosen.emit(i.data(Qt.ItemDataRole.UserRole)) if i.isValid() else None)
        self.view.clicked.connect(lambda i: self.chosen.emit(i.data(Qt.ItemDataRole.UserRole)))
        self.box.addWidget(self.view, 1)
        self.search.textChanged.connect(self.refresh)
        self.kind.currentIndexChanged.connect(self.refresh)
        self.folder = ""

    def fill(self, folder, textures):
        self.folder, self.all = folder, sorted(textures, key=lambda t: t["name"].lower())
        self.refresh()

    @staticmethod
    def kind_of(t):
        if t.get("kind") in ("missing", "runtime"):
            return "Missing"
        if t.get("class") == "LightMapTexture2D":
            return "Lightmaps"
        if t.get("kind") in ("cube", "capture"):
            return "Cube maps"
        return "Normal maps" if t.get("normal") else "Colour" if t.get("srgb") else "Data"

    def refresh(self):
        s, k = self.search.text().lower(), self.kind.currentText()
        rows = [t for t in self.all if s in t["path"].lower() and (k == "All" or self.kind_of(t) == k)]
        self.model.fill(self.folder, rows)
        self.say(f"{len(rows)} of {len(self.all)} textures" if self.all else "Open an extracted arena to see its textures.")


class EnvironmentPage(Page):
    chosen = pyqtSignal(object)          # object ids to isolate
    located = pyqtSignal(list)           # position in metres

    def __init__(self):
        super().__init__("Environment Assets", "Open an extracted arena to see its lighting.")
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Asset", "Value"])
        self.tree.setColumnWidth(0, 190)
        self.tree.itemClicked.connect(self._click)
        self.box.addWidget(self.tree, 1)

    def _click(self, i, _):
        d = i.data(0, Qt.ItemDataRole.UserRole)
        if d and d[0] == "at":
            self.located.emit(d[1])
        elif d:
            self.chosen.emit(d[1])

    def fill(self, doc, grade):
        t = self.tree
        t.clear()

        def add(parent, name, value="", data=None, color=None):
            i = QTreeWidgetItem([str(name), str(value)])
            i.setData(0, Qt.ItemDataRole.UserRole, data)
            i.setToolTip(0, str(name))
            i.setToolTip(1, str(value))
            if color:
                m = max(1.0, *color[:3])
                p = QPixmap(14, 14)
                p.fill(QColor.fromRgbF(*(max(0.0, c / m) ** (1 / 2.2) for c in color[:3])))
                i.setIcon(0, st.QIcon(p))
            (parent.addChild if parent else t.addTopLevelItem)(i)
            return i
        num = lambda v: ", ".join(f"{x:.3g}" for x in v) if isinstance(v, (list, tuple)) else f"{v:.3g}" if isinstance(v, float) else str(v)
        lights = collections.defaultdict(list)
        for k in doc["lights"]:
            lights[k["type"]].append(k)
        for kind, title in (("SUN", "Directional lights"), ("SPOT", "Spot lights"), ("POINT", "Point lights")):
            if lights[kind]:
                g = add(None, title, len(lights[kind]))
                for k in lights[kind]:
                    m = k["matrix"]
                    i = add(g, k["name"], f"brightness {k['brightness']:.3g}" + ("" if k["enabled"] else ", off"), ("at", [m[3], m[7], m[11]]), k["color"])
                    if kind != "SUN":
                        add(i, "Radius", f"{k['radius'] / 100:.1f} m, falloff {k['falloff']:.2g}")
                    if kind == "SPOT":
                        add(i, "Cone", f"{k['inner']:.0f}° to {k['outer']:.0f}°")
                    add(i, "Shadows", "yes" if k["shadows"] else "no")
                    add(i, "Baked in lightmaps", "yes" if k["baked"] else "no")
        if doc["sky"]:
            g = add(None, "Sky lights", len(doc["sky"]))
            for k in doc["sky"]:
                i = add(g, k["name"], "" if k["enabled"] else "off")
                add(i, "Upper", num(k["upper_brightness"]), color=k["upper"])
                add(i, "Lower", num(k["lower_brightness"]), color=k["lower"])
        for f in doc["fogs"]:
            g = add(None, f"Fog: {f['name']}", "" if f["enabled"] else "off")
            for k in ("density", "falloff", "height", "start", "max_opacity", "terminator"):
                add(g, k.replace("_", " ").capitalize(), num(f[k]))
            add(g, "Towards the sun", num(f["inscatter_brightness"]), color=f["inscatter"])
            add(g, "Away from the sun", num(f["opposite_brightness"]), color=f["opposite"])
        g = add(None, "Final image pass")
        for k, v in grade.items():
            add(g, k.capitalize(), num(v))
        if doc["captures"]:
            g = add(None, "Reflection captures", len(doc["captures"]))
            for c in doc["captures"]:
                add(g, (c["target"] or "no target").split(".")[-1], f"{c['size']} px, blur {num(c['blur'])}", ("at", c["location"]))
        for cat in ("Skybox", "Lights and Glows", "Background"):
            objs = [o for o in doc["objects"] if o["category"] == cat and not o["hidden"]]
            if objs:
                g = add(None, cat, len(objs), ("ids", [o["id"] for o in objs]))
                for o in objs:
                    add(g, o["mesh"].split(".")[-1], o["name"], ("ids", [o["id"]]))
        if doc.get("effects"):
            g = add(None, "Particle systems", len(doc["effects"]))
            for p in doc["effects"]:
                m = p["matrix"][3]              # game space, row vectors
                add(g, p["system"].split(".")[-1], p["name"], ("at", [m[0] / 100, -m[1] / 100, m[2] / 100]))
        if doc.get("movers"):
            g = add(None, "Moving objects", len(doc["movers"]))
            users = collections.defaultdict(list)
            for o in doc["objects"]:
                if o.get("mover") and not o["hidden"]:
                    users[o["mover"]].append(o["id"])
            for n, ids in users.items():
                add(g, n.split(".")[-1], f"{len(ids)} objects", ("ids", ids))
        lm = doc["world"].get("lightmass", {})
        if lm:
            g = add(None, "Light baking settings")
            for k, v in lm.items():
                add(g, k, num(v))
        self.say("Click an entry to find it in the arena.")


class HistoryPage(Page):
    redo = pyqtSignal(dict)

    def __init__(self, store):
        super().__init__("Export History")
        self.store = store
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _: self._open())
        self.box.addWidget(self.list, 1)
        h = QHBoxLayout()
        h.addWidget(button("Open folder", self._open, icon="folder"))
        h.addWidget(button("Run again", self._redo, icon="history"))
        h.addWidget(button("Clear", self._clear))
        self.box.addLayout(h)
        self.refresh()

    def refresh(self):
        self.list.clear()
        for e in self.store.history:
            i = QListWidgetItem(f"{e['title']}\n{e['time']}   {'Done' if e['ok'] else 'Failed'}{'  ' + e['note'] if e['note'] else ''}")
            i.setData(Qt.ItemDataRole.UserRole, e)
            i.setToolTip("\n".join(e["files"]))
            i.setIcon(st.icon("export" if e["kind"] == "export" else "extract", st.GOOD if e["ok"] else st.BAD))
            self.list.addItem(i)
        self.say("" if self.store.history else "Extractions and exports will be listed here.")

    def _current(self):
        i = self.list.currentItem()
        return i.data(Qt.ItemDataRole.UserRole) if i else None

    def _open(self):
        e = self._current()
        if e and e["files"]:
            reveal(e["files"][0])

    def _redo(self):
        e = self._current()
        if e and e.get("redo"):
            self.redo.emit(e["redo"])

    def _clear(self):
        self.store.clear_history()
        self.refresh()


def reveal(path):
    import subprocess
    if os.path.exists(path):
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    elif os.path.isdir(os.path.dirname(path)):
        os.startfile(os.path.dirname(path))
