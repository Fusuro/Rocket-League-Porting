"""Vehicles, balls, boosts, goal explosions and Rumble powers: catalogue pages, live preview, import panel."""
from __future__ import annotations

import json
import math
import os
import random
import sys
import weakref

from PyQt6.QtCore import QAbstractListModel, QModelIndex, QObject, QProcess, QProcessEnvironment, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPen, QPixmap
from PyQt6.QtWidgets import (QSizePolicy, QAbstractItemView, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListView, QMessageBox,
                             QPushButton, QScrollArea, QSlider, QStyle, QStyledItemDelegate, QTreeWidget, QVBoxLayout, QWidget)

from .. import paths
from . import style as st
from .inspector import MODES, SIZES, Facts, Section, combo, fill_report
from .pages import Page, button, label
from .viewport import Viewport

ROLE = Qt.ItemDataRole.UserRole
RARITY = {"BlackMarket": "Black Market", "Exotic": "Exotic", "Import": "Import", "VeryRare": "Very Rare", "Rare": "Rare", "Uncommon": "Uncommon", "Limited": "Limited", "Premium": "Premium",
          "Legacy": "Legacy", "Common": "Common", "": "Common"}                    # in the order of the game's garage
QUALITY = {"": "#8d97a8", "Common": "#8d97a8", "Uncommon": "#7fb2e5", "Rare": "#5b7cf0", "VeryRare": "#a06bf0", "Import": "#e0525a", "Exotic": "#e8cf4a", "BlackMarket": "#e04ff0",
           "Premium": "#8fe07a", "Limited": "#f08a3c", "Legacy": "#c0c4cc"}
SLOTS = [("body", "body", "Body"), ("skin", "skin", "Decal"), ("wheels", "wheels", "Wheels"), ("boost", "boost", "Boost"),
         ("hat", "hat", "Topper"), ("antenna", "antenna", "Antenna"), ("team_finish", "finish", "Primary finish"), ("custom_finish", "finish", "Accent finish"), ("colors", "", "Colours")]
START = {"body": "Body_Octane", "wheels": "WHEEL_Star", "boost": "Boost_Standard", "team": 0, "paints": {}}


# -- background process --------------------------------------------------------
class Worker(QObject):
    """The ``serve`` command: keeps the game's files open so previews take a moment."""
    catalogue = pyqtSignal(dict)
    thumb = pyqtSignal(str, str)
    built = pyqtSignal(int, str, float)
    failed = pyqtSignal(int, str)
    progress = pyqtSignal(float, str)
    log = pyqtSignal(str, str)

    def __init__(self, base):
        super().__init__()
        self.base, self.p, self._buf, self._n, self.busy, self._tries = base, None, b"", 0, False, 0

    def start(self):
        if self.p is not None:
            return
        self._buf, self.busy = b"", False
        p = self.p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        p.setProcessEnvironment(env)
        p.setWorkingDirectory(paths.ROOT)
        p.readyReadStandardOutput.connect(self._out)
        p.finished.connect(lambda *_: self._ended(p))
        exe = sys.executable
        if exe.lower().endswith("pythonw.exe") and os.path.exists(exe[:-5] + ".exe"):
            exe = exe[:-5] + ".exe"
        p.start(exe, ["-m", "rlport", "--json", *self.base(), "serve"])
        self.ask(cmd="catalogue")

    def stop(self):
        p, self.p = self.p, None
        if p is not None:
            p.closeWriteChannel()
            if not p.waitForFinished(300):
                p.kill()
                p.waitForFinished(1000)

    def restart(self):
        self.stop()
        self.start()

    def _ended(self, p):
        if self.p is not p:
            return                       # stopped on purpose
        err = bytes(p.readAllStandardError()).decode("utf-8", "replace").strip()
        self.p, self.busy = None, False
        self.failed.emit(self._n, err.splitlines()[-1] if err else "The background process ended")

    def ask(self, **msg) -> int:
        self.start()
        self._n += 1
        self.p.write((json.dumps({"id": self._n, **msg}) + "\n").encode())
        return self._n

    def preview(self, kind, spec, max_texture) -> int:
        self.busy = True
        return self.ask(cmd="preview", kind=kind, spec=spec, max_texture=max_texture)

    def _out(self):
        if self.p is None:
            return
        self._buf += bytes(self.p.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for line in lines:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.pop("t", "")
            if t == "progress":
                self.progress.emit(d["f"], d["m"])
            elif t == "log":
                self.log.emit(d["level"], d["m"])
            elif "thumb" in d:
                self.thumb.emit(d["thumb"], d["file"])
            elif "done" in d:
                if d["cmd"] == "preview":
                    self.busy = False
                if d.get("error"):
                    self.failed.emit(d["done"], d["error"])
                elif d["cmd"] == "catalogue":
                    self.catalogue.emit(d)
                else:
                    self.built.emit(d["done"], d["scene"], d["seconds"])


# -- lists with pictures -------------------------------------------------------
class Pictures(QObject):
    """Item pictures, asked for when first drawn."""
    changed = pyqtSignal()

    def __init__(self, worker):
        super().__init__()
        self.worker, self.have, self.asked, self._want = worker, {}, set(), []
        worker.thumb.connect(self._got)
        self._ask, self._tell = QTimer(self), QTimer(self)
        for t, ms, fn in ((self._ask, 30, self._send), (self._tell, 60, self.changed.emit)):
            t.setSingleShot(True)
            t.setInterval(ms)
            t.timeout.connect(fn)

    def get(self, item) -> QPixmap | None:
        n = item["name"]
        if n in self.have:
            return self.have[n]
        if n not in self.asked and item["state"] == "ok":
            self.asked.add(n)
            self._want.append([item["kind"], n, item.get("package", "")])
            self._ask.start()
        return None

    def _send(self):
        self.worker.ask(cmd="thumbs", items=self._want)
        self._want = []

    def _got(self, name, file):
        self.have[name] = QPixmap(file) if file else None
        self._tell.start()


class ItemModel(QAbstractListModel):
    def __init__(self, pictures):
        super().__init__()
        self.rows, self.pictures = [], pictures
        pictures.changed.connect(lambda: self.rows and self.dataChanged.emit(self.index(0), self.index(len(self.rows) - 1)))

    def fill(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self.rows)

    def data(self, i, role=Qt.ItemDataRole.DisplayRole):
        r = self.rows[i.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return r["title"]
        if role == ROLE:
            return r
        if role == Qt.ItemDataRole.ToolTipRole:
            if not r["name"]:
                return "Nothing in this slot"
            return f"{r['title']}\n{r.get('about') or RARITY.get(r.get('quality', ''), '')}" + ("" if r["state"] == "ok" else "\nEncrypted with a key this program does not have" if r["state"] == "locked" else f"\n{r['state']}")
        return None


class ItemDelegate(QStyledItemDelegate):
    def sizeHint(self, o, i):
        return QSize(98, 118)

    def paint(self, p, o, i):
        d, r = i.data(ROLE), o.rect.adjusted(3, 3, -3, -3)
        p.save()
        p.setRenderHint(p.RenderHint.Antialiasing)
        p.setRenderHint(p.RenderHint.SmoothPixmapTransform)
        sel, ok = bool(o.state & QStyle.StateFlag.State_Selected), d["state"] == "ok"
        rare = QColor(QUALITY.get(d.get("quality", ""), st.LINE)) if ok and d["name"] and d["kind"] not in ("power", "ball") else QColor(st.LINE)
        fill = QLinearGradient(0, r.top(), 0, r.bottom())       # the tile takes the colour of the item's rarity, as in the garage
        base = QColor(st.SELECT if sel else st.RAISED if o.state & QStyle.StateFlag.State_MouseOver else st.PANEL)
        fill.setColorAt(0, base)
        fill.setColorAt(1, QColor(st._mix(base.name(), rare.name(), 0.38 if ok else 0.1)))
        p.setPen(QPen(QColor(st.ACCENT_HOVER), 2) if sel else QPen(QColor(st.LINE), 1))
        p.setBrush(fill)
        p.drawRoundedRect(r, st.RADIUS, st.RADIUS)
        box = QRect(r.x() + 6, r.y() + 5, r.width() - 12, r.width() - 14)
        q = self.parent().pictures.get(d) if d["name"] else None
        if q is not None and not q.isNull():
            s = q.size().scaled(box.size(), Qt.AspectRatioMode.KeepAspectRatio)
            p.drawPixmap(QRect(box.x() + (box.width() - s.width()) // 2, box.y() + (box.height() - s.height()) // 2, s.width(), s.height()), q)
        elif not d["name"] or not ok:
            p.setPen(QColor(st.FAINT))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, "None" if not d["name"] else "Encrypted" if d["state"] == "locked" else "Not readable")
        p.fillRect(QRect(box.x(), box.bottom() + 3, box.width(), 2), rare)
        f = p.font()
        f.setPixelSize(max(10, st.FONT - 2))
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QColor(st.TEXT if ok else st.FAINT))
        p.drawText(QRect(r.x() + 5, box.bottom() + 6, r.width() - 10, r.bottom() - box.bottom() - 7), Qt.AlignmentFlag.AlignCenter,
                   p.fontMetrics().elidedText(d["title"], Qt.TextElideMode.ElideRight, r.width() - 10))
        p.restore()


class ItemGrid(QWidget):
    """Search box, order, encrypted-items switch and the pictures."""
    chosen = pyqtSignal(dict)
    order: weakref.WeakSet = weakref.WeakSet()             # every grid; they share one order

    def __init__(self, pictures, hint="Search", store=None):
        super().__init__()
        self.store = store
        self.sort = combo()
        for k, t in (("name", "A to Z"), ("rarity", "Rarity")):
            self.sort.addItem(t, k)
        self.sort.setToolTip("Order of the items")
        self.sort.setAccessibleName("Order of the items")
        self.sort.setCurrentIndex(max(0, self.sort.findData(store.settings["sort"] if store else "name")))
        self.sort.activated.connect(self._sorted)
        self.sort.setVisible(store is not None)
        ItemGrid.order.add(self)
        self.pictures, self.all = pictures, []
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        h = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(hint)
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh)
        self.locked = QCheckBox("Encrypted")
        self.locked.setToolTip("Also list the items whose files are encrypted with keys this program does not have")
        self.locked.toggled.connect(self.refresh)
        h.addWidget(self.search, 1)
        h.addWidget(self.sort)
        h.addWidget(self.locked)
        v.addLayout(h)
        self.model, self.view = ItemModel(pictures), QListView()
        self.view.setModel(self.model)
        self.view.pictures = pictures
        self.view.setItemDelegate(ItemDelegate(self.view))
        self.view.setViewMode(QListView.ViewMode.IconMode)
        self.view.setResizeMode(QListView.ResizeMode.Adjust)
        self.view.setMovement(QListView.Movement.Static)
        self.view.setUniformItemSizes(True)
        self.view.setMouseTracking(True)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.selectionModel().currentChanged.connect(self._pick)
        v.addWidget(self.view, 1)
        self.count = label("", "muted", False)
        v.addWidget(self.count)
        self.name, self._quiet = None, False

    def _pick(self, i, _=None):
        if self._quiet or not i.isValid():
            return
        d = i.data(ROLE)
        if d["state"] != "ok":
            self.count.setText(f"{d['title']} is encrypted with a key this program does not have" if d["state"] == "locked" else f"{d['title']}: {d['state']}")
            return
        self.name = d["name"]
        self.chosen.emit(d)

    def _sorted(self):
        self.store.set(sort=self.sort.currentData())
        for g in list(ItemGrid.order):
            if g.store is not None:
                g.sort.setCurrentIndex(self.sort.currentIndex())
                g.refresh()

    def _key(self, r):
        """Empty slot first, decals made for the car before the ones for every car, then the chosen order."""
        rank = list(RARITY).index(r.get("quality", "")) if self.sort.currentData() == "rarity" and r.get("quality", "") in RARITY else 0
        return bool(r["name"]), not r.get("bodies"), rank, r["title"].lower()

    def fill(self, rows, name=None):
        self.all, self.name = rows, name
        self.refresh()

    def refresh(self):
        t, lock = self.search.text().lower(), self.locked.isChecked()
        rows = [r for r in self.all if (r["state"] == "ok" or lock) and (not t or t in r["title"].lower() or not r["name"])]
        if self.store is not None:
            rows.sort(key=self._key)
        self._quiet = True
        self.model.fill(rows)
        for k, r in enumerate(rows):
            if r["name"] == (self.name or "") and r["state"] == "ok":
                i = self.model.index(k)
                self.view.setCurrentIndex(i)
                self.view.scrollTo(i)
                break
        self._quiet = False
        n = sum(bool(r["name"]) for r in rows)
        lost = sum(r["state"] != "ok" for r in self.all)
        self.count.setText(f"{n} items" + (f", {lost} more cannot be opened" if lost and not lock else ""))


def shown(rgb, gamma=True) -> str:
    """Screen colour of a palette entry; paints are stored linear."""
    f = (lambda x: max(0.0, min(1.0, x)) ** (1 / 2.2)) if gamma else (lambda x: max(0.0, min(1.0, x)))
    return "#" + "".join(f"{round(255 * f(x)):02x}" for x in rgb[:3])


class Swatches(QWidget):
    """A grid of colours, one of them chosen."""
    chosen = pyqtSignal(object)

    def __init__(self, columns, size=22):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(2)
        self.columns, self.size, self.cells = columns, size, []

    def fill(self, colours):
        """``colours``: [(value, css colour, tooltip)]."""
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        self.cells = []
        for k, (value, css, tip) in enumerate(colours):
            b = QPushButton()
            b.setObjectName("swatch")
            b.setFixedHeight(self.size)
            b.setMinimumWidth(12)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.clicked.connect(lambda _=False, v=value: (self.select(v), self.chosen.emit(v)))
            self.grid.addWidget(b, k // self.columns, k % self.columns)
            self.cells.append((value, css, b))
        self.select(None)

    def select(self, value):
        for v, css, b in self.cells:
            on = value is not None and v == value
            b.setStyleSheet(f"QPushButton#swatch {{ background: {css}; border: 2px solid {st.TEXT if on else css}; }} QPushButton#swatch:hover {{ border-color: {st.ACCENT}; }}")
            b.setText("✓" if on else "")


class PaintRow(QWidget):
    chosen = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        h = QHBoxLayout()
        self.title = label("Paint", "muted", False)
        self.more = QCheckBox("Metallic and glow")
        self.more.setToolTip("Finishes that exist in the game's paint list but are only given to a few items")
        self.more.toggled.connect(lambda _: self._fill())
        h.addWidget(self.title)
        h.addStretch(1)
        h.addWidget(self.more)
        v.addLayout(h)
        self.s = Swatches(15, 20)
        self.s.chosen.connect(self._pick)
        v.addWidget(self.s)
        self.paints, self.value = [], 0

    def set_paints(self, paints):
        self.paints = paints
        self._fill()

    def _fill(self):
        self.s.fill([(0, st.RAISED, "Unpainted")] + [(p["id"], shown(p["color"]), p["name"]) for p in self.paints if p["common"] or self.more.isChecked()])
        self.select(self.value)

    def select(self, value):
        self.value = value or 0
        self.s.select(self.value)
        self.title.setText("Paint: " + next((p["name"] for p in self.paints if p["id"] == self.value), "none"))

    def _pick(self, v):
        self.select(v)
        self.chosen.emit(v)


# -- pages -----------------------------------------------------------------------
class ProductPage(Page):
    """Balls, boosts, goal explosions or Rumble powers."""
    want = pyqtSignal(str, dict, str)         # kind, spec, title

    def __init__(self, kind, title, note, pictures, store):
        super().__init__(title, note)
        self.kind, self.cat = kind, None
        self.grid = ItemGrid(pictures, f"Search {title.lower()}", store if kind in ("boost", "explosion") else None)
        self.search = self.grid.search
        self.grid.locked.setVisible(kind not in ("power", "ball"))
        self.grid.chosen.connect(self._item)
        self.box.addWidget(self.grid, 1)
        self.paint = PaintRow()
        self.paint.chosen.connect(lambda _: self._send())
        self.team = combo()
        self.team.addItems(["Blue team", "Orange team"])
        self.team.activated.connect(lambda _: self._send())
        self.team.setVisible(kind == "explosion")
        self.box.addWidget(self.team)
        self.box.addWidget(self.paint)
        self.paint.hide()
        self.item = None

    def set_catalogue(self, c):
        self.cat = c
        self.paint.set_paints(c["paints"])
        rows = c[self.kind + "s"] if self.kind in ("power", "ball") else sorted((i for i in c["items"] if i["kind"] == self.kind), key=lambda i: i["title"].lower())
        self.grid.fill(rows, self.item["name"] if self.item else None)

    def _item(self, d):
        self.item = d
        self.paint.setVisible(bool(d.get("paintable")))
        self._send()

    def _send(self):
        if self.item:
            spec = {"name": self.item["name"], "paint": self.paint.value if self.item.get("paintable") else 0}
            if self.kind == "explosion":
                spec["team"] = self.team.currentIndex()
            self.want.emit(self.kind, spec, self.item["title"])

    def again(self):
        if self.item is None:            # nothing chosen yet: show the first one
            first = next((r for r in self.grid.all if r["state"] == "ok"), None)
            if first:
                self.item = first
                self.paint.setVisible(bool(first.get("paintable")))
                self.grid.fill(self.grid.all, first["name"])
        self._send()


class GaragePage(Page):
    """Puts a vehicle together slot by slot, like the game's garage."""
    want = pyqtSignal(str, dict, str)

    def __init__(self, store, pictures):
        super().__init__("Vehicles", "Choose a part, see it on the car at once.")
        self.store, self.cat, self.by_name = store, None, {}
        self.spec = json.loads(json.dumps({**START, **(store.settings["garage"] or {})}))
        self.spec.pop("wheels_rear", None)
        self.slot = "body"
        h = QHBoxLayout()
        self.saved = combo()
        self.saved.activated.connect(self._load)
        h.addWidget(self.saved, 1)
        h.addWidget(button("", self._save, icon="save", tip="Save this design"))
        self.drop = button("", self._delete, icon="close", tip="Delete the chosen design")
        h.addWidget(self.drop)
        h.addWidget(button("", self._random, icon="dice", tip="Random design"))
        self.box.addLayout(h)
        g = QGridLayout()
        g.setSpacing(4)
        self.group, self.tabs = QButtonGroup(self), {}
        for k, (key, _, title) in enumerate(SLOTS):
            b = QPushButton(title)
            b.setObjectName("slot")
            b.setCheckable(True)
            b.setMinimumWidth(60)
            b.clicked.connect(lambda _=False, s=key: self.open_slot(s))
            self.group.addButton(b)
            self.tabs[key] = b
            g.addWidget(b, k // 2, k % 2)
        self.box.addLayout(g)
        self.grid = ItemGrid(pictures, "Search parts", store)
        self.search = self.grid.search
        self.grid.chosen.connect(self._item)
        self.box.addWidget(self.grid, 1)
        self.paint = PaintRow()
        self.paint.chosen.connect(self._paint)
        self.box.addWidget(self.paint)
        self.colors = QWidget()
        c = QVBoxLayout(self.colors)
        c.setContentsMargins(0, 0, 0, 0)
        c.setSpacing(6)
        self.team = combo()
        self.team.addItems(["Blue team", "Orange team"])
        self.team.activated.connect(self._team)
        c.addWidget(self.team)
        self.main, self.accent = Swatches(10, 24), Swatches(15, 20)
        for key, title, w in (("team_color", "Primary colour", self.main), ("custom_color", "Accent colour", self.accent)):
            r = QHBoxLayout()
            r.addWidget(label(title, "muted", False))
            r.addStretch(1)
            r.addWidget(button("Other colour", lambda k=key: self._custom(k), "flat", tip="Any colour; the game itself only offers the ones below"))
            r.addWidget(button("Game default", lambda k=key: self._colour(k, None), "flat"))
            c.addLayout(r)
            w.chosen.connect(lambda v, k=key: self._colour(k, list(v)))
            c.addWidget(w)
        c.addStretch(1)
        self.box.addWidget(self.colors, 1)
        self.colors.hide()
        self.paint.hide()
        self._designs()

    # -- data --
    def set_catalogue(self, c):
        self.cat = c
        self.by_name = {i["name"].lower(): i for i in c["items"]}
        self.paint.set_paints(c["paints"])
        self.accent.fill([(tuple(x), shown(x, False), "Accent colour") for x in c["palettes"]["accent"]["colors"]])
        self._palette()
        self.open_slot(self.slot)

    def _palette(self):
        t = 1 if self.spec.get("team") else 0
        self.team.setCurrentIndex(t)
        self.main.fill([(tuple(x), shown(x, False), "Primary colour") for x in self.cat["palettes"]["orange" if t else "blue"]["colors"]])
        for w, k in ((self.main, "team_color"), (self.accent, "custom_color")):
            w.select(tuple(self.spec[k]) if self.spec.get(k) else None)

    def _rows(self, slot, kind):
        rows = [i for i in self.cat["items"] if i["kind"] == kind]
        body = (self.spec.get("body") or "").lower()
        if slot == "skin":              # decals made for this body, then the universal ones
            own = [i for i in rows if body in {b.lower() for b in i.get("bodies", ())}]
            rows = sorted(own, key=lambda i: i["title"].lower()) + sorted((i for i in rows if "bodies" not in i and self._universal(i, body)), key=lambda i: i["title"].lower())
        else:
            rows = sorted(rows, key=lambda i: i["title"].lower())
        if slot not in ("body", "wheels"):
            rows = [{"name": "", "title": {"team_finish": "Default", "custom_finish": "Default"}.get(slot, "None"), "state": "ok", "kind": kind}] + rows
        return rows

    def _universal(self, i, body):
        """Older decals say which body they fit only in their name: Skin_<Body>_<Design>."""
        if not hasattr(self, "_words") or self._words[0] is not self.cat:
            self._words = self.cat, {b["name"].lower().split("_", 1)[-1] for b in self.cat["items"] if b["kind"] == "body"}
        part = i["name"].lower().split("_")
        return len(part) < 3 or part[1] not in self._words[1] or part[1] == body.split("_", 1)[-1]

    # -- slots --
    def open_slot(self, slot):
        self.slot = slot
        self.tabs[slot].setChecked(True)
        colours = slot == "colors"
        self.colors.setVisible(colours)
        self.grid.setVisible(not colours)
        if self.cat is None:
            return
        self._labels()
        if colours:
            self.paint.hide()
            return
        kind = next(k for s, k, _ in SLOTS if s == slot)
        self.grid.fill(self._rows(slot, kind), self.spec.get(slot) or "")
        self._paint_row()

    def _paint_row(self):
        i = self.by_name.get((self.spec.get(self.slot) or "").lower())
        self.paint.setVisible(bool(i and i.get("paintable")) and self.slot != "colors")
        self.paint.select(self.spec["paints"].get(self.slot, 0))

    def _labels(self):
        for key, _, title in SLOTS:
            i = self.by_name.get((self.spec.get(key) or "").lower()) if key != "colors" else None
            t = i["title"] if i else "Orange team" if key == "colors" and self.spec.get("team") else "Blue team" if key == "colors" else "Default" if "finish" in key else "None"
            b = self.tabs[key]
            b.setText(b.fontMetrics().elidedText(f"{title}: {t}", Qt.TextElideMode.ElideRight, max(120, b.width() - 16)))
            b.setToolTip(f"{title}: {t}")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.cat:
            self._labels()

    # -- changes --
    def _item(self, d):
        if d["name"]:
            self.spec[self.slot] = d["name"]
        else:
            self.spec.pop(self.slot, None)
        i = self.by_name.get(d["name"].lower())
        if not i or not i.get("paintable"):
            self.spec["paints"].pop(self.slot, None)
        if self.slot == "body":              # a decal made for another body does not fit this one
            s = self.by_name.get((self.spec.get("skin") or "").lower())
            if s and s["name"] not in {r["name"] for r in self._rows("skin", "skin")}:
                self.spec.pop("skin")
        self._paint_row()
        self._changed()

    def _paint(self, v):
        if v:
            self.spec["paints"][self.slot] = v
        else:
            self.spec["paints"].pop(self.slot, None)
        self._changed()

    def _team(self, i):
        self.spec["team"] = i
        self.spec.pop("team_color", None)
        self._palette()
        self._changed()

    def _colour(self, key, v):
        if v is None:
            self.spec.pop(key, None)
        else:
            self.spec[key] = [round(float(x), 4) for x in v]
        self._palette()
        self._changed()

    def _custom(self, key):
        now = self.spec.get(key) or [0.1, 0.4, 0.9]
        q = QColorDialog.getColor(QColor.fromRgbF(*(min(1.0, max(0.0, x)) for x in now)), self, "Colour")
        if q.isValid():
            self._colour(key, [q.redF(), q.greenF(), q.blueF()])

    def _changed(self):
        self._labels()
        self.store.set(garage=self.spec)
        self.again()

    def again(self):
        i = self.by_name.get((self.spec.get("body") or "").lower())
        self.want.emit("car", json.loads(json.dumps(self.spec)), self.saved.currentData() or (i["title"] if i else "Vehicle"))

    def _random(self):
        if not self.cat:
            return
        spec = {"team": random.randint(0, 1), "paints": {}}
        self.spec = spec
        for slot, kind, _ in SLOTS[:-1]:
            if slot not in ("body", "wheels", "boost") and random.random() < 0.3:
                continue
            rows = [r for r in self._rows(slot, kind) if r["state"] == "ok" and r["name"]]
            if rows:
                r = random.choice(rows)
                spec[slot] = r["name"]
                if r.get("paintable") and random.random() < 0.6:
                    spec["paints"][slot] = random.randint(1, 13)
        pal = self.cat["palettes"]
        spec["team_color"], spec["custom_color"] = random.choice(pal["orange" if spec["team"] else "blue"]["colors"]), random.choice(pal["accent"]["colors"])
        self.saved.setCurrentIndex(0)
        self._palette()
        self.open_slot(self.slot)
        self._changed()

    # -- saved designs --
    def _designs(self, now=""):
        self.saved.clear()
        self.saved.addItem("Current design", "")
        for n in sorted(self.store.garages, key=str.lower):
            self.saved.addItem(n, n)
        self.saved.setCurrentIndex(max(0, self.saved.findData(now)))
        self.drop.setEnabled(bool(now))

    def _save(self):
        n, ok = QInputDialog.getText(self, "Save design", "Name", text=self.saved.currentData() or "")
        n = n.strip()
        if ok and n:
            self.store.save_garage(n, self.spec)
            self._designs(n)

    def _load(self, _):
        n = self.saved.currentData()
        self.drop.setEnabled(bool(n))
        if n:
            self.spec = {"paints": {}, **json.loads(json.dumps(self.store.garages[n]))}
            self.spec.pop("wheels_rear", None)              # designs of older versions; every wheel is the same, as in the game
            if self.cat:
                self._palette()
                self.open_slot(self.slot)
            self._changed()

    def _delete(self):
        n = self.saved.currentData()
        if n and QMessageBox.question(self, "Delete design", f"Delete the design {n}?") == QMessageBox.StandardButton.Yes:
            self.store.delete_garage(n)
            self._designs()


# -- preview --------------------------------------------------------------------
STATES = (("idle", "Parked", "Standing still"), ("drive", "Driving", "What the item shows at normal speed"), ("boost", "Boosting", "Boost button held"), ("supersonic", "Supersonic", "Boosting faster than 22 m/s, with trails and unfolded parts"))


class ItemView(QWidget):
    """Toolbar, 3D view and timeline for the item being put together."""

    def __init__(self, store):
        super().__init__()
        self.store = store
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("viewbar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 5, 8, 5)
        h.setSpacing(2)
        self.states, self.buttons = QButtonGroup(self), {}
        for i, (k, t, tip) in enumerate(STATES):
            b = button(t, self._state, "flat", tip=tip)
            b.setCheckable(True)
            b.setChecked(k == "idle")
            self.states.addButton(b, i)
            self.buttons[k] = b
            h.addWidget(b)
        self.title = label("", "head", False)
        self.title.setMinimumWidth(1)                # the name gives way when the preview is narrow
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        h.addSpacing(8)
        h.addWidget(self.title, 1)
        self.wire = button("Edges", self._look, "flat", tip="Draw the edges on top")
        self.floor = button("Grid", self._look, "flat", tip="Reference grid on the ground")
        for b in (self.wire, self.floor):
            b.setCheckable(True)
            h.addWidget(b)
        self.floor.setChecked(True)
        self.place = combo()
        self.place.setToolTip("What the item is shown in: an extracted arena or a plain colour")
        self.place.setAccessibleName("Background")
        self.place.activated.connect(self._place)
        h.addWidget(self.place)
        h.addWidget(button("", lambda: self.vp.home(), "flat", "frame", "Frame it (F)"))
        v.addWidget(bar)
        self.vp = Viewport(store.settings["animate"])
        self.vp.loaded.connect(self._loaded)
        v.addWidget(self.vp, 1)
        self.line = QWidget()
        self.line.setObjectName("viewbar")
        h = QHBoxLayout(self.line)
        h.setContentsMargins(8, 5, 12, 5)
        self.play = button("", self._play, "flat", "pause", "Play or pause (Space)")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderPressed.connect(lambda: self._hold(True))
        self.slider.valueChanged.connect(self._scrub)
        self.time = label("", "muted", False)
        self.time.setMinimumWidth(84)
        for x, k in ((self.play, 0), (self.slider, 1), (self.time, 0)):
            h.addWidget(x, k)
        self.line.hide()
        v.addWidget(self.line)
        self.paused, self._auto = False, False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(50)

    def arenas(self, found: dict) -> None:
        """``found``: scene file of every extracted arena by the name players know."""
        self.scenes = found
        now = self.store.settings["backdrop"]
        self.place.clear()
        self.place.addItem("No arena", "")
        for n in sorted(found):
            self.place.addItem(n, n)
        if now not in found and now:                # "auto", or one that was deleted
            now = next(iter(sorted(found)), "")
        self.place.setCurrentIndex(max(0, self.place.findData(now)))
        self.place.setEnabled(bool(found))
        self._show_place()

    def _place(self):
        self.store.set(backdrop=self.place.currentData())
        self._show_place()

    def _show_place(self):
        n = self.place.currentData()
        self.vp.backdrop(self.scenes.get(n, "") if n and self.isVisible() else self.vp._arena_path if n else "")
        self.floor.setVisible(not n)
        self._look()

    def showEvent(self, e):                         # the arena is only read once items are looked at
        super().showEvent(e)
        self._show_place()

    scenes: dict = {}

    def clear(self):
        self.vp.close_scene()
        self.title.setText("")
        self.line.hide()

    def _loaded(self):
        doc, r = self.vp.data.doc, self.vp.r
        kind = doc["kind"]
        for k, b in self.buttons.items():
            b.setVisible(kind in ("car", "boost") and not (kind == "boost" and k == "idle") or kind == "ball" and k in ("idle", "supersonic"))
        if kind == "ball" and self.states.checkedId() not in (0, 3):
            self.buttons["idle"].setChecked(True)
        if kind == "boost" and self.states.checkedId() == 0:
            self.buttons["boost"].setChecked(True)
        self.line.setVisible(bool(r.timeline))
        if r.timeline and not self.vp._keep:
            self._hold(False)
            r.restart()
        self._state()
        self._look()

    def _state(self):
        r = self.vp.r
        if r is None or r.data is None:
            return
        kind = r.data.doc["kind"]
        k = STATES[max(self.states.checkedId(), 0)][0]
        r.states = {"idle", "drive", "boost", "supersonic"} if kind not in ("car", "boost", "ball") else {"idle", k} | ({"boost"} if k == "supersonic" else set())
        self.vp.update()

    def _look(self):
        r = self.vp.r
        if r is None:
            return
        r.wire, r.floor = self.wire.isChecked(), self.floor.isChecked() and not self.place.currentData()
        c = QColor(self.store.settings["look"].get("stage", st.STAGE))
        r.stage = r.before_grade([x / 255 for x in c.getRgb()[:3]])
        self.vp.update()

    def controls(self, d):
        if self.vp.r:
            self.vp.r.controls = d
            self.vp.update()

    # -- timeline --
    def _hold(self, on):
        r = self.vp.r
        self.paused = on
        self.play.setIcon(st.icon("play" if on else "pause"))
        if r is None:
            return
        if on:
            r.clock = r.now()
        elif r.clock is not None:
            r.t0 = __import__("time").time() - r.clock
            r.clock = None

    def _play(self):
        self._hold(not self.paused)

    def _scrub(self, v):
        r = self.vp.r
        if not self._auto and r is not None and r.timeline:
            if not self.paused:
                self._hold(True)
            r.clock = v / 1000 * r.timeline
            self.vp.update()

    def _tick(self):
        r = self.vp.r
        if self.line.isVisible() and r is not None and r.timeline:
            t = r.now()
            self._auto = True
            if not self.slider.isSliderDown():
                self.slider.setValue(int(1000 * t / r.timeline))
            self._auto = False
            self.time.setText(f"{t:.2f} / {r.timeline:.1f} s")

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space and self.line.isVisible():
            self._play()
        else:
            super().keyPressEvent(e)


# -- right side -------------------------------------------------------------------
class ItemPanel(QScrollArea):
    """Facts, vehicle controls, export settings and the fidelity report of an item."""
    controls = pyqtSignal(dict)
    export = pyqtSignal(dict)
    send = pyqtSignal(dict)

    def __init__(self, store):
        super().__init__()
        self.store, self.doc = store, None
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        w.setObjectName("panel")
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.setWidget(w)
        s = self.info = Section("Item")
        self.name, self.facts, self.note = label("Nothing chosen", "title"), Facts(), label("", "muted")
        for x in (self.name, self.facts, self.note):
            s.box.addWidget(x)
        v.addWidget(s)
        self.car = self._car()
        v.addWidget(self.car)
        v.addWidget(self._export())
        s = self.rep = Section("Fidelity report", False)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setWordWrap(True)
        self.tree.setMinimumHeight(260)
        s.box.addWidget(self.tree)
        v.addWidget(s)
        v.addStretch(1)
        self.set_doc(None)

    def _car(self):
        s = Section("Vehicle controls")
        self.sliders = {}
        rows = [("steer", "Steering", -45, 45, "°", 1), ("FL", "Front left suspension", -10, 10, " cm", 1), ("FR", "Front right suspension", -10, 10, " cm", 1),
                ("BL", "Back left suspension", -10, 10, " cm", 1), ("BR", "Back right suspension", -10, 10, " cm", 1), ("height", "Body height", -10, 10, " cm", 1),
                ("pitch", "Body pitch", -10, 10, "°", 1), ("lean", "Body lean", -10, 10, "°", 1), ("roll", "Wheel turn", 0, 360, "°", 1)]
        g = QGridLayout()
        g.setVerticalSpacing(5)
        for i, (k, t, lo, hi, unit, _) in enumerate(rows):
            x, n = QSlider(Qt.Orientation.Horizontal), QLabel()
            x.setRange(lo * 10, hi * 10)
            x.setAccessibleName(t)
            n.setObjectName("muted")
            n.setMinimumWidth(56)
            n.setAlignment(Qt.AlignmentFlag.AlignRight)
            x.valueChanged.connect(lambda v, n=n, u=unit: (n.setText(f"{v / 10:.1f}{u}"), self._move()))
            n.setText(f"0.0{unit}")
            g.addWidget(label(t, "muted", False), i, 0)
            g.addWidget(x, i, 1)
            g.addWidget(n, i, 2)
            self.sliders[k] = x
        s.box.addLayout(g)
        s.box.addWidget(button("Reset", self.reset))
        s.box.addWidget(label("The same controls come with the vehicle in Blender, where they can be animated.", "muted"))
        return s

    def values(self) -> dict:
        v = {k: x.value() / 10 for k, x in self.sliders.items()}
        rad = math.radians
        return {"steer": rad(v["steer"]), "pitch": rad(v["pitch"]), "lean": rad(v["lean"]), "height": v["height"] / 100,
                "suspension": {w: v[w] / 100 for w in ("FL", "FR", "BL", "BR")}, "roll": {w: rad(v["roll"]) for w in ("FL", "FR", "BL", "BR")}}

    def _move(self):
        self.controls.emit(self.values())

    def reset(self):
        for x in self.sliders.values():
            x.setValue(0)

    def _export(self):
        s = self.exp = Section("Export")
        self.label = QLineEdit()
        self.label.setPlaceholderText("Name")
        s.box.addWidget(label("Name", "muted"))
        s.box.addWidget(self.label)
        self.mode = combo()
        for k, t, _ in MODES:
            self.mode.addItem(t, k)
        self.mode_note = label("", "muted")
        notes = {"VISUAL": "The game's own shaders with the light of the preview, or of the arena when one is in the file. Closest to the game.",
                 "OPTIMIZED": "The game's materials on Principled BSDF: reacts to your Blender lights.", "ORIGINAL": "Meshes with plain texture setups."}
        self.mode.currentIndexChanged.connect(lambda _: self.mode_note.setText(notes[self.mode.currentData()]))
        self.mode_label = label("Fidelity mode", "muted")
        s.box.addWidget(self.mode_label)
        s.box.addWidget(self.mode)
        s.box.addWidget(self.mode_note)
        self.mode_note.setText(notes["VISUAL"])
        self.size = combo()
        for n, t in SIZES:
            self.size.addItem(t, n)
        s.box.addWidget(label("Textures", "muted"))
        s.box.addWidget(self.size)
        self.pack, self.picture = QCheckBox("Pack textures into the .blend file"), QCheckBox("Also render a picture")
        s.box.addWidget(self.pack)
        s.box.addWidget(self.picture)
        self.b_send = button("Import into open Blender", lambda: self.send.emit(self.options()), "primary", "export", "Needs Blender open with the RL Porting add-on")
        self.b_save = button("Save .blend file", lambda: self.export.emit(self.options()), icon="save")
        s.box.addWidget(self.b_send)
        s.box.addWidget(self.b_save)
        self.after = label("", "muted")
        s.box.addWidget(self.after)
        return s

    def options(self) -> dict:
        return {"name": self.label.text().strip() or self.name.text(), "mode": self.mode.currentData(), "max_texture": self.size.currentData(), "pack": self.pack.isChecked(),
                "bake": 1024, "formats": ["blend"] + (["png"] if self.picture.isChecked() else [])}

    def set_target(self, k):
        c4d = k == "c4d"
        for x in (self.b_send, self.pack, self.picture, self.mode, self.mode_label, self.mode_note):
            x.setVisible(not c4d)
        self.b_save.setText("Save Cinema 4D files" if c4d else "Save .blend file for Octane" if k == "octane" else "Save .blend file")
        self.target = k
        self._after()

    target = "blender"

    def _after(self):
        self.after.setText("Run the saved script in Cinema 4D (Extensions > User Scripts > Run Script). Rig controls stay in the Blender version." if self.target == "c4d" else self.AFTER.get(self.kind, ""))

    kind = ""

    AFTER = {"car": "In Blender: select the vehicle's rig and open the RL Porting tab for steering, suspension, wheels, boost and driving along a path.",
             "boost": "In Blender: the boost follows the curve that comes with it. Edit the curve or its speed in the RL Porting tab and press Update boost.",
             "ball": "In Blender: move or roll the ball freely; the Supersonic switch shows its trail.",
             "explosion": "In Blender: the explosion starts at the current frame.", "power": "In Blender: the power starts at the current frame."}

    def set_item(self, title, kind, spec, item=None):
        self.name.setText(title)
        self.label.setText(title)
        self.kind = kind
        self._after()
        self.car.setVisible(kind == "car")
        self.info.title = {"car": "Vehicle", "boost": "Boost", "explosion": "Goal explosion", "power": "Rumble power", "ball": "Ball"}[kind]
        self.info.set_open(True)
        self.note.setText((item or {}).get("about", ""))

    def set_doc(self, doc):
        self.doc = doc
        self.rep.setVisible(doc is not None)
        self.b_send.setEnabled(doc is not None)
        self.b_save.setEnabled(doc is not None)
        if doc is None:
            self.car.hide()
            self.facts.fill([])
            return
        objs = [o for o in doc["objects"] if not o["hidden"]]
        rows = [("Objects", len(objs)), ("Triangles", f"{sum(doc['meshes'][o['mesh']]['tris'] for o in objs):,}"),
                ("Materials", f"{len(doc['materials'])}, {sum(m['source'] == 'shader' for m in doc['materials'].values())} from game shaders"), ("Particle systems", len(doc["effects"]))]
        if doc.get("timeline"):
            rows.append(("Length", f"{doc['timeline']:.1f} s"))
        self.facts.fill(rows)
        fill_report(self.tree, doc)
