"""Right sidebar: arena facts, selection, visibility, export configuration, fidelity report."""
from __future__ import annotations

import collections

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QGuiApplication
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QInputDialog, QMessageBox, QScrollArea, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget)

from ..blender.bridge import FORMATS
from . import store as cfg
from . import style as st
from .pages import button, label

MODES = [("VISUAL", "Visual Reconstruction", "Game shaders, baked lighting, fog and image pass. Closest to the game, but not relightable."),
         ("OPTIMIZED", "Blender Optimized", "Game materials on Principled BSDF, lit by the arena's lights as Blender lights."),
         ("ORIGINAL", "Original Assets", "Untouched meshes with plain texture setups.")]
SIZES = [(0, "Original resolution"), (4096, "Up to 4096"), (2048, "Up to 2048"), (1024, "Up to 1024"), (512, "Up to 512")]


def combo() -> QComboBox:
    c = QComboBox()
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(8)
    return c


class Section(QWidget):
    def __init__(self, title, open_=True):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.title = title
        self.head = button("", self.toggle, "section")
        self.body = QWidget()
        self.box = QVBoxLayout(self.body)
        self.box.setContentsMargins(14, 2, 14, 14)
        self.box.setSpacing(7)
        v.addWidget(self.head)
        v.addWidget(self.body)
        self.set_open(open_)

    def set_open(self, on):
        self.body.setVisible(on)
        self.head.setText(("▾  " if on else "▸  ") + self.title)
        self.head.setAccessibleName(self.title)

    def toggle(self):
        self.set_open(self.body.isHidden())


class Facts(QWidget):
    def __init__(self):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setVerticalSpacing(4)
        self.grid.setColumnStretch(1, 1)
        self.rows = []

    def fill(self, rows):
        """Labels are kept and reused. Selectable ones hold a text document, and Qt crashed when
        many of those came and went, so copying is in the context menu instead."""
        while len(self.rows) < len(rows):
            a, b = label("", "muted", False), label("")
            a.setAlignment(Qt.AlignmentFlag.AlignTop)
            for w in (a, b):
                w.setTextFormat(Qt.TextFormat.PlainText)
            copy = QAction("Copy", b)
            copy.triggered.connect(lambda _, b=b: QGuiApplication.clipboard().setText(b.text()))
            b.addAction(copy)
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
            self.grid.addWidget(a, len(self.rows), 0)
            self.grid.addWidget(b, len(self.rows), 1)
            self.rows.append((a, b))
        for i, (a, b) in enumerate(self.rows):
            a.setVisible(i < len(rows))
            b.setVisible(i < len(rows))
            if i < len(rows):
                a.setText(str(rows[i][0]))
                b.setText(str(rows[i][1]))


def fill_report(t, doc, missing=()):
    """What was extracted, approximated and lost, as a tree."""
    r = doc["report"]
    t.clear()
    lost = [f"{x['name']}: {x.get('error', x['kind'])}" for x in doc["textures"].values() if x.get("kind") == "missing"] + [f"{f}: file deleted" for f in missing]
    approx = collections.defaultdict(list)
    for a in r["approximated"]:
        who, _, why = a.partition(": ")
        approx[why or who] += [who] if why else []
    groups = [("Extracted from the game", st.GOOD, [f"{n} {k}" for k, n in r["extracted"].items()]),
              ("Approximated", st.WARN, None), ("Not recoverable", st.BAD, r["unrecovered"]), ("Missing textures", st.BAD, lost), ("Problems", st.BAD, r["problems"])]
    for title, color, rows in groups:
        if rows is not None and not rows and title in ("Missing textures", "Problems"):
            continue
        n = len(approx) if rows is None else len(rows)
        g = QTreeWidgetItem([f"{title} ({n})"])
        g.setForeground(0, st.QColor(color))
        t.addTopLevelItem(g)
        if rows is None:
            for why, who in sorted(approx.items(), key=lambda kv: -len(kv[1])):
                i = QTreeWidgetItem([f"{why} ({len(who)})" if who else why])
                i.setToolTip(0, why)
                g.addChild(i)
                for w in who:
                    i.addChild(QTreeWidgetItem([w]))
        else:
            for x in rows:
                i = QTreeWidgetItem([x])
                i.setToolTip(0, x)
                g.addChild(i)
            g.setExpanded(True)


class Inspector(QScrollArea):
    visibility = pyqtSignal(object, bool)       # hidden categories, show hidden objects
    save = pyqtSignal(str)                      # scope: all, visible, selection
    send = pyqtSignal(str)
    isolate = pyqtSignal()
    hide_selection = pyqtSignal()

    def __init__(self, store):
        super().__init__()
        self.store = store
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        w.setObjectName("panel")
        self.v = QVBoxLayout(w)
        self.v.setContentsMargins(0, 0, 0, 0)
        self.v.setSpacing(0)
        self.setWidget(w)
        s = self.info = Section("Map information")
        self.name, self.facts = label("No arena open", "title"), Facts()
        s.box.addWidget(self.name)
        s.box.addWidget(self.facts)
        s = self.sel = Section("Selection")
        self.sel_name, self.sel_facts = label("", "head"), Facts()
        self.sel_note = label("", "muted")
        h = QHBoxLayout()
        h.addWidget(button("Isolate", self.isolate.emit, tip="Show only this (I)"))
        h.addWidget(button("Hide", self.hide_selection.emit, tip="Hide this (H)"))
        for x in (self.sel_name, self.sel_facts, self.sel_note):
            s.box.addWidget(x)
        s.box.addLayout(h)
        s = self.stats = Section("Asset statistics")
        self.stat_facts = Facts()
        s.box.addWidget(self.stat_facts)
        s = self.vis = Section("Visibility", False)
        self.checks, self.vis_box = {}, QVBoxLayout()
        s.box.addLayout(self.vis_box)
        self.show_hidden = QCheckBox("Objects hidden in the game")
        self.show_hidden.toggled.connect(self._vis)
        s.box.addWidget(self.show_hidden)
        self._export_section()
        self._texture_section()
        self._light_section()
        s = self.rep = Section("Fidelity report", False)
        self.rep_note = label("", "muted")
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setWordWrap(True)
        self.tree.setMinimumHeight(280)
        s.box.addWidget(self.rep_note)
        s.box.addWidget(self.tree)
        for x in (self.info, self.sel, self.stats, self.vis, self.exp, self.tex, self.light, self.rep):
            self.v.addWidget(x)
        self.v.addStretch(1)
        self.sel.hide()
        self.apply(store.presets.get(store.settings["preset"], store.presets["Closest to the game"]))
        self.set_scene(None)

    # -- export configuration ----------------------------------------------
    def _export_section(self):
        s = self.exp = Section("Export configuration")
        self.preset = combo()
        self.preset.activated.connect(self._preset)
        h = QHBoxLayout()
        h.addWidget(self.preset, 1)
        h.addWidget(button("Save", self._save_preset, tip="Save these settings as a preset"))
        self.drop = button("Delete", self._delete_preset, tip="Delete this preset")
        h.addWidget(self.drop)
        s.box.addWidget(label("Preset", "muted"))
        s.box.addLayout(h)
        self._presets()
        self.mode = combo()
        for k, t, _ in MODES:
            self.mode.addItem(t, k)
        self.mode_note = label("", "muted")
        self.mode.currentIndexChanged.connect(self._mode)
        s.box.addWidget(label("Fidelity mode", "muted"))
        s.box.addWidget(self.mode)
        s.box.addWidget(self.mode_note)
        self.files_note = label("Files to create", "muted")
        s.box.addWidget(self.files_note)
        self.formats = {}
        for k, t in FORMATS.items():
            if k == "c4d":
                continue
            self.formats[k] = c = QCheckBox(t)
            c.toggled.connect(self._ready)
            s.box.addWidget(c)
        self.formats["fbx"].setToolTip("FBX, OBJ and glTF cannot hold the game's shaders: their colours are baked to plain textures")
        self.scope = combo()
        for k, t in (("all", "Whole arena"), ("visible", "Only what is visible"), ("selection", "Only the selection")):
            self.scope.addItem(t, k)
        s.box.addWidget(label("What to export", "muted"))
        s.box.addWidget(self.scope)
        self.hidden, self.pack = QCheckBox("Include objects hidden in the game"), QCheckBox("Pack textures into the .blend file")
        s.box.addWidget(self.hidden)
        s.box.addWidget(self.pack)
        self.save_button = button("Export files", lambda: self.save.emit(self.scope.currentData()), "primary", "export")
        self.send_button = button("Send to open Blender", lambda: self.send.emit(self.scope.currentData()), tip="Needs Blender open with the RL Porting add-on")
        s.box.addWidget(self.save_button)
        s.box.addWidget(self.send_button)

    def set_target(self, k):
        c4d = k == "c4d"
        for x in (*self.formats.values(), self.pack, self.send_button):
            x.setVisible(not c4d)
        self.files_note.setText("An FBX with the arena, an Alembic file with its effects and a script that puts both together in Cinema 4D." if c4d else
                                "Files to create. The .blend file gets Octane materials." if k == "octane" else "Files to create")
        self.target = k
        self._ready()

    target = "blender"

    def _texture_section(self):
        s = self.tex = Section("Texture settings", False)
        self.max_texture, self.bake = combo(), QComboBox()
        for n, t in SIZES:
            self.max_texture.addItem(t, n)
        for n in (512, 1024, 2048):
            self.bake.addItem(f"{n} px", n)
        f = QFormLayout()
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        f.addRow(label("Size when extracting", "muted"), self.max_texture)
        f.addRow(label("Baked colours for FBX, OBJ and glTF", "muted"), self.bake)
        s.box.addLayout(f)
        self.lods = QCheckBox("Extract lower levels of detail")
        self.no_hidden = QCheckBox("Skip hidden objects when extracting")
        s.box.addWidget(self.lods)
        s.box.addWidget(self.no_hidden)
        self.tex_note = label("Extraction settings apply the next time an arena is extracted.", "muted")
        s.box.addWidget(self.tex_note)

    def _light_section(self):
        s = self.light = Section("Lighting settings", False)
        self.baked = QCheckBox("Extract baked lighting")
        self.scripted = QCheckBox("Extract tutorial and menu levels too")
        self.lights, self.fog, self.post, self.captures = (QCheckBox(t) for t in ("Create Blender lights", "Height fog", "Bloom, tone curve and colour grading", "Render reflections"))
        self.captures.setToolTip("The game films its reflections while running; this renders them from the same places")
        for c in (self.baked, self.scripted, self.lights, self.fog, self.post, self.captures):
            s.box.addWidget(c)

    def _mode(self):
        k = self.mode.currentData()
        self.mode_note.setText(MODES[self.mode.currentIndex()][2])
        self.fog.setEnabled(k == "VISUAL")
        for c in (self.post, self.captures):
            c.setEnabled(k != "ORIGINAL")

    def values(self) -> dict:
        return {"mode": self.mode.currentData(), "formats": [k for k, c in self.formats.items() if c.isChecked()], "hidden": self.hidden.isChecked(), "pack": self.pack.isChecked(),
                "lights": self.lights.isChecked(), "fog": self.fog.isChecked(), "post": self.post.isChecked(), "captures": self.captures.isChecked(), "bake_size": self.bake.currentData(),
                "max_texture": self.max_texture.currentData(), "lods": self.lods.isChecked(), "no_hidden": self.no_hidden.isChecked(),
                "no_baked": not self.baked.isChecked(), "scripted_levels": self.scripted.isChecked()}

    def apply(self, v):
        self.mode.setCurrentIndex(max(0, self.mode.findData(v["mode"])))
        for k, c in self.formats.items():
            c.setChecked(k in v["formats"])
        for c, k in ((self.hidden, "hidden"), (self.pack, "pack"), (self.lights, "lights"), (self.fog, "fog"), (self.post, "post"), (self.captures, "captures"),
                     (self.lods, "lods"), (self.no_hidden, "no_hidden"), (self.scripted, "scripted_levels")):
            c.setChecked(bool(v[k]))
        self.baked.setChecked(not v["no_baked"])
        self.bake.setCurrentIndex(max(0, self.bake.findData(v["bake_size"])))
        self.max_texture.setCurrentIndex(max(0, self.max_texture.findData(v["max_texture"])))
        self._mode()

    def _presets(self):
        self.preset.clear()
        self.preset.addItems(list(self.store.presets))
        self.preset.setCurrentText(self.store.settings["preset"])
        self.drop.setEnabled(self.preset.currentText() in self.store.user_presets)

    def _preset(self):
        n = self.preset.currentText()
        self.store.set(preset=n)
        self.drop.setEnabled(n in self.store.user_presets)
        self.apply(self.store.presets[n])

    def _save_preset(self):
        n, ok = QInputDialog.getText(self, "Save preset", "Name")
        n = n.strip()
        if not ok or not n:
            return
        if n in cfg.BUILTIN:
            QMessageBox.information(self, "Save preset", "That name belongs to a built-in preset. Choose another one.")
            return
        self.store.save_preset(n, self.values())
        self.store.set(preset=n)
        self._presets()

    def _delete_preset(self):
        self.store.delete_preset(self.preset.currentText())
        self.store.set(preset="Closest to the game")
        self._presets()
        self._preset()

    # -- arena -------------------------------------------------------------
    def _ready(self):
        on = self.doc is not None
        self.save_button.setEnabled(on and (self.target == "c4d" or any(c.isChecked() for c in self.formats.values())))
        self.send_button.setEnabled(on)

    doc = None

    def set_map(self, m, picture=None, extra=()):
        """Facts about an arena that has not been extracted."""
        self.name.setText(m["title"])
        self.facts.fill([("Variant", m["variant"] or "Standard"), *extra])

    def set_scene(self, doc, missing=()):
        self.doc = doc
        for s in (self.stats, self.vis, self.rep):
            s.setVisible(doc is not None)
        self._ready()
        self.set_selection([])
        if doc is None:
            self.facts.fill([])
            return
        objs = [o for o in doc["objects"] if not o["hidden"]]
        self.facts.fill([("Extracted", doc["created"].replace("T", " ")), ("Levels", len(doc["levels"])),
                         ("Texture size", dict(SIZES).get(doc["options"]["max_texture"], "")), ("Tool", doc["tool"].split()[-1])])
        tris = sum(doc["meshes"][o["mesh"]]["tris"] * len(o.get("instances") or [0]) for o in objs)
        tex = [t for t in doc["textures"].values() if t.get("file")]
        x = doc["report"]["extracted"]
        self.stat_facts.fill([
            ("Objects", f"{len(objs)} shown, {len(doc['objects']) - len(objs)} hidden"), ("Static meshes", len(doc["meshes"])), ("Triangles", f"{tris:,}"),
            ("Materials", f"{len(doc['materials'])}, {sum(m['source'] == 'shader' for m in doc['materials'].values())} from game shaders"),
            ("Textures", f"{sum(t['class'] != 'LightMapTexture2D' for t in tex)} and {sum(t['class'] == 'LightMapTexture2D' for t in tex)} lightmaps"), ("Lights", len(doc["lights"])),
            ("Duplicates reused", f"{x.get('duplicate meshes reused', 0)} meshes, {x.get('duplicate textures reused', 0)} textures")])
        while self.vis_box.count():
            old = self.vis_box.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self.checks = {}
        self.show_hidden.blockSignals(True)
        self.show_hidden.setChecked(False)
        self.show_hidden.blockSignals(False)
        for c, n in collections.Counter(o["category"] for o in objs).most_common():
            if c == "Reflection capture only":
                continue
            self.checks[c] = b = QCheckBox(f"{c}  ({n})")
            b.setChecked(True)
            b.toggled.connect(self._vis)
            self.vis_box.addWidget(b)
        self._report(doc, missing)

    def _vis(self):
        self.visibility.emit({c for c, b in self.checks.items() if not b.isChecked()}, self.show_hidden.isChecked())

    def _report(self, doc, missing):
        fill_report(self.tree, doc, missing)
        self.rep_note.setText("Baked lighting, meshes and textures are the game's own data. Listed approximations fill gaps the files leave open.")

    def set_selection(self, ids):
        self.sel.setVisible(bool(ids) and self.doc is not None)
        if not ids or self.doc is None:
            return
        by = {o["id"]: o for o in self.doc["objects"]}
        objs = [by[i] for i in ids if i in by]
        if len(objs) > 1:
            self.sel_name.setText(f"{len(objs)} objects")
            self.sel_facts.fill([("Meshes", len({o["mesh"] for o in objs})), ("Triangles", f"{sum(self.doc['meshes'][o['mesh']]['tris'] for o in objs):,}")])
            self.sel_note.setText("")
            return
        o = objs[0]
        m = self.doc["meshes"][o["mesh"]]
        b = m["bounds"]
        lm = o.get("lightmap")
        self.sel_name.setText(o["name"])
        self.sel_facts.fill([("Mesh", m["name"]), ("Package", o["mesh"].split(".")[0]), ("Category", o["category"]), ("Level", o["level"]), ("Triangles", f"{m['tris']:,}"),
                             ("Size", " × ".join(f"{2 * x:.2f}" for x in b[3:6]) + " m"), ("UV sets", m["uvs"]), ("Levels of detail", len(m["lods"])),
                             ("Baked light", {"vertex": "Per vertex", "texture": "Lightmap textures"}.get(lm["kind"]) if lm else "None, lit at run time"),
                             ("Materials", "\n".join((p or "none").split(".")[-1] for p in o["materials"]))])
        notes = [f"{self.doc['materials'][p]['name']}: {n}" for p in dict.fromkeys(o["materials"]) if p in self.doc["materials"] for n in self.doc["materials"][p].get("notes", [])]
        self.sel_note.setText("Approximated: " + "; ".join(notes) if notes else "")

    def set_material(self, mat, users):
        """Selection panel for a material picked in the list."""
        self.sel.show()
        self.sel_name.setText(mat["name"])
        lines = [("Package", mat["path"].split(".")[0]), ("Parent", mat["base"].split(".")[-1]), ("Blending", mat["blend"][6:]), ("Lighting", mat["lighting"][4:]), ("Two-sided", "yes" if mat["two_sided"] else "no"),
                 ("Rebuilt from", "the game's compiled shader" if mat["source"] == "shader" else "its textures (approximation)"), ("Used by", f"{users} objects"),
                 ("Textures", "\n".join(t.split(".")[-1] for t in mat["textures"]) or "none")]
        lines += [(k, f"{v:.3g}") for k, v in mat["scalars"].items()] + [(k, ", ".join(f"{x:.3g}" for x in v)) for k, v in mat["vectors"].items()]
        self.sel_facts.fill(lines)
        self.sel_note.setText("Approximated: " + "; ".join(mat["notes"]) if mat.get("notes") else "")
