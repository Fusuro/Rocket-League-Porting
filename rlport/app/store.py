"""Settings, export presets and history, kept as readable JSON in the data folder."""
from __future__ import annotations

import json
import os
import time

from .. import paths

DEFAULTS = {
    "game": "", "blender": "", "exports": paths.DEFAULT_EXPORTS, "keys": "", "preview_texture": 2048, "parallel": 2, "animate": True,
    "geometry": "", "preset": "Closest to the game", "map": "", "garage": {}, "look": {}, "page": 0, "sort": "name", "backdrop": "auto", "target": "blender",
}
EXTRACT = {"max_texture": 0, "lods": False, "no_hidden": False, "no_baked": False, "scripted_levels": False}
EXPORT = {"mode": "VISUAL", "formats": ["blend"], "hidden": False, "lights": True, "fog": True, "post": True, "captures": True, "pack": False, "bake_size": 1024}
BUILTIN = {
    "Closest to the game": {**EXTRACT, **EXPORT},
    "Relightable in Blender": {**EXTRACT, **EXPORT, "mode": "OPTIMIZED"},
    "Original assets (FBX + glTF)": {**EXTRACT, **EXPORT, "mode": "ORIGINAL", "formats": ["fbx", "glb"], "lods": True},
    "Quick look": {**EXTRACT, **EXPORT, "max_texture": 1024, "formats": ["png"]},
}


def _read(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1)
    os.replace(path + ".tmp", path)


class Store:
    def __init__(self):
        self._s, self._p, self._h = (os.path.join(paths.DATA_DIR, n) for n in ("settings.json", "presets.json", "history.json"))
        self._g = os.path.join(paths.DATA_DIR, "vehicles.json")
        self.settings = {**DEFAULTS, **_read(self._s, {})}
        self.user_presets = _read(self._p, {})
        self.history = _read(self._h, [])
        self.garages = _read(self._g, {})

    def set(self, **values):
        self.settings.update(values)
        _write(self._s, self.settings)

    @property
    def presets(self) -> dict:
        base = {**EXTRACT, **EXPORT}
        return {**BUILTIN, **{k: {**base, **v} for k, v in self.user_presets.items()}}

    def save_preset(self, name, values):
        self.user_presets[name] = values
        _write(self._p, self.user_presets)

    def delete_preset(self, name):
        self.user_presets.pop(name, None)
        _write(self._p, self.user_presets)

    def save_garage(self, name, spec):
        self.garages[name] = spec
        _write(self._g, self.garages)

    def delete_garage(self, name):
        self.garages.pop(name, None)
        _write(self._g, self.garages)

    def add_history(self, kind, title, ok, files, note="", redo=None):
        self.history.insert(0, {"time": time.strftime("%Y-%m-%d %H:%M"), "kind": kind, "title": title, "ok": ok, "files": files, "note": note, "redo": redo})
        del self.history[400:]
        _write(self._h, self.history)

    def clear_history(self):
        self.history = []
        _write(self._h, self.history)
