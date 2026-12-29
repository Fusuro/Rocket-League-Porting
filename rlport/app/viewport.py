"""3D preview widget."""
from __future__ import annotations

import math
import threading
import time

import numpy as np
from PyQt6.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from ..gl.api import Api, GLError
from ..gl.renderer import Data, Renderer, camera

UP = np.array([0.0, 0.0, 1.0])


class Viewport(QOpenGLWidget):
    picked = pyqtSignal(object, bool)        # object id or None, add to selection
    loaded = pyqtSignal()
    failed = pyqtSignal(str)
    streaming = pyqtSignal(float)
    moved = pyqtSignal(object)
    _read = pyqtSignal(int, object, str)
    _arena_read = pyqtSignal(str, object)

    def __init__(self, animate=True):
        super().__init__()
        self.setMinimumSize(200, 150)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.r = None
        self.target, self.yaw, self.pitch, self.dist, self.fov = np.zeros(3), -0.9, 0.35, 60.0, math.radians(80)
        self._press = self._last = None
        self._keys, self._tick = set(), time.perf_counter()
        self._pending, self._path = None, None
        self._turn, self._reading = 0, False         # number of the newest scene; whether it is still being read
        self._read.connect(self._have)
        self._busy, self.animate = False, animate
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._frame)
        self._timer.start(16)
        self._was, self._reuse = 1.0, False
        self._arena, self._arena_path, self._arena_new = None, "", None     # renderer and file of the arena behind an item
        self._arena_read.connect(self._have_arena)

    # -- loading -----------------------------------------------------------
    @property
    def loading(self) -> bool:
        return self._pending is not None or self._reading

    def open(self, path, limit=2048, keep_view=False, reuse=False):
        """``reuse``: a new version of the open scene; keep its textures and shaders."""
        self._keep, self._path, self._reuse = keep_view, path, reuse
        self._turn += 1
        self._reading = True
        threading.Thread(target=self._load, args=(self._turn, path, limit), daemon=True).start()

    def _load(self, turn, path, limit):
        """Runs on a thread of its own; the signal brings the result back to the interface."""
        try:
            data, error = Data(path, limit), ""
        except (OSError, ValueError, KeyError) as ex:
            data, error = None, f"{type(ex).__name__}: {ex}"
        try:
            self._read.emit(turn, data, error)
        except RuntimeError:
            pass                             # the window was closed

    def _have(self, turn, data, error):
        if turn != self._turn:
            return                           # another scene was chosen meanwhile
        self._reading = False
        if data is None:
            self.failed.emit(error)
            return
        self._pending = data
        self.update()

    def backdrop(self, path: str):
        """Show items in an extracted arena; an empty path goes back to the plain colour."""
        if path == self._arena_path:
            return
        self._arena_path, self._arena_new = path, None
        if self.r is not None:
            self.r.backdrop = None

        def read():
            try:
                d = Data(path, 1024)
            except (OSError, ValueError, KeyError):
                d = None
            try:
                self._arena_read.emit(path, d)
            except RuntimeError:
                pass
        if path:
            threading.Thread(target=read, daemon=True).start()
        elif self._arena is not None:
            self.makeCurrent()
            self._arena.clear()
            self.doneCurrent()
        self.update()

    def _have_arena(self, path, data):
        if path == self._arena_path and data is not None:
            self._arena_new = data
            self.update()

    # Where an item stands in the arena: the middle of the pitch, or in front of a goal.
    PLACES = {"boost": (0.0, 0.0, 0.45), "explosion": (0.0, 51.2, 2.4)}

    def _behind(self):
        """Load and place the arena around the item. The OpenGL context is current."""
        if self._arena_new is not None:
            if self._arena is None:
                self._arena = Renderer(Api(self.context()))
            d, self._arena_new = self._arena_new, None
            self._arena.load(d)
            self._arena_busy = True
        b = self._arena
        if b is None or b.data is None or self.r.data is None:
            return
        if self._arena_busy:
            self._arena_busy = b.step(0.02)
        b.animate, b.clock = self.animate, None
        kind = self.r.data.doc.get("kind")
        self.r.backdrop = (b, np.array(self.PLACES.get(kind, (0.0, 0.0, 0.0)))) if b.loaded >= 1 and self._arena_path else None

    _arena_busy = False

    def close_scene(self):
        self._pending = self._path = None
        self._turn, self._reading = self._turn + 1, False
        if self.r is not None and self.r.data is not None:
            self.makeCurrent()
            self.r.clear()
            self.doneCurrent()
            self.update()

    @property
    def data(self):
        return self.r.data if self.r else None

    # -- OpenGL ------------------------------------------------------------
    def initializeGL(self):
        try:
            self.r = Renderer(Api(self.context()))
        except (GLError, OSError) as ex:
            self.r = None
            self.failed.emit(f"The 3D preview needs OpenGL 4.3: {ex}")

    def cam(self):
        f = -np.array([math.cos(self.pitch) * math.cos(self.yaw), math.cos(self.pitch) * math.sin(self.yaw), math.sin(self.pitch)])
        w, h = max(1, self.width()), max(1, self.height())
        return camera(self.target - f * self.dist, f, UP, self.fov, w / h)

    def paintGL(self):
        if self.r is None:
            return
        if self._pending is not None:
            d, self._pending = self._pending, None
            old = self.r.data
            again = self._reuse and old is not None
            self.r.load(d, keep=again)
            if again:                    # swap in one go when it is quick
                self.r.step(0.35)
            if not (self._keep and old is not None):
                self.home()
            self._busy = True
            self.loaded.emit()
        if self._busy:
            self._busy = self.r.step(0.02)
            self.streaming.emit(self.r.loaded)
        self.r.animate = self.animate
        if self._arena_path:
            self._behind()
        s = self.devicePixelRatioF()
        self.r.render(self.cam(), max(1, round(self.width() * s)), max(1, round(self.height() * s)), self.defaultFramebufferObject())

    def _frame(self):
        now = time.perf_counter()
        dt, self._tick = min(now - self._tick, 0.1), now
        if self._keys:
            c = self.cam()
            v = np.zeros(3)
            for k, d in ((Qt.Key.Key_W, c["fwd"]), (Qt.Key.Key_S, -c["fwd"]), (Qt.Key.Key_D, c["right"]), (Qt.Key.Key_A, -c["right"]), (Qt.Key.Key_E, UP), (Qt.Key.Key_Q, -UP)):
                if k in self._keys:
                    v = v + d
            self.target = self.target + v * dt * (90 if Qt.Key.Key_Shift in self._keys else 28)
            self._changed()
        elif self.isVisible() and (self._busy or self._arena_busy or self._arena_new is not None or self._pending is not None or (self.animate and self.data is not None and now - self._was > 0.03)):
            self.update()
            self._was = now

    def _changed(self):
        self.update()
        self.moved.emit((self.target, self.yaw, self.pitch, self.dist))

    def set_view(self, v):
        self.target, self.yaw, self.pitch, self.dist = v
        self.update()

    # -- camera ------------------------------------------------------------
    def home(self):
        if self.data is None:
            return
        if self.data.doc.get("kind"):
            return self._home_item()
        self.fov = math.radians(80)
        lo, hi = self.r.scene_bounds
        c = (lo + hi) / 2
        # Stand in a corner of the pitch (at most 82 x 102 m), looking across it.
        x, y = min((hi - lo)[0] / 2, 41.0) * 0.8, min((hi - lo)[1] / 2, 51.0) * 0.88
        eye, self.target = np.array([c[0] + x, c[1] - y, 9.0]), np.array([c[0] - x * 0.15, c[1] + y * 0.2, 5.0])
        d = eye - self.target
        self.dist = float(np.linalg.norm(d))
        self.yaw, self.pitch = math.atan2(d[1], d[0]), math.asin(d[2] / self.dist)
        self._changed()

    def _home_item(self):
        """Look at a vehicle, boost, explosion or power from in front and above."""
        kind, self.fov = self.data.doc["kind"], math.radians(45)
        if kind == "boost":
            self.target, self.dist, self.yaw, self.pitch = np.array([-3.0, 0.0, 0.0]), 9.0, -1.35, 0.22
        elif kind == "explosion":
            self.target, self.dist, self.yaw, self.pitch = np.array([0.0, 0.0, 4.0]), 40.0, -1.57, 0.08
        else:
            b = [self.r.bounds[o["id"]] for o in self.data.doc["objects"] if not o["hidden"] and (kind not in ("car", "ball") or o["category"] in ("Body", "Ball"))]
            lo, hi = (np.min([x[0] for x in b], 0), np.max([x[1] for x in b], 0)) if b else (-np.ones(3), np.ones(3))
            self.target, self.dist = (lo + hi) / 2, max(2.2, float(np.linalg.norm(hi - lo)) * {"car": 1.75, "ball": 1.5}.get(kind, 1.25))
            self.yaw, self.pitch = (-0.62, 0.24) if kind == "car" else (-1.2, 0.25)
        self._changed()

    def frame(self, ids=None):
        if self.data is None:
            return
        ids = list(ids if ids is not None else self.r.selected)
        if not ids:
            return self.home()
        b = [self.r.bounds[i] for i in ids if i in self.r.bounds]
        if not b:
            return self.home()
        lo, hi = np.min([x[0] for x in b], 0), np.max([x[1] for x in b], 0)
        self.target = (lo + hi) / 2
        self.dist = max(0.3, float(np.linalg.norm(hi - lo)) * 0.75)
        self._changed()

    def mousePressEvent(self, e):
        self._press = self._last = e.position()
        self.setFocus()

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        d = e.position() - self._last
        if (e.position() - self._press).manhattanLength() < 4 and self._last == self._press:
            return
        self._last = e.position()
        b = e.buttons()
        pan = b & Qt.MouseButton.MiddleButton or (b & Qt.MouseButton.LeftButton and e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if pan:
            c = self.cam()
            k = 2 * math.tan(self.fov / 2) * self.dist / max(1, self.width())
            self.target = self.target - c["right"] * d.x() * k + c["up"] * d.y() * k
        else:
            c = self.cam()
            self.yaw -= d.x() * 0.006
            self.pitch = min(1.55, max(-1.55, self.pitch + d.y() * 0.006))
            if b & Qt.MouseButton.RightButton:       # look around: the eye stays where it is
                self.target = c["eye"] + self.cam()["fwd"] * self.dist
        self._changed()

    def mouseReleaseEvent(self, e):
        click = self._press is not None and (e.position() - self._press).manhattanLength() < 4 and self._last == self._press
        self._press = self._last = None
        if click and e.button() == Qt.MouseButton.LeftButton and self.data is not None:
            self.picked.emit(self.pick(e.position()), bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier))

    def pick(self, pos: QPointF):
        self.makeCurrent()
        s = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * s)), max(1, round(self.height() * s))
        r = self.r.pick(self.cam(), min(w - 1, max(0, int(pos.x() * s))), min(h - 1, max(0, int(pos.y() * s))), w, h)
        self.doneCurrent()
        return r

    def mouseDoubleClickEvent(self, e):
        self.frame()

    def wheelEvent(self, e):
        self.dist = min(5000.0, max(0.05, self.dist * 0.85 ** (e.angleDelta().y() / 120)))
        self._changed()

    def keyPressEvent(self, e):
        if e.isAutoRepeat():
            return
        k = e.key()
        if k in (Qt.Key.Key_W, Qt.Key.Key_A, Qt.Key.Key_S, Qt.Key.Key_D, Qt.Key.Key_Q, Qt.Key.Key_E, Qt.Key.Key_Shift) and not e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._keys.add(k)
        elif k == Qt.Key.Key_F:
            self.frame()
        elif k == Qt.Key.Key_Home:
            self.home()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self._keys.discard(e.key())

    def focusOutEvent(self, e):
        self._keys.clear()
        super().focusOutEvent(e)
