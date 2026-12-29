"""Draws an exported arena with the game's recovered materials and baked light."""
from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import effects, glsl, shared
from .api import E, GLError
from .mesh import attribute, instance, instance_attributes, interleave, mesh_attributes
from .textures import read_image, upload

CAPTURE_ONLY = "Reflection capture only"
SPEEDS = {"supersonic": 23.0, "boost": 23.0, "drive": 14.1}          # metres per second, the game's top speeds
_FLAT = glsl.CAMERA_VERTEX, """#version 430 core
uniform vec4 uColor; layout(location=0) out vec4 o; void main() { o = uColor; }"""
_ID = glsl.CAMERA_VERTEX, """#version 430 core
uniform uint uId; layout(location=0) out uint o; void main() { o = uId; }"""
_LOADING = glsl.CAMERA_VERTEX, """#version 430 core
in vec3 vNor; uniform vec4 uColor; layout(location=0, index=0) out vec4 o; layout(location=0, index=1) out vec4 k;
void main() { o = vec4(uColor.rgb * (0.55 + 0.45 * abs(normalize(vNor).z)), 1.0); k = vec4(0.0); }"""
_SCREEN = """#version 430 core
out vec2 uv; void main() { uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0); }"""
_GRID = """#version 430 core
uniform mat4 uVP; uniform vec3 uCam; out vec3 p;
void main() { vec2 c = vec2((gl_VertexID & 1) * 2 - 1, (gl_VertexID >> 1) * 2 - 1) * 200.0; p = vec3(uCam.xy + c, 0.0); gl_Position = uVP * vec4(p, 1.0); }""", """#version 430 core
in vec3 p; uniform vec3 uCam; uniform vec4 uColor; uniform float uShift, uCell; layout(location=0, index=0) out vec4 o; layout(location=0, index=1) out vec4 k;
float grid(vec2 q) { vec2 w = max(fwidth(q), 1e-5), d = abs(fract(q - 0.5) - 0.5) / w; return clamp(1.2 - min(d.x, d.y), 0.0, 1.0) / (1.0 + 6.0 * max(w.x, w.y)); }
void main() { vec2 q = (p.xy + vec2(uShift, 0.0)) / uCell; float a = max(grid(q) * 0.35, grid(q / 5.0) * 0.8) * exp(-length(p - uCam) / (uCell * 22.0)) * uColor.a;
  o = vec4(uColor.rgb * a, 1.0); k = vec4(vec3(1.0 - a), 1.0); }"""
_BRIGHT = """#version 430 core
in vec2 uv; out vec4 o; uniform sampler2D uT; uniform float uThreshold;
void main() { vec3 c = min(texture(uT, uv).rgb, 1e4); float l = dot(c, vec3(0.3, 0.59, 0.11)); o = vec4(c * max(l - uThreshold, 0.0) / max(l, 1e-4), 1.0); }"""
_BLUR = """#version 430 core
in vec2 uv; out vec4 o; uniform sampler2D uT; uniform vec2 uStep; uniform float uSigma;
void main() { vec3 s = vec3(0.0); float w = 0.0; int n = int(ceil(uSigma * 2.5));
  for (int i = -n; i <= n; i++) { float g = exp(-0.5 * float(i * i) / (uSigma * uSigma)); s += texture(uT, uv + uStep * float(i)).rgb * g; w += g; } o = vec4(s / w, 1.0); }"""
_GRADE = """#version 430 core
in vec2 uv; out vec4 o; uniform sampler2D uT, uB0, uB1, uB2; uniform vec3 uWeights, uTint, uShadows, uHigh, uMid, uColorize;
uniform float uScreen, uDesat, uToe, uExposure; uniform vec4 uCurve; uniform int uType, uPlain;
void main() {
  vec3 c = max(texture(uT, uv).rgb, 0.0) * uExposure;
  if (uPlain == 1) { c = min(c, 1.0); o = vec4(mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)), 1.0); return; }
  float l = dot(c, vec3(0.3, 0.59, 0.11));
  vec3 b = texture(uB0, uv).rgb * uWeights.x + texture(uB1, uv).rgb * uWeights.y + texture(uB2, uv).rgb * uWeights.z;
  c += b * uTint * min(exp2(-3.0 * l) * uScreen, 1.0);
  vec3 g;
  if (uType == 0) g = pow(c, vec3(1.0 / 2.2));
  else {
    g = c / (c + uCurve.x) * uCurve.y;
    if (uType == 2) g = mix(mix(pow(c * uCurve.w, vec3(1.0 / 2.2)), g, step(uCurve.z, c)), g, uToe);
  }
  g = clamp(g, 0.0, 1.0);
  g = pow(max(g - uShadows, 0.0) / max(uHigh, 1e-3), uMid);
  g = mix(g, vec3(dot(g, vec3(0.3, 0.59, 0.11))), uDesat) * uColorize;
  o = vec4(clamp(g, 0.0, 1.0), 1.0);
}"""


def _same(info: dict) -> tuple:
    """Textures with the same key look the same to the card."""
    return info.get("file"), bool(info.get("srgb")), tuple(info.get("address") or ()), bool(info.get("nearest")), bool(info.get("signed"))


class Data:
    """An exported arena in main memory. Safe to build on a worker thread."""

    def __init__(self, path: str, max_texture: int = 2048, progress=lambda f, m: None):
        self.path, self.dir, self.max_texture = path, os.path.dirname(os.path.abspath(path)), max_texture
        with open(path, encoding="utf-8") as f:
            self.doc = json.load(f)
        if self.doc.get("format") != 1:
            raise ValueError("This export was written by a different version. Extract the map again.")
        self.missing = sorted({t["file"] for t in self.doc["textures"].values() if t.get("file") and not os.path.exists(os.path.join(self.dir, t["file"]))})
        light = os.path.join(self.dir, "lighting", "vertex.npz")
        self.light = {}
        if os.path.exists(light):
            with np.load(light) as z:
                self.light = {k: z[k] for k in z.files}
        self.motion = {}
        moving = os.path.join(self.dir, "lighting", "motion.npz")
        if os.path.exists(moving):
            with np.load(moving) as z:
                self.motion = {k: z[k] for k in z.files}
        posed = {o["mesh"] for o in self.doc["objects"] if o.get("pose") or self.doc.get("car") and o.get("skinned")}
        self.meshes = {}
        items = list(self.doc["meshes"].items())

        def one(kv):
            with np.load(os.path.join(self.dir, kv[1]["file"])) as z:
                a = {k: z[k] for k in z.files}
            return kv[0], {"raw": a if kv[0] in posed else None, "v": interleave(a), "ix": a["ix"], "sec": a["sec"].tolist(), "lo": a["co"].min(0), "hi": a["co"].max(0)}
        with ThreadPoolExecutor(8) as ex:
            for i, (k, v) in enumerate(ex.map(one, items)):
                self.meshes[k] = v
                progress((i + 1) / max(1, len(items)), "Loading meshes")
        self.effects = effects.bake(self.doc, progress)


class Draw:
    __slots__ = ("obj", "slot", "first", "count", "vao", "base", "n", "mat", "center", "flip", "solid", "sort", "lm", "hidden", "capture", "radius", "show", "bounds")


class Renderer:
    MSAA = 4

    def __init__(self, gl):
        self.g = gl
        self.data, self.draws = None, []
        self.programs, self.textures = {}, {}
        self._jobs, self._ready = queue.Queue(), queue.Queue()
        self._generation = 0
        self.targets, self._size = {}, (0, 0)
        self.mode, self.wire, self.show_hidden, self.post = "final", False, False, True
        self.exposure = 1.0
        self.selected, self.isolate, self.hidden_ids, self.hidden_categories = set(), None, set(), set()
        self.errors: list = []
        self.t0 = time.time()
        self.animate, self.clock = True, None        # clock: fixed time in seconds, for scrubbing
        self.show_effects = True
        self._states, self._since = {"idle"}, {"idle": 0.0}      # what a vehicle is doing: idle, drive, boost, supersonic
        self.fx, self._moved, self._posed, self._still, self._where, self._t = [], [], [], 0.0, {}, 0.0
        self.backdrop, self._own = None, None        # arena an item is shown in: (its renderer, where the item stands)
        self.controls = {}                           # vehicle: steer, pitch, lean, height, suspension, roll
        self.rolling = True                          # turn the wheels while driving
        self._body = None
        self._captured = False
        g = gl
        self.flat, self.id, self.loading, self.grid = (g.program(*x) for x in (_FLAT, _ID, _LOADING, _GRID))
        self.stage, self.floor = (0.018, 0.021, 0.027), True     # surroundings of items: colour, grid on the ground
        self.bright, self.blur, self.grade = (g.program(_SCREEN, x) for x in (_BRIGHT, _BLUR, _GRADE))
        self.empty = g.gen("VertexArrays")
        self.grey = g.texture(np.array([[[90, 90, 90, 255]]], np.uint8), E["RGBA8"], E["RGBA"], E["UBYTE"], mip=False)
        self.black = g.texture(np.array([[[0, 0, 0, 255]]], np.uint8), E["RGBA8"], E["RGBA"], E["UBYTE"], mip=False)
        self._uniforms: dict = {}
        self._spare, self._sources = ({}, {}), {}       # kept between versions of one scene
        for _ in range(4):
            threading.Thread(target=self._decode, daemon=True).start()

    # -- loading -----------------------------------------------------------
    def _decode(self):
        while True:
            gen, data, key, info = self._jobs.get()
            if gen != self._generation:
                continue
            try:
                a = read_image(os.path.join(data.dir, info["file"]), 0 if info.get("class") == "LightMapTexture2D" else data.max_texture)
            except (OSError, ValueError) as ex:
                a = ex
            self._ready.put((gen, key, info, a))

    def clear(self, keep=False):
        """Forget the scene. With ``keep``, textures and shaders wait to be reused by the next one."""
        g = self.g
        self._behind(None)
        self._generation += 1
        spare = {}, {}
        if keep and self.data is not None:
            for k, t in self.textures.items():
                f = self.data.doc["textures"].get(k, {}).get("file")
                if f and t not in (self.grey, self.black):
                    spare[0][self.data.dir, *_same(self.data.doc["textures"][k])] = t
            spare[1].update(self._sources)
        self._drop_spare()
        self._spare, self._sources = spare, {}
        kept, running = set(spare[0].values()), {p for p, _ in spare[1].values()}
        for d in {d.vao for d in self.draws} | set(getattr(self, "_fx_vaos", ())):
            g.drop("VertexArrays", d)
        g.drop("Buffers", *getattr(self, "_buffers", ()))
        g.drop("Textures", *{t for t in self.textures.values() if t not in (self.grey, self.black) and t not in kept})
        for p in {p for p, _ in self.programs.values()} - running:
            if p:
                g.DeleteProgram(p)
        self.fx, self._moved, self._posed, self._fx_vaos, self._body = [], [], [], [], None
        self.programs, self.textures, self.draws, self.data, self._buffers, self._uniforms = {}, {}, [], None, [], {}
        self.selected, self.isolate, self.hidden_ids, self._captured = set(), None, set(), False
        self.errors = []

    def _drop_spare(self):
        """Delete what the new scene did not ask for."""
        textures, programs = self._spare
        self.g.drop("Textures", *set(textures.values()))
        for p in {p for p, _ in programs.values()}:
            if p:
                self.g.DeleteProgram(p)
        self._spare = {}, {}

    def load(self, data: Data, keep=False):
        """Upload geometry; textures and shaders follow over the next frames.
        ``keep`` reuses what the open scene already has, for small changes."""
        self.clear(keep)
        g, doc = self.g, data.doc
        self.data = data
        rows, self._buffers, vbo, ebo = [], [], {}, {}
        for k, m in data.meshes.items():
            vbo[k], ebo[k] = g.buffer(E["ARRAY"], m["v"]), g.buffer(E["ELEMENT"], m["ix"])
            self._buffers += [vbo[k], ebo[k]]
        for o in doc["objects"]:
            lm = o.get("lightmap")
            for k, mw in enumerate(o.get("instances") or [o["matrix"]]):
                if lm and lm["kind"] == "texture":
                    uv = doc["meshes"][o["mesh"]]["lightmap_uv"]
                    rows.append(instance(mw, (*lm["scale"], *(lm["biases"][k] if "biases" in lm else lm["bias"])), lm["s0"], lm["s1"], 2 + min(max(uv, 0), 3)))
                else:
                    rows.append(instance(mw, light=1 if lm else 0))
        self.instances = np.array(rows, np.float32).reshape(-1, 24)
        ib = self._ib = g.buffer(E["ARRAY"], self.instances if len(rows) else np.zeros((1, 24), np.float32), E["DYNAMIC"])
        self._buffers.append(ib)
        base, vaos = 0, {}
        self.bounds = {}
        for o in doc["objects"]:
            n = len(o.get("instances") or [0])
            m = data.meshes[o["mesh"]]
            lm = o.get("lightmap") or {}
            pose = o.get("pose") if (o.get("pose") or {}).get("key") in data.motion else None
            vk = (o["mesh"], lm.get("key") if lm.get("kind") == "vertex" else None, o.get("colors"), (pose["key"], pose["start"]) if pose else None)
            if vk not in vaos:
                vb = vbo[vk[0]]
                if pose:                                  # this pose gets vertices of its own
                    vb = g.buffer(E["ARRAY"], m["v"], E["DYNAMIC"])
                    self._buffers.append(vb)
                    self._posed.append([vb, m["v"].copy(), m["raw"], pose, -1])
                elif doc.get("car") and o["category"] == "Body" and o.get("skinned") and self._body is None:
                    vb = g.buffer(E["ARRAY"], m["v"], E["DYNAMIC"])
                    self._buffers.append(vb)
                    self._body = [vb, m["v"].copy(), m["raw"], np.array(o["matrix"], float).reshape(4, 4), doc["meshes"][o["mesh"]]["skeleton"], None]
                vaos[vk] = self._vao(vb, ebo[vk[0]], ib, m, lm if vk[1] is not None else None, vk[2])
            corners = np.array([[(m["lo"], m["hi"])[i >> k & 1][k] for k in range(3)] + [1.0] for i in range(8)], np.float32)
            mats = self.instances[base:base + n, :12].reshape(n, 3, 4)
            pts = np.einsum("nij,kj->nki", mats, corners).reshape(-1, 3)
            lo, hi = pts.min(0), pts.max(0)
            self.bounds[o["id"]] = lo, hi
            if o.get("mover") in doc.get("movers", {}):
                self._moved.append((o["mover"], base, n))
            elif doc.get("car") and o.get("attach"):
                self._moved.append((("bone", o["attach"]), base, n))
            flip = np.linalg.det(mats[0, :, :3]) < 0
            for first, count, slot in m["sec"]:
                if not count:
                    continue
                d = Draw()
                p = o["materials"][slot] if slot < len(o["materials"]) else None
                mat = doc["materials"].get(p)
                d.obj, d.slot, d.first, d.count, d.vao, d.base, d.n = o, slot, first * 12, count * 3, vaos[vk], base, n
                d.mat, d.center, d.flip, d.radius = p, (lo + hi) / 2, flip, float(np.linalg.norm(hi - lo)) / 2
                q = doc["meshes"][o["mesh"]]["bounds"]        # game space
                d.bounds = q[0], -q[1], q[2], q[6]
                d.solid = mat is None or mat["blend"] in glsl.OPAQUE
                d.sort, d.lm = o.get("sort", 0), (lm["average"], lm["directional"]) if lm.get("kind") == "texture" else None
                d.hidden, d.capture, d.show = o["hidden"], o["category"] == CAPTURE_ONLY, o.get("show")
                self.draws.append(d)
            base += n
        self.fx, self._fx_vaos = effects.upload(g, doc, data.effects, data.meshes, vbo, ebo, self._buffers)
        self.draws.sort(key=lambda d: (not d.solid, d.mat or "", d.lm or ()))
        self._shader_queue = [m for m in dict.fromkeys(d.mat for d in self.draws if not d.hidden) if m in doc["materials"]]
        self._shader_queue += [m for m in dict.fromkeys(d.mat for d in self.fx) if m not in set(self._shader_queue)]
        self._shader_queue += [m for m in dict.fromkeys(d.mat for d in self.draws) if m in doc["materials"] and m not in set(self._shader_queue)]
        self._total = len(self._shader_queue)
        used, shared_files = dict.fromkeys(t for d in self.draws if d.lm for t in d.lm), {}
        for m in self._shader_queue:
            used.update(dict.fromkeys([n[1] for n in doc["materials"][m].get("nodes", ()) if n[0] in ("tex", "cube")] + [s["key"] for s in doc["materials"][m].get("simple", {}).values() if isinstance(s, dict)]))
        self._pending = 0
        for k in used:
            info = doc["textures"].get(k, {})
            old = self._spare[0].pop((data.dir, *_same(info)), None)
            if old is not None:
                self.textures[k] = old
                shared_files[_same(info)] = old
            elif _same(info) in shared_files:
                self.textures[k] = shared_files[_same(info)]
            elif info.get("file"):
                self.textures[k] = self.grey if info["kind"] == "2d" and info.get("srgb") else self.black
                self._jobs.put((self._generation, data, k, info))
                self._pending += 1
            else:
                self.textures[k] = self.black
        self._total += self._pending
        self.fog = shared.fog(doc)
        sky, suns = shared.dynamic_lights(doc)
        self.sky = np.array([c for s in sky[:4] for c in s], np.float32).reshape(-1, 3)
        self.suns = np.array([c for s in suns[:4] for c in s], np.float32).reshape(-1, 3)
        self.team = np.array([doc["team_colors"][t][k][:3] for k in (0, 1) for t in (0, 1)], np.float32)
        self.pp = shared.settings(doc)
        self._own = None
        shown = [d for d in self.draws if not d.hidden]
        size = lambda b: float((b[1] - b[0]).max())
        every = [self.bounds[d.obj["id"]] for d in shown]
        # Pitch pieces only: some arenas file kilometres of ground under the field.
        core = [self.bounds[d.obj["id"]] for d in shown if d.obj["category"] in ("Field", "Goals")]
        core = [b for b in core if size(b) < 180 and np.abs(b[0] + b[1]).max() < 300] or [b for b in every if size(b) < 180] or every
        self.scene_bounds = (np.min([b[0] for b in core], 0), np.max([b[1] for b in core], 0)) if core else (np.zeros(3), np.ones(3))

    def _vao(self, vb, eb, ib, mesh, lm, colors):
        g = self.g
        v = g.gen("VertexArrays")
        g.BindVertexArray(v)
        g.BindBuffer(E["ARRAY"], vb)
        mesh_attributes(g)
        nv = len(mesh["v"])
        if colors is not None and len(self.data.light.get(f"c{colors}", ())) == nv:
            self._buffers.append(g.buffer(E["ARRAY"], self.data.light[f"c{colors}"]))
            attribute(g, 5, 4, E["UBYTE"], 1, 4, 0)
        if lm:
            for loc, k, s in ((6, "a", lm["s0"]), (7, "d", lm["s1"])):
                a = (self.data.light[f"{k}{lm['key']}"][:, :3] / 255.0) ** 2.2 * np.array(s[:3])
                self._buffers.append(g.buffer(E["ARRAY"], a.astype(np.float32)))
                attribute(g, loc, 3, E["FLOAT"], 0, 12, 0)
        g.BindBuffer(E["ARRAY"], ib)
        instance_attributes(g)
        g.BindBuffer(E["ELEMENT"], eb)
        g.BindVertexArray(0)
        return v

    def step(self, budget: float = 0.02) -> bool:
        """Upload finished textures and compile shaders for up to ``budget`` seconds.
        Returns True while there is more to do."""
        if self.data is None:
            return False
        t = time.perf_counter()
        while time.perf_counter() - t < budget:
            try:
                gen, key, info, a = self._ready.get_nowait()
            except queue.Empty:
                break
            if gen != self._generation:
                continue
            self._pending -= 1
            if isinstance(a, Exception):
                self.errors.append(f"Texture {info['name']}: {a}")
            else:
                self._behind(None)
                self.textures[key] = upload(self.g, a, info)
        while self._shader_queue and time.perf_counter() - t < budget:
            self._compile(self._shader_queue.pop(0))
        busy = bool(self._shader_queue or self._pending)
        if not busy and (self._spare[0] or self._spare[1]):
            self._drop_spare()
        if not busy and not self._captured:
            self._captured = True
            self._render_captures()
        return busy

    @property
    def loaded(self) -> float:
        if self.data is None or not self._total:
            return 1.0
        return 1 - (len(self._shader_queue) + self._pending) / self._total

    def _compile(self, path):
        mat = self.data.doc["materials"][path]
        try:
            vs, fs, units = glsl.program(mat)
            if (vs, fs) in self._sources:
                p = self._sources[vs, fs][0]
            elif (vs, fs) in self._spare[1]:
                p = self._spare[1].pop((vs, fs))[0]
            else:
                p = self.g.program(vs, fs)
            self._sources[vs, fs] = p, units
            self.programs[path] = p, units
        except (GLError, KeyError, IndexError) as ex:
            self.errors.append(f"Preview shader for {mat['name']}: {ex}")
            self.programs[path] = 0, []

    # -- time --------------------------------------------------------------
    @property
    def timeline(self):
        return self.data.doc.get("timeline") if self.data else None

    def now(self) -> float:
        """Seconds shown in the preview."""
        if self.clock is not None:
            return self.clock
        if self.animate:
            self._still = time.time() - self.t0
            if self.timeline:
                self._still %= self.timeline
        return self._still

    def restart(self):
        self.t0, self._still = time.time(), 0.0

    @property
    def states(self) -> set:
        return self._states

    @states.setter
    def states(self, new: set):
        t = time.time()
        self._since = {k: self._since.get(k, t) if k in self._states else t for k in new}
        self._states = set(new)

    @property
    def speed(self) -> float:
        return next((v for k, v in SPEEDS.items() if k in self._states), 0.0)

    def _held(self, state: str):
        """Seconds for which a state has been holding, None when it is not."""
        if not shared.motion.shown(state, self._states):
            return None
        if self.clock is not None:                  # a still picture shows the end of the movement
            return self.clock + 10.0
        since = [self._since[k] for k in state.replace("&", "|").split("|") if k in self._since]
        return time.time() - min(since) if since else 0.0

    def _animate(self, t: float):
        """Bring moving objects and skeletons to time ``t``."""
        g, data = self.g, self.data
        self._where = {k: shared.motion.mover(m, data.motion, t) for k, m in data.doc.get("movers", {}).items()}
        if self._body:
            self._pose_car(t)
        if self._moved:
            g.BindBuffer(E["ARRAY"], self._ib)
        for k, base, n in self._moved:
            if k not in self._where:
                continue
            a = self.instances[base:base + n].copy()
            a[:, :12] = np.einsum("ij,njk->nik", self._where[k], np.concatenate([a[:, :12].reshape(n, 3, 4), np.tile(np.float32([[[0, 0, 0, 1]]]), (n, 1, 1))], 1))[:, :3].reshape(n, 12)
            g.BufferSubData(E["ARRAY"], base * 96, a.nbytes, a.ctypes.data)
        for p in self._posed:
            vb, v, raw, pose, last = p
            keys = data.motion[pose["key"]]
            f = min(int(shared.motion.phase(pose, t) * pose["fps"] * 2) / 2, len(keys) - 1)      # half way between two keys is enough
            if f != last:
                i = int(f)
                v[:, 0:3], v[:, 3:6], v[:, 6:9] = shared.motion.skin(raw, keys[i] if f == i else (keys[i] + keys[i + 1]) / 2)
                g.BindBuffer(E["ARRAY"], vb)
                g.BufferSubData(E["ARRAY"], 0, v.nbytes, v.ctypes.data)
                p[4] = f

    def _pose_car(self, t: float):
        g, car = self.g, self.data.doc["car"]
        vb, v, raw, place, skeleton, last = self._body
        c = {**self.controls, "roll": dict(self.controls.get("roll") or {})}
        v0 = self.speed
        if self.rolling and v0:
            for w, d in car["wheels"].items():
                c["roll"][w] = c["roll"].get(w, 0.0) + (v0 * t / max(d["radius"], 0.02)) % (2 * math.pi)
        c["parts"], stamp = shared.motion.parts(car, self.data.motion, self._held)
        moves = shared.motion.car_pose(skeleton, car, place, c)
        self._where.update({("bone", k): m for k, m in moves.items()})
        same = repr({k: x for k, x in c.items() if k not in ("roll", "parts")} | {"stamp": stamp})
        if same != last:                          # wheels are objects of their own; the body only bends with the rest
            back = np.linalg.inv(place)
            v[:, 0:3], v[:, 3:6], v[:, 6:9] = shared.motion.skin(raw, np.stack([(back @ moves[b["name"]] @ place)[:3] for b in skeleton]))
            g.BindBuffer(E["ARRAY"], vb)
            g.BufferSubData(E["ARRAY"], 0, v.nbytes, v.ctypes.data)
            self._body[5] = same

    # -- drawing -----------------------------------------------------------
    def _u(self, p, name):
        k = p, name
        if k not in self._uniforms:
            self._uniforms[k] = self.g.GetUniformLocation(p, name.encode())
        return self._uniforms[k]

    def visible(self, d: Draw, capture=False) -> bool:
        i = d.obj["id"]
        if d.show and self.timeline and not d.show[0] <= self._t < d.show[1]:
            return False
        if not shared.motion.shown(d.obj.get("state", "idle"), self.states):
            return False
        if self.isolate is not None and not capture:
            return i in self.isolate
        if capture:
            return not d.hidden
        return i not in self.hidden_ids and d.obj["category"] not in self.hidden_categories and (self.show_hidden or not d.hidden) and not d.capture

    def _globals(self, p, cam):
        g, u = self.g, lambda n: self._u(p, n)
        g.UniformMatrix4fv(u("uVP"), 1, 1, cam["vp"].ctypes.data)
        g.Uniform3f(u("uCam"), *map(float, cam["eye"]))
        g.Uniform3f(u("uFwd"), *map(float, cam["fwd"]))
        g.Uniform3f(u("uRight"), *map(float, cam["right"])); g.Uniform3f(u("uUp"), *map(float, cam["up"]))
        g.Uniform1f(u("uTime"), cam["time"])
        g.Uniform1i(u("uMode"), glsl.MODES.get(self.mode if not cam.get("capture") else "final", 0))
        g.Uniform3fv(u("uTeam"), 4, self.team.ctypes.data)
        f = self.fog
        if f and self.isolate is None:
            g.Uniform4f(u("uFog0"), f["density"], f["falloff"], f["height"], f["start"])
            g.Uniform4f(u("uFog1"), f["min_factor"], f["power"], 1.0, 0.0)
            g.Uniform3f(u("uFogSun"), *f["sun"]); g.Uniform3f(u("uFogAway"), *f["away"]); g.Uniform3f(u("uFogToward"), *f["toward"])
        else:
            g.Uniform4f(u("uFog1"), 0.0, 1.0, 0.0, 0.0)
        g.Uniform1i(u("uSkyN"), len(self.sky) // 2); g.Uniform1i(u("uSunN"), len(self.suns) // 2)
        if len(self.sky):
            g.Uniform3fv(u("uSky"), len(self.sky), self.sky.ctypes.data)
        if len(self.suns):
            g.Uniform3fv(u("uSun"), len(self.suns), self.suns.ctypes.data)

    def _scene(self, cam, capture=False):
        g = self.g
        cam["capture"] = capture
        draws = [d for d in self.draws if self.visible(d, capture)]
        solid = [d for d in draws if d.solid]
        eye, fwd = cam["eye"], cam["fwd"]
        fx = [] if capture or self.isolate is not None or not self.show_effects or self.mode in ("light", "normal") else \
            [d for d in self.fx if d.effect.get("category") not in self.hidden_categories and shared.motion.shown(d.effect.get("state", "idle"), self.states)]
        solid += [d for d in fx if d.solid]
        glass = sorted([d for d in draws if not d.solid] + [d for d in fx if not d.solid], key=lambda d: (d.sort, -float((d.center - eye) @ fwd)))
        g.Enable(E["DEPTHTEST"]); g.DepthFunc(E["LEQUAL"]); g.Enable(E["CULL"]); g.CullFace(E["BACK"])
        g.DepthMask(1); g.Disable(E["BLEND"])
        state = {"p": None, "mat": None}
        for d in solid:
            self._draw(d, cam, state)
        g.Enable(E["BLEND"]); g.BlendFunc(E["ONE"], E["SRC1COLOR"]); g.DepthMask(0)
        if not capture and self.floor and self.data.doc.get("kind") and cam["eye"][2] > 0:
            self._floor(cam)
            state = {"p": None, "mat": None}
        for d in glass:
            self._draw(d, cam, state)
        g.DepthMask(1); g.Disable(E["BLEND"]); g.Disable(E["CULL"])

    def _floor(self, cam):
        """Reference grid; it passes by while the vehicle drives."""
        g, p, kind = self.g, self.grid, self.data.doc["kind"]
        v = self.speed
        cell = 0.5 if kind in ("car", "boost") else 2.0
        g.UseProgram(p)
        g.BindVertexArray(self.empty)
        g.UniformMatrix4fv(self._u(p, "uVP"), 1, 1, cam["vp"].ctypes.data)
        g.Uniform3f(self._u(p, "uCam"), *map(float, cam["eye"]))
        light = 0.0 if sum(self.stage) > 0.6 else 0.6
        g.Uniform4f(self._u(p, "uColor"), light, light, light, 0.5)
        g.Uniform1f(self._u(p, "uShift"), float((v * self._t) % (cell * 5)) if kind in ("car", "boost") else 0.0)
        g.Uniform1f(self._u(p, "uCell"), cell)
        g.Disable(E["CULL"])
        g.DrawArrays(E["TRIANGLES"] + 1, 0, 4)
        g.Enable(E["CULL"])

    def _draw(self, d, cam, state):
        g = self.g
        p, units = self.programs.get(d.mat, (0, []))
        mat = self.data.doc["materials"].get(d.mat)
        if not p:
            if not d.solid or isinstance(d, effects.FxDraw):
                return
            p, units = self.loading, []
        if state["p"] != p:
            g.UseProgram(p)
            state["p"] = p
            if state.setdefault("done", {}).get(p) is None:
                state["done"][p] = 1
                self._globals(p, cam)
                if p == self.loading:
                    c = (mat or {}).get("simple", {}).get("color", [0.2, 0.2, 0.2])
                    g.Uniform4f(self._u(p, "uColor"), *[min(x, 1.0) for x in c], 1.0)
                g.Uniform1i(self._u(p, "uLmA"), 14); g.Uniform1i(self._u(p, "uLmD"), 15)
                for i in range(len(units)):
                    g.Uniform1i(self._u(p, f"uT{i}"), i)
        if state.get("units") != units:          # materials can share a shader and differ in textures
            state["units"] = units
            for i, k in enumerate(units):
                g.ActiveTexture(E["TEX0"] + i); g.BindTexture(E["TEX2D"], self.textures.get(k, self.black))
        if d.lm and state.get("lm") != d.lm:
            state["lm"] = d.lm
            for i, k in enumerate(d.lm):
                g.ActiveTexture(E["TEX0"] + 14 + i); g.BindTexture(E["TEX2D"], self.textures.get(k, self.black))
        fx = isinstance(d, effects.FxDraw)
        two = mat is None or mat["two_sided"] or fx and d.bake["kind"] != "mesh"
        if state.get("two") != two:
            state["two"] = two
            (g.Disable if two else g.Enable)(E["CULL"])
        flip = False if fx else d.flip
        if state.get("flip") != flip:
            state["flip"] = flip
            g.FrontFace(E["CW"] if flip else E["CCW"])
        if state.get("vao") != d.vao:
            state["vao"] = d.vao
            g.BindVertexArray(d.vao)
        if fx:
            k = d.mover or ("bone", d.effect.get("attach"))
            x = self._where[k] @ d.matrix if k in self._where else d.matrix
            x = np.ascontiguousarray(x, np.float32)
            g.UniformMatrix4fv(self._u(p, "uXf"), 1, 1, x.ctypes.data)
            if d.bake["kind"] == "trail":
                g.Uniform3f(self._u(p, "uTrailUp"), *((0.0, 0.0, 1.0) if d.bake["spec"]["type"].get("up") in ("world", "side") else (0.0, 0.0, 0.0)))
            return effects.draw(g, d, self._t, self.timeline)
        u = self._u(p, "uBounds")
        if u >= 0:
            g.Uniform4f(u, *d.bounds)
        g.DrawElementsInstancedBaseInstance(E["TRIANGLES"], d.count, E["UINT"], ctypes.c_void_p(d.first), d.n, d.base)

    def _make_targets(self, w, h):
        if self._size == (w, h):
            return
        g = self.g
        self._drop_targets()
        t = self.targets
        t["ms"], t["msc"], t["msd"] = g.gen("Framebuffers"), g.gen("Renderbuffers"), g.gen("Renderbuffers")
        g.BindFramebuffer(E["FB"], t["ms"])
        for rb, fmt, att in ((t["msc"], E["RGBA16F"], E["COLOR0"]), (t["msd"], E["DEPTH32F"], E["DEPTHATT"])):
            g.BindRenderbuffer(E["RB"], rb)
            g.RenderbufferStorageMultisample(E["RB"], self.MSAA, fmt, w, h)
            g.FramebufferRenderbuffer(E["FB"], att, E["RB"], rb)
        if g.CheckFramebufferStatus(E["FB"]) != E["OK"]:
            raise GLError("the preview image could not be created")
        qw, qh = max(1, w // 4), max(1, h // 4)
        for name, size in (("hdr", (w, h)), *((f"q{i}", (qw, qh)) for i in range(5))):
            t[name + "_t"] = g.texture(None, E["RGBA16F"], E["RGBA"], E["FLOAT"], size, mip=False, wrap=("clamp", "clamp"))
            t[name] = g.gen("Framebuffers")
            g.BindFramebuffer(E["FB"], t[name])
            g.FramebufferTexture2D(E["FB"], E["COLOR0"], E["TEX2D"], t[name + "_t"], 0)
        self._size = w, h

    def before_grade(self, rgb) -> tuple:
        """Scene colour that the image pass turns into this screen colour."""
        kind = {"Tonemapper_Off": 0, "Tonemapper_Customizable": 2}.get(self.pp["type"], 1) if self.data else 0
        if not kind:
            return tuple(x ** 2.2 for x in rgb)
        a, b = shared.curve(self.pp["scale"], self.pp["range"])[:2]
        return tuple(min(a * g / max(b - g, 1e-3), 50.0) for g in rgb)

    def _drop_targets(self):
        g, t = self.g, self.targets
        for k, v in t.items():
            g.drop("Textures" if k.endswith("_t") else "Renderbuffers" if k in ("msc", "msd") else "Framebuffers", v)
        self.targets, self._size = {}, (0, 0)

    def render(self, cam: dict, w: int, h: int, target: int):
        """``cam``: eye, fwd, vp (row-major 4x4). Draws into framebuffer ``target``."""
        g = self.g
        self._make_targets(w, h)
        self._t = self.now()
        cam = {**cam, "time": self._t}
        if self.data is not None:
            self._animate(self._t)
        cam["vp"] = np.ascontiguousarray(cam["vp"], np.float32)
        t = self.targets
        g.BindFramebuffer(E["FB"], t["ms"]); g.Viewport(0, 0, w, h); g.Enable(E["MSAA"])
        plain = self.mode != "final" or self.isolate is not None
        behind = self.backdrop if self.data is not None and self.backdrop and self.backdrop[0].data is not None and not plain and self.mode == "final" else None
        self._behind(behind[0] if behind else None)
        bg = (0.018, 0.021, 0.027) if plain or self.data is None else (0.0, 0.0, 0.0)
        if self.data is not None and self.data.doc.get("kind"):
            bg = self.stage if not behind else (0.0, 0.0, 0.0)
        g.ClearColor(*bg, 1.0); g.DepthMask(1); g.Clear(E["COLORBIT"] | E["DEPTHBIT"])
        if self.data is not None:
            if self.mode == "wire":
                self._wire(cam, [d for d in self.draws if self.visible(d)], (0.42, 0.5, 0.62, 1))
            else:
                if behind:                           # the arena around the item, in the same picture and depth
                    b, at = behind
                    move = np.eye(4)
                    move[:3, 3] = -np.asarray(at, float)
                    b._t = b.now()
                    b._animate(b._t)
                    b._scene({**cam, "eye": cam["eye"] + at, "vp": np.ascontiguousarray(cam["vp"] @ move, np.float32), "time": b._t})
                self._scene(cam)
                if self.wire:
                    self._wire(cam, [d for d in self.draws if self.visible(d)], (0.0, 0.0, 0.0, 1))
            if self.selected:
                self._wire(cam, [d for d in self.draws if d.obj["id"] in self.selected and self.visible(d)], (4.0, 1.3, 0.12, 1))
        g.BindFramebuffer(E["READFB"], t["ms"]); g.BindFramebuffer(E["DRAWFB"], t["hdr"])
        g.BlitFramebuffer(0, 0, w, h, 0, 0, w, h, E["COLORBIT"], E["NEAREST"])
        self._finish(w, h, target, plain or not self.post or self.data is None)

    def _behind(self, b):
        """Take over light, reflections and image pass of the arena the item is shown in, or give them back."""
        if self.data is None or b is None and self._own is None:
            return
        if self._own is None:
            self._own = self.sky, self.suns, self.pp, {k: self.textures.get(k) for k, i in self.data.doc["textures"].items() if i["kind"] == "capture"}
        self.sky, self.suns, self.pp = self._own[:3] if b is None else (b.sky, b.suns, b.pp)
        for k, own in self._own[3].items():
            if own is not None:
                self.textures[k] = b.textures.get(k, own) if b is not None else own
        if b is None:
            self._own = None

    def _wire(self, cam, draws, color):
        g = self.g
        g.UseProgram(self.flat)
        g.UniformMatrix4fv(self._u(self.flat, "uVP"), 1, 1, cam["vp"].ctypes.data)
        g.Uniform4f(self._u(self.flat, "uColor"), *color)
        g.Enable(E["DEPTHTEST"]); g.DepthFunc(E["LEQUAL"]); g.Disable(E["CULL"]); g.PolygonMode(E["FRONTBACK"], E["LINE"]); g.Enable(E["OFFLINE"]); g.PolygonOffset(-1.0, -2.0); g.LineWidth(1.0)
        for d in draws:
            g.BindVertexArray(d.vao)
            g.DrawElementsInstancedBaseInstance(E["TRIANGLES"], d.count, E["UINT"], ctypes.c_void_p(d.first), d.n, d.base)
        g.PolygonMode(E["FRONTBACK"], E["FILL"]); g.Disable(E["OFFLINE"])

    def _screen(self, fb, w, h, p, *textures):
        g = self.g
        g.BindFramebuffer(E["FB"], fb); g.Viewport(0, 0, w, h); g.UseProgram(p)
        for i, t in enumerate(textures):
            g.ActiveTexture(E["TEX0"] + i); g.BindTexture(E["TEX2D"], t)

    def _finish(self, w, h, target, plain):
        g, t = self.g, self.targets
        for s in ("DEPTHTEST", "BLEND", "CULL"):
            g.Disable(E[s])
        g.BindVertexArray(self.empty)
        qw, qh = max(1, w // 4), max(1, h // 4)
        weights = [0.0, 0.0, 0.0]
        if not plain and self.pp["bloom"] > 0:
            c = self.pp
            self._screen(t["q0"], qw, qh, self.bright, t["hdr_t"])
            g.Uniform1f(self._u(self.bright, "uThreshold"), c["threshold"]); g.DrawArrays(E["TRIANGLES"], 0, 3)
            for i in range(3):
                if c["weights"][i] <= 0:
                    continue
                weights[i] = c["weights"][i]
                sigma = max(0.6, c["kernel"] * c["sizes"][i] * h / 720.0 / 4 / 2.5)      # the blur radius covers 2.5 sigma
                for src, dst, sx, sy in ((t["q0_t"], t["q4"], 1 / qw, 0), (t["q4_t"], t[f"q{i + 1}"], 0, 1 / qh)):
                    self._screen(dst, qw, qh, self.blur, src)
                    g.Uniform2f(self._u(self.blur, "uStep"), sx, sy); g.Uniform1f(self._u(self.blur, "uSigma"), sigma)
                    g.DrawArrays(E["TRIANGLES"], 0, 3)
        p = self.grade
        self._screen(target, w, h, p, t["hdr_t"], t["q1_t"], t["q2_t"], t["q3_t"])
        u = lambda n: self._u(p, n)
        for i, n in enumerate(("uT", "uB0", "uB1", "uB2")):
            g.Uniform1i(u(n), i)
        g.Uniform1i(u("uPlain"), int(plain)); g.Uniform1f(u("uExposure"), self.exposure)
        if not plain:
            c = self.pp
            g.Uniform3f(u("uWeights"), *weights)
            g.Uniform3f(u("uTint"), *((x / 255.0) ** 2.2 * c["bloom"] for x in c["tint"][:3]))
            for n, k in (("uShadows", "shadows"), ("uHigh", "highlights"), ("uMid", "midtones"), ("uColorize", "colorize")):
                g.Uniform3f(u(n), *c[k][:3])
            g.Uniform1f(u("uScreen"), c["screen"]); g.Uniform1f(u("uDesat"), c["desaturation"]); g.Uniform1f(u("uToe"), c["toe"])
            g.Uniform1i(u("uType"), {"Tonemapper_Off": 0, "Tonemapper_Customizable": 2}.get(c["type"], 1))
            g.Uniform4f(u("uCurve"), *shared.curve(c["scale"], c["range"]))
        g.DrawArrays(E["TRIANGLES"], 0, 3)

    # -- picking -----------------------------------------------------------
    def pick(self, cam, x: int, y: int, w: int, h: int):
        """Object id under a pixel (origin top left), solid surfaces first."""
        if self.data is None:
            return None
        g = self.g
        fb, rb, db = g.gen("Framebuffers"), g.gen("Renderbuffers"), g.gen("Renderbuffers")
        g.BindFramebuffer(E["FB"], fb)
        for r, fmt, att in ((rb, E["R32UI"], E["COLOR0"]), (db, E["DEPTH32F"], E["DEPTHATT"])):
            g.BindRenderbuffer(E["RB"], r)
            g.RenderbufferStorageMultisample(E["RB"], 0, fmt, w, h)
            g.FramebufferRenderbuffer(E["FB"], att, E["RB"], r)
        g.Viewport(0, 0, w, h)
        g.UseProgram(self.id)
        vp = np.ascontiguousarray(cam["vp"], np.float32)
        g.UniformMatrix4fv(self._u(self.id, "uVP"), 1, 1, vp.ctypes.data)
        g.Disable(E["BLEND"]); g.Enable(E["DEPTHTEST"]); g.DepthFunc(E["LEQUAL"]); g.DepthMask(1); g.Enable(E["SCISSOR"]); g.Scissor(x, h - 1 - y, 1, 1)
        hit = None
        for solid in (True, False):
            g.ClearColor(0, 0, 0, 0); g.Clear(E["COLORBIT"] | E["DEPTHBIT"])
            for d in self.draws:
                if d.solid != solid or not self.visible(d):
                    continue
                m = self.data.doc["materials"].get(d.mat)
                (g.Disable if m is None or m["two_sided"] else g.Enable)(E["CULL"])
                g.FrontFace(E["CW"] if d.flip else E["CCW"])
                g_id = d.obj["id"] + 1
                self._uint(self.id, "uId", g_id)
                g.BindVertexArray(d.vao)
                g.DrawElementsInstancedBaseInstance(E["TRIANGLES"], d.count, E["UINT"], ctypes.c_void_p(d.first), d.n, d.base)
            v = int(g.read(x, h - 1 - y, 1, 1, E["REDINT"], E["UINT"], 1)[0, 0, 0])
            if v:
                hit = v - 1
                break
        g.Disable(E["SCISSOR"]); g.Disable(E["CULL"])
        g.drop("Framebuffers", fb); g.drop("Renderbuffers", rb, db)
        return hit

    def _uint(self, p, name, v):
        self.g.Uniform1ui(self._u(p, name), v)

    # -- reflections -------------------------------------------------------
    def _render_captures(self):
        """The cube maps the game films at run time, from the same places."""
        caps = [c for c in self.data.doc["captures"] if c.get("target") in self.textures]
        if not caps:
            return
        g = self.g
        n = 256
        tex = g.texture(None, E["RGBA16F"], E["RGBA"], E["FLOAT"], (n, n), mip=False)
        fb, db = g.gen("Framebuffers"), g.gen("Renderbuffers")
        g.BindFramebuffer(E["FB"], fb)
        g.FramebufferTexture2D(E["FB"], E["COLOR0"], E["TEX2D"], tex, 0)
        g.BindRenderbuffer(E["RB"], db)
        g.RenderbufferStorageMultisample(E["RB"], 0, E["DEPTH32F"], n, n)
        g.FramebufferRenderbuffer(E["FB"], E["DEPTHATT"], E["RB"], db)
        # +X -X +Y -Y +Z -Z in Unreal axes: forward and image-up vectors, exported space (Y mirrored)
        views = [((1, 0, 0), (0, 1, 0)), ((-1, 0, 0), (0, 1, 0)), ((0, -1, 0), (0, 0, -1)), ((0, 1, 0), (0, 0, 1)), ((0, 0, 1), (0, 1, 0)), ((0, 0, -1), (0, 1, 0))]
        for c in caps:
            eye = np.array(c["location"], float)
            faces = []
            for f, up in views:
                f, up = np.array(f, float), np.array(up, float)
                cam = camera(eye, f, up, math.pi / 2, 1.0, max(c["near"] / 100, 0.05))
                cam["time"], cam["vp"] = 0.0, np.ascontiguousarray(cam["vp"], np.float32)
                g.BindFramebuffer(E["FB"], fb); g.Viewport(0, 0, n, n)
                g.ClearColor(0, 0, 0, 1); g.DepthMask(1); g.Clear(E["COLORBIT"] | E["DEPTHBIT"])
                self._scene(cam, True)
                a = np.nan_to_num(g.read(0, 0, n, n))[::-1, :, :3]
                faces.append(a)
            pan = np.clip(faces_to_pano(faces, views, 512), 0, 1)
            if c["blur"]:
                pan = np.clip(shared.blur_panorama(pan, c["blur"] / 1280 / 2 * math.pi / 2), 0, 1)
            v = np.where(pan <= 0.0031308, pan * 12.92, 1.055 * np.maximum(pan, 1e-9) ** (1 / 2.4) - 0.055)
            img = np.dstack([np.clip(v * 255 + 0.5, 0, 255).astype(np.uint8), np.full(pan.shape[:2], 255, np.uint8)])
            self.textures[c["target"]] = upload(g, img, {"kind": "capture"})
        g.drop("Framebuffers", fb); g.drop("Renderbuffers", db); g.drop("Textures", tex)


def faces_to_pano(faces, views, width):
    """Equirectangular image in Blender's convention from six square views."""
    h = width // 2
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(width) + 0.5) / width, indexing="ij")
    phi, th = (u - 0.5) * 2 * np.pi, (0.5 - v) * np.pi
    d = np.stack([-np.cos(th) * np.cos(phi), np.cos(th) * np.sin(phi), np.sin(th)], -1)
    out, best = np.zeros((h, width, 3), np.float32), np.full((h, width), -1.0)
    n = faces[0].shape[0]
    for a, (f, up) in zip(faces, views):
        f, up = np.array(f, float), np.array(up, float)
        right = np.cross(f, up)
        z = d @ f
        m = z > np.maximum(best, 0.5)
        best = np.where(z > best, z, best)
        x, y = (d @ right)[m] / z[m], (d @ up)[m] / z[m]
        out[m] = a[np.clip(((0.5 - y / 2) * n).astype(int), 0, n - 1), np.clip(((x / 2 + 0.5) * n).astype(int), 0, n - 1)]
    return out


def camera(eye, fwd, up, fov, aspect, near=0.2) -> dict:
    """``fov`` is horizontal. Returns row-major matrices for the renderer."""
    f = fwd / np.linalg.norm(fwd)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = r, u, -f
    view[:3, 3] = -view[:3, :3] @ eye
    t = 1 / math.tan(fov / 2)
    proj = np.zeros((4, 4))
    proj[0, 0], proj[1, 1] = t, t * aspect
    proj[2, 2], proj[2, 3], proj[3, 2] = -1, -2 * near, -1        # no far end: some skies are 240 km across
    return {"eye": np.asarray(eye, float), "fwd": f, "right": r, "up": u, "vp": proj @ view, "fov": fov}
