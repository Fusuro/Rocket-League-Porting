"""Particle systems in the preview: baked once, then drawn frame by frame."""
from __future__ import annotations

import ctypes
import hashlib
import json

import numpy as np

from . import glsl
from .api import E
from .mesh import attribute, instance_attributes, mesh_attributes
from .shared import cascade

MAX_LIFE = 1e9


_kept: dict = {}


def bake(doc: dict, progress=lambda f, m: None) -> list:
    """Simulate every effect of an export. Runs on a worker thread. The last few
    results are kept: most changes to a vehicle leave its effects alone."""
    if not doc.get("effects"):
        return []
    key = hashlib.sha1(json.dumps([doc["systems"], doc["effects"], doc.get("timeline")], sort_keys=True).encode()).hexdigest() if doc.get("kind") else None
    if key in _kept:
        return _kept[key]
    out = _bake(doc, progress)
    if key:
        _kept[key] = out
        while len(_kept) > 6:
            _kept.pop(next(iter(_kept)))
    return out


def _bake(doc: dict, progress) -> list:
    out = []
    for emitters, frames, places in cascade.ambient(doc, log=lambda f: progress(f, "Preparing effects")):
        for order, b in enumerate(emitters):
            n = len(b["f"])
            if not n:
                continue
            o = np.argsort(b["f"], kind="stable")
            b = {k: v[o] if isinstance(v, np.ndarray) else v for k, v in b.items()}
            r = {"kind": b["kind"], "spec": b["spec"], "frames": frames, "places": places, "order": order, "name": b["name"]}
            starts = np.searchsorted(b["f"], np.arange(frames + 1))
            if b["kind"] == "sprite":
                r["rows"] = np.column_stack([b["pos"], b["rot"], b["size"], b["cam"], b["face"], b["rect"], b["col"], b["dyn"], b["a1"], b["a2"]]).astype(np.float32)
                r["starts"], pad = starts, float(b["size"].max(initial=0)) / 2
            elif b["kind"] == "mesh":
                m = np.einsum("nij,nj->nij", b["axes"], b["scale"])
                rows = np.zeros((n, 24), np.float32)
                rows[:, :12] = np.concatenate([m, b["pos"][:, :, None]], 2).reshape(n, 12)
                rows[:, 12:16], rows[:, 16:20], rows[:, 21] = b["col"], b["dyn"], b["cam"]
                rows[:, 20] = b["face"]
                rows[:, 22], rows[:, 23] = np.arctan2(b["a1"][:, 1], b["a1"][:, 0]), np.arcsin(np.clip(b["a1"][:, 2], -1, 1))
                r["rows"], r["starts"], pad = rows, starts, 0.0
            else:
                r.update(_strips(b, frames))
                pad = float(b["width"].max(initial=0)) / 2
            live = b["pos"][np.linalg.norm(b["pos"], axis=1) < 1e5]
            if not len(live):
                continue
            r["lo"], r["hi"] = live.min(0) - pad, live.max(0) + pad
            out.append(r)
    return out


def _strips(b: dict, frames: int) -> dict:
    """Two vertices per ribbon point and sheet, with triangles grouped by frame."""
    n, sheets = len(b["f"]), max(int(b["spec"]["type"].get("sheets", 1)), 1)
    one = np.column_stack([b["pos"], b["width"] * 0.5, b["tan"], np.zeros(n), b["u"][:, 0], np.zeros(n), b["u"][:, 1], np.zeros(n), b["col"], b["dyn"]]).astype(np.float32)
    v = np.repeat(one, 2, 0)
    v[1::2, 3] *= -1
    v[1::2, 9] = v[1::2, 11] = 1.0
    seg = np.flatnonzero((b["f"][1:] == b["f"][:-1]) & (b["strip"][1:] == b["strip"][:-1]))
    vs, ix = [], []
    for s in range(sheets):
        w = v.copy()
        w[:, 7] = np.pi * s / sheets
        vs.append(w)
        a = seg * 2 + s * len(v)
        ix.append(np.stack([a, a + 2, a + 1, a + 1, a + 2, a + 3], 1))
    f = np.tile(b["f"][seg], sheets)
    tri = np.concatenate(ix)[np.argsort(f, kind="stable")]
    return {"rows": np.concatenate(vs), "ix": tri.astype(np.uint32), "starts": np.searchsorted(np.sort(f), np.arange(frames + 1)) * 6}


class FxDraw:
    lm = None
    __slots__ = ("bake", "effect", "matrix", "mat", "vao", "first", "count", "solid", "sort", "center", "shift", "mover")

    def range(self, t: float, timeline) -> tuple:
        n = self.bake["frames"]
        f = int(t * cascade.RATE)
        f = min(f, n - 1) if timeline else (f + self.shift) % n
        a, b = self.bake["starts"][f], self.bake["starts"][f + 1]
        return int(a), int(b - a)


def upload(g, doc: dict, bakes: list, meshes: dict, vbo: dict, ebo: dict, buffers: list) -> tuple[list, list]:
    """Create the buffers. Returns (draws, vertex arrays)."""
    draws, vaos = [], []
    quad, box = None, {}
    for b in bakes:                              # a system is sorted as a whole; inside it the order of the emitters counts
        lo, hi = box.get(id(b["places"]), (b["lo"], b["hi"]))
        box[id(b["places"])] = np.minimum(lo, b["lo"]), np.maximum(hi, b["hi"])
    for b in bakes:
        ib = g.buffer(E["ARRAY"], b["rows"])
        buffers.append(ib)
        parts = []
        mats = b["spec"].get("materials") or [None]
        if b["kind"] == "mesh":
            k = b["spec"]["type"]["mesh"]
            if k not in meshes:
                continue
            v = _vao(g, lambda: (g.BindBuffer(E["ARRAY"], vbo[k]), mesh_attributes(g), g.BindBuffer(E["ARRAY"], ib), instance_attributes(g), g.BindBuffer(E["ELEMENT"], ebo[k])))
            parts = [(v, mats[min(slot, len(mats) - 1)] if len(mats) else None, first * 12, count * 3) for first, count, slot in meshes[k]["sec"] if count]
        elif b["kind"] == "sprite":
            if quad is None:
                quad = g.buffer(E["ELEMENT"], np.array([0, 2, 1, 0, 3, 2], np.uint32))
                buffers.append(quad)

            def make():
                g.BindBuffer(E["ARRAY"], ib)
                for loc, size, off in ((0, 4, 0), (1, 4, 4), (2, 4, 8), (3, 4, 12), (4, 4, 16), (5, 3, 20), (6, 3, 23)):
                    attribute(g, loc, size, E["FLOAT"], 0, 26 * 4, off * 4, 1)
                g.BindBuffer(E["ELEMENT"], quad)
            parts = [(_vao(g, make), mats[0], 0, 6)]
        else:
            eb = g.buffer(E["ELEMENT"], b["ix"])
            buffers.append(eb)

            def make():
                g.BindBuffer(E["ARRAY"], ib)
                for loc in range(5):
                    attribute(g, loc, 4, E["FLOAT"], 0, 20 * 4, loc * 16)
                g.BindBuffer(E["ELEMENT"], eb)
            parts = [(_vao(g, make), mats[0], 0, 0)]
        vaos += {p[0] for p in parts}
        for i, (e, x) in enumerate(b["places"]):
            for v, mat, first, count in parts:
                m = doc["materials"].get(mat)
                if m is None:
                    continue
                d = FxDraw()
                d.bake, d.effect, d.matrix, d.mat, d.vao, d.first, d.count = b, e, x, mat, v, first, count
                d.solid, d.sort, d.mover = m["blend"] in glsl.OPAQUE, e.get("sort", 0), e.get("mover")
                d.center, d.shift = (np.append(sum(box[id(b["places"])]) / 2, 1) @ x.T)[:3], (i * 97) % b["frames"]
                draws.append(d)
    return draws, vaos


def _vao(g, bind) -> int:
    v = g.gen("VertexArrays")
    g.BindVertexArray(v)
    bind()
    g.BindVertexArray(0)
    return v


def draw(g, d: FxDraw, t: float, timeline) -> None:
    a, n = d.range(t, timeline)
    if n <= 0:
        return
    if d.bake["kind"] == "trail":
        g.DrawElementsInstancedBaseInstance(E["TRIANGLES"], n, E["UINT"], ctypes.c_void_p(a * 4), 1, 0)
    else:
        g.DrawElementsInstancedBaseInstance(E["TRIANGLES"], d.count, E["UINT"], ctypes.c_void_p(d.first), n, a)
