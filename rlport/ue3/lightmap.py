"""Baked lighting references stored in StaticMeshComponent LOD data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.reader import ParseError, Reader


@dataclass
class LightMap2D:
    average: int              # object ref: normalized average colour
    average_scale: tuple
    directional: int          # object ref: directional max component
    directional_scale: tuple
    coord_scale: tuple
    coord_bias: tuple


@dataclass
class LightMap1D:
    """Per-vertex lightmap: two quantized colour coefficients per vertex."""
    average: np.ndarray       # (n,3) uint8
    directional: np.ndarray
    average_scale: tuple
    directional_scale: tuple


def read_component_lighting(r: Reader):
    """Return per-LOD lightmaps and per-LOD instance vertex colours."""
    out, colors = [], []
    for _ in range(r.count(8)):
        r.skip(4 * r.count(4096))   # shadow maps
        r.skip(4 * r.count(4096))   # shadow vertex buffers
        kind = r.i32()
        lm = None
        if kind == 1:
            r.skip(16 * r.count(65536))
            r.skip(4)               # owner
            lm = _read_1d(r)
        elif kind == 2:
            r.skip(16 * r.count(65536))
            t0, s0 = r.i32(), r.floats(3)
            t1, s1 = r.i32(), r.floats(3)
            r.skip(16)              # simple lightmap (mobile), always empty on PC
            lm = LightMap2D(t0, s0, t1, s1, r.floats(2), r.floats(2))
        elif kind:
            raise ParseError(f"lightmap type {kind}")
        out.append(lm)
        colors.append(_color_buffer(r) if r.u8() else None)
        r.skip(r.count() * 20)      # painted vertices (editor data)
    return out, colors


def _color_buffer(r: Reader):
    r.i32()
    if not r.i32():
        return None
    size, n = r.i32(), r.count()
    a = r.array("u1", size * n)
    return a.reshape(n, 4)[:, [2, 1, 0, 3]].copy() if size == 4 else None


def _read_1d(r: Reader):
    from .bulk import read_bulk
    b = read_bulk(r)
    s = [r.floats(3) for _ in range(3)]
    read_bulk(r)                    # simple (mobile) samples, empty on PC
    if not b.inline:
        return None
    a = np.frombuffer(b.inline, np.uint8)
    n = b.count
    if n == 0 or len(a) % n or len(a) // n < 8:
        return None
    a = a.reshape(n, -1)
    return LightMap1D(a[:, [2, 1, 0]].copy(), a[:, [6, 5, 4]].copy(), s[0], s[1])
