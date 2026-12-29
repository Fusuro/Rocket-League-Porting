"""Vertex data layout shared by the preview and the baker."""
from __future__ import annotations

import ctypes

import numpy as np

from .api import E

STRIDE = 19 * 4


def interleave(a: dict) -> np.ndarray:
    """position, normal, tangent, UV0-3 and vertex colour as floats and bytes."""
    n = len(a["co"])
    v = np.zeros((n, 19), np.float32)
    v[:, 0:3], v[:, 3:6], v[:, 6:10] = a["co"], a["no"], a["ta"]
    for k in range(4):
        v[:, 10 + 2 * k:12 + 2 * k] = a.get(f"uv{k}", 0)
    col = a["col"] if "col" in a and len(a["col"]) == n else np.full((n, 4), 255, np.uint8)
    v[:, 18] = np.ascontiguousarray(col, np.uint8).view(np.float32)[:, 0]
    return v


def attribute(g, loc, size, typ, norm, stride, offset, divisor=0):
    g.EnableVertexAttribArray(loc)
    g.VertexAttribPointer(loc, size, typ, norm, stride, ctypes.c_void_p(offset))
    if divisor:
        g.VertexAttribDivisor(loc, divisor)


def mesh_attributes(g):
    for loc, size, off in ((0, 3, 0), (1, 3, 12), (2, 4, 24), (3, 4, 40), (4, 4, 56)):
        attribute(g, loc, size, E["FLOAT"], 0, STRIDE, off)
    attribute(g, 5, 4, E["UBYTE"], 1, STRIDE, 72)


def instance_attributes(g):
    for k in range(6):
        attribute(g, 8 + k, 4, E["FLOAT"], 0, 96, 16 * k, 1)


def instance(matrix, st=(1, 1, 0, 0), s0=(0, 0, 0), s1=(0, 0, 0), light=0) -> list:
    return [*matrix[:12], *st, *s0[:3], 0.0, *s1[:3], float(light)]
