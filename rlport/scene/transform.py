"""Unreal transforms (row vectors, left-handed, centimetres) and conversion to
Blender space (column vectors, right-handed, metres) by mirroring Y."""
from __future__ import annotations

import math

import numpy as np

UNIT = 0.01
FLIP = np.diag([1.0, -1.0, 1.0, 1.0])


def rotation(rot) -> np.ndarray:
    p, y, r = (a * math.pi / 32768.0 for a in rot)
    sp, cp, sy, cy, sr, cr = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    m = np.eye(4)
    m[0, :3] = cp * cy, cp * sy, sp
    m[1, :3] = sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp
    m[2, :3] = -(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp
    return m


def compose(loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0, scale3=(1, 1, 1), pivot=(0, 0, 0)) -> np.ndarray:
    s = np.diag([scale * scale3[0], scale * scale3[1], scale * scale3[2], 1.0])
    m = s @ rotation(rot)
    m[3, :3] = loc
    if any(pivot):
        t = np.eye(4)
        t[3, :3] = [-v for v in pivot]
        m = t @ m
    return m


def from_planes(v) -> np.ndarray:
    """A script Matrix struct: four planes stored W first."""
    a = np.array(v, dtype=float).reshape(4, 4)
    return np.column_stack([a[:, 1], a[:, 2], a[:, 3], a[:, 0]])


def to_blender(m: np.ndarray) -> list:
    b = FLIP @ m.T @ FLIP
    b[:3, 3] *= UNIT
    return [round(float(x), 7) for x in b.reshape(-1)]


def srgb_to_linear(c) -> list:
    out = []
    for v in c[:3]:
        v /= 255.0
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return out
