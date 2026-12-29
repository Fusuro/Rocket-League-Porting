"""An unwrap of its own for surfaces whose colours no stored UV set can hold.

Decals mix two UV sets, and bodies mirror one half onto the other. To put the finished colours
in one picture, every connected piece of the first UV set gets its own place."""
from __future__ import annotations

import numpy as np

PAD = 6             # pixels between pieces


def pieces(co: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Piece number of every triangle. Triangles mirrored in the UV set never share a piece."""
    q = np.column_stack([np.round(co * 1e4), np.round(uv * 1e4)]).astype(np.int64)
    same = np.unique(q, axis=0, return_inverse=True)[1].ravel()
    p = uv[tris].astype(np.float64)
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    way = np.sign(np.round((e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) * 1e12)).astype(np.int64) + 1
    nodes = same[tris] * 3 + way[:, None]
    label = np.arange(int(nodes.max()) + 1)
    while True:
        low = label[nodes].min(1)
        new = label.copy()
        np.minimum.at(new, nodes.ravel(), np.repeat(low, 3))
        new = new[new]
        if (new == label).all():
            break
        label = new
    return np.unique(label[nodes[:, 0]], return_inverse=True)[1].ravel()


def _shelves(size: np.ndarray, order: np.ndarray):
    """Lower left corners in a strip of width 1, and the height used."""
    at, x, y, row = np.zeros_like(size), 0.0, 0.0, 0.0
    for i in order:
        w, h = size[i]
        if x + w > 1:
            x, y, row = 0.0, y + row, 0.0
        at[i] = x, y
        x, row = x + w, max(row, h)
    return at, y + row


def unwrap(co: np.ndarray, uv: np.ndarray, tris: np.ndarray, pixels: int) -> np.ndarray:
    """A place (n, 3, 2) between 0 and 1 for the corners of every triangle."""
    piece = pieces(co, uv, tris)
    n, p, w = int(piece.max()) + 1, uv[tris].astype(np.float64), co[tris].astype(np.float64)
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    flat = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) / 2
    real = np.linalg.norm(np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0]), axis=1) / 2
    grow = np.sqrt(np.bincount(piece, real, n) / np.maximum(np.bincount(piece, flat, n), 1e-9))      # the same detail everywhere
    lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    for c in range(3):
        np.minimum.at(lo, piece, p[:, c])
        np.maximum.at(hi, piece, p[:, c])
    size, pad = (hi - lo) * grow[:, None], PAD / pixels
    order = np.argsort(-size[:, 1])
    a, b = 0.0, 1 / max(float(size.max()), 1e-9)
    for _ in range(18):
        k = (a + b) / 2
        box = size * k + pad
        if box[:, 0].max() <= 1 and _shelves(box, order)[1] <= 1:
            a = k
        else:
            b = k
    at = _shelves(size * a + pad, order)[0]
    return ((p - lo[piece][:, None]) * (grow[piece] * a)[:, None, None] + at[piece][:, None] + pad / 2).astype(np.float32)
