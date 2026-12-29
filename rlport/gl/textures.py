"""Loads exported image files for OpenGL."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from ..export.images import shrink
from .api import E

Image.MAX_IMAGE_PIXELS = None


def read_hdr(path: str) -> np.ndarray:
    """Radiance files as this program writes them (uncompressed RGBE)."""
    with open(path, "rb") as f:
        b = f.read()
    i = b.index(b"\n\n") + 2
    j = b.index(b"\n", i)
    _, h, _, w = b[i:j].split()
    a = np.frombuffer(b, np.uint8, int(h) * int(w) * 4, j + 1).reshape(int(h), int(w), 4)
    return a[..., :3].astype(np.float32) * np.exp2(a[..., 3].astype(np.float32) - 136)[..., None]


def read_image(path: str, limit: int = 0) -> np.ndarray:
    if path.endswith(".hdr"):
        a = read_hdr(path)
        return np.dstack([a, np.ones(a.shape[:2], np.float32)])
    with Image.open(path) as im:
        if limit and max(im.size) > limit:
            s = limit / max(im.size)
            im = shrink(im, round(im.width * s), round(im.height * s))
        return np.asarray(im.convert("RGBA"))


def upload(g, a: np.ndarray, info: dict) -> int:
    pano = info.get("kind") in ("cube", "capture")
    wrap = ("repeat", "clamp") if pano else info.get("address") or ("repeat", "repeat")
    if a.dtype == np.uint8:
        internal, typ = E["SRGB8A8"] if info.get("srgb") or info.get("kind") == "capture" else E["RGBA8"], E["UBYTE"]
    else:
        internal, typ = E["RGBA16F"], E["FLOAT"]
    return g.texture(a, internal, E["RGBA"], typ, mip=not pano and info.get("mips", 2) > 1, wrap=wrap, nearest=bool(info.get("nearest")))
