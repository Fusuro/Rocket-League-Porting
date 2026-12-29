"""Texture2D / LightMapTexture2D / TextureCube extraction."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from ..core.package import Export, Package
from ..core.reader import ParseError
from .bulk import BulkData, TextureCaches, read_bulk
from .properties import object_props

# format -> (bytes per block, block edge)
BLOCKS = {
    "PF_DXT1": (8, 4), "PF_DXT3": (16, 4), "PF_DXT5": (16, 4), "PF_BC4": (8, 4),
    "PF_BC5": (16, 4), "PF_BC7": (16, 4), "PF_BC6H": (16, 4), "PF_A8R8G8B8": (4, 1), "PF_G8": (1, 1),
    "PF_V8U8": (2, 1), "PF_FloatRGBA": (8, 1), "PF_A16B16G16R16": (8, 1),
    "PF_A32B32G32R32F": (16, 1), "PF_R32F": (4, 1), "PF_G16": (2, 1),
}


@dataclass
class Mip:
    bulk: BulkData
    width: int
    height: int


@dataclass
class Texture:
    name: str
    path: str
    fmt: str
    srgb: bool
    cache: str | None
    props: dict
    mips: list = field(default_factory=list)

    @property
    def is_normal(self) -> bool:
        return self.fmt in ("PF_V8U8", "PF_BC5") or "Normalmap" in str(self.props.get("CompressionSettings", "")) \
            or self.props.get("LODGroup") in ("TEXTUREGROUP_WorldNormalMap", "TEXTUREGROUP_CharacterNormalMap", "TEXTUREGROUP_VehicleNormalMap")

    @property
    def is_hdr(self) -> bool:
        return self.fmt in ("PF_FloatRGBA", "PF_A16B16G16R16", "PF_A32B32G32R32F", "PF_BC6H", "PF_R32F")

    @property
    def size(self) -> tuple:
        for m in self.mips:
            if m.bulk.size > 0:
                return m.width, m.height
        return self.props.get("SizeX", 0), self.props.get("SizeY", 0)


def read_texture(pkg: Package, e: Export) -> Texture:
    props, r = object_props(pkg, e)
    t = Texture(e.name, pkg.object_path(e.index + 1), props.get("Format", "PF_DXT1"),
                props.get("SRGB", True), props.get("TextureFileCacheName"), props)
    read_bulk(r)  # source art, stripped by the cooker
    for _ in range(r.count(32)):
        b = read_bulk(r)
        t.mips.append(Mip(b, r.i32(), r.i32()))
    return t


def decode(fmt: str, data: bytes, w: int, h: int) -> np.ndarray:
    """Decode one mip to an HxWx4 array: uint8, or float32 for HDR formats."""
    if fmt not in BLOCKS:
        raise ParseError(f"texture format {fmt} is not supported")
    size, edge = BLOCKS[fmt]
    bw, bh = max(1, (w + edge - 1) // edge), max(1, (h + edge - 1) // edge)
    need = bw * bh * size
    if len(data) < need:
        raise ParseError(f"{fmt} {w}x{h}: {len(data)} bytes, needs {need}")
    data = data[:need]
    if edge == 4:
        n, mode = {"PF_DXT1": (1, "RGBA"), "PF_DXT3": (2, "RGBA"), "PF_DXT5": (3, "RGBA"),
                   "PF_BC4": (4, "L"), "PF_BC5": (5, "RGB"), "PF_BC7": (7, "RGBA"), "PF_BC6H": (6, "RGB")}[fmt]
        a = np.asarray(Image.frombytes(mode, (bw * 4, bh * 4), data, "bcn", n))[:h, :w]
        if fmt == "PF_BC5":
            return _with_z(a[..., 0], a[..., 1])
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        if a.shape[2] == 3:
            a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
        return a.copy()
    if fmt == "PF_A8R8G8B8":
        return np.frombuffer(data, np.uint8).reshape(h, w, 4)[..., [2, 1, 0, 3]].copy()
    if fmt == "PF_G8":
        g = np.frombuffer(data, np.uint8).reshape(h, w)
        return np.dstack([g, g, g, np.full_like(g, 255)])
    if fmt == "PF_G16":
        g = (np.frombuffer(data, "<u2").reshape(h, w) >> 8).astype(np.uint8)
        return np.dstack([g, g, g, np.full_like(g, 255)])
    if fmt == "PF_V8U8":
        a = (np.frombuffer(data, np.int8).reshape(h, w, 2).astype(np.int16) + 128).astype(np.uint8)
        return _with_z(a[..., 0], a[..., 1])
    if fmt == "PF_R32F":
        g = np.frombuffer(data, "<f4").reshape(h, w)
        return np.dstack([g, g, g, np.ones_like(g)])
    dt = "<f2" if fmt == "PF_FloatRGBA" else "<f4" if fmt == "PF_A32B32G32R32F" else "<u2"
    a = np.frombuffer(data, dt).reshape(h, w, 4).astype(np.float32)
    return a / 65535.0 if dt == "<u2" else a


def _with_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    fx, fy = x / 127.5 - 1.0, y / 127.5 - 1.0
    z = np.sqrt(np.clip(1.0 - fx * fx - fy * fy, 0.0, 1.0))
    return np.dstack([x, y, ((z + 1.0) * 127.5 + 0.5).astype(np.uint8), np.full_like(x, 255)])


def load_pixels(t: Texture, caches: TextureCaches, max_size: int = 0) -> np.ndarray:
    """Decode the largest available mip no bigger than ``max_size`` (0 = any)."""
    last = None
    usable = [m for m in t.mips if m.bulk.size > 0]
    if max_size:
        usable = [m for m in usable if max(m.width, m.height) <= max_size] or usable[-1:]
    for m in usable:
        try:
            return decode(t.fmt, caches.payload(m.bulk, t.cache), m.width, m.height)
        except (ParseError, OSError) as ex:
            last = ex
    raise ParseError(f"{t.path}: no readable mip ({last})")
