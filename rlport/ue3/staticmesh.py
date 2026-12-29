"""StaticMesh parsing: every LOD, all UV channels, tangent basis, vertex colours."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.package import Export, Package
from ..core.reader import ParseError, Reader
from .bulk import read_bulk
from .properties import object_props


@dataclass
class Section:
    material: int
    first_index: int
    triangles: int
    slot: int


@dataclass
class Lod:
    sections: list
    positions: np.ndarray             # (n,3) float32, Unreal units
    normals: np.ndarray               # (n,3)
    tangents: np.ndarray              # (n,4), w = bitangent sign
    uvs: list                         # [(n,2)] per channel
    colors: np.ndarray | None         # (n,4) uint8 RGBA
    indices: np.ndarray               # (m,) uint32


@dataclass
class StaticMesh:
    name: str
    path: str
    bounds: tuple
    lightmap_uv: int
    lods: list = field(default_factory=list)


def _unpack(n: np.ndarray) -> np.ndarray:
    return n.astype(np.float32) / 127.5 - 1.0


def _lod(r: Reader) -> Lod:
    read_bulk(r)  # raw triangles, stripped by the cooker
    sections = []
    for _ in range(r.count(4096)):
        mat, _col, _old, _shadow, first, tris, _mn, _mx, slot = r.ints(9)
        r.skip(8 * r.count(1 << 20))
        if r.u8():
            raise ParseError("platform-specific section data is not supported")
        sections.append(Section(mat, first, tris, slot))
    stride, n = r.i32(), r.i32()
    if stride != 12:
        raise ParseError(f"position stride {stride}")
    pos = r.bulk_array(np.dtype("<f4", (3,)) if False else np.dtype([("p", "<f4", 3)]))["p"]
    ntex, stride, n2, full = r.i32(), r.i32(), r.i32(), r.i32()
    if not 1 <= ntex <= 8 or stride != 8 + ntex * (8 if full else 4) or n2 != n:
        raise ParseError(f"vertex layout: {ntex} uvs, stride {stride}, {n2}/{n} vertices")
    v = r.bulk_array(np.dtype([("tx", "u1", 4), ("tz", "u1", 4), ("uv", "<f4" if full else "<f2", (ntex, 2))]))
    cstride, cn = r.i32(), r.i32()
    colors = None
    if cn:
        if cstride != 4:
            raise ParseError(f"colour stride {cstride}")
        colors = r.bulk_array(np.dtype([("c", "u1", 4)]))["c"][:, [2, 1, 0, 3]]
    if r.i32() != n:
        raise ParseError("vertex count mismatch")
    idx = _index_buffer(r)
    _index_buffer(r)  # wireframe
    _index_buffer(r)  # adjacency
    if len(idx) and int(idx.max()) >= n:
        raise ParseError("index out of range")
    tz = _unpack(v["tz"])
    tan = _unpack(v["tx"])
    tan = np.column_stack([tan[:, :3], np.where(tz[:, 3] < 0, -1.0, 1.0)]).astype(np.float32)
    uvs = [v["uv"][:, i].astype(np.float32) for i in range(ntex)]
    return Lod(sections, pos.copy(), tz[:, :3].copy(), tan, uvs, colors, idx.astype(np.uint32))


def _index_buffer(r: Reader) -> np.ndarray:
    size, n = r.i32(), r.count()
    if size not in (2, 4):
        raise ParseError(f"index size {size}")
    return r.array("<u2" if size == 2 else "<u4", n)


def read_static_mesh(pkg: Package, e: Export) -> StaticMesh:
    props, r = object_props(pkg, e)
    m = StaticMesh(e.name, pkg.object_path(e.index + 1), r.floats(7), props.get("LightMapCoordinateIndex", 0))
    r.skip(4 + 24)                                 # body setup, kDOP bounds
    for _ in range(2):                             # kDOP nodes and triangles
        size, n = r.i32(), r.count()
        r.skip(size * n)
    version = r.i32()
    if version != 18:
        raise ParseError(f"{e.name}: static mesh version {version}")
    head = r.ints(4)
    if any(head):
        raise ParseError(f"{e.name}: unexpected source data {head}")
    for _ in range(r.count(16)):
        m.lods.append(_lod(r))
    return m
