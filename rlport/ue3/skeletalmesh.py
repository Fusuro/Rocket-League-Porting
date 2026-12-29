"""SkeletalMesh parsing: skeleton, sockets, every LOD, skin weights."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.package import Export, Package
from ..core.reader import ParseError, Reader
from .bulk import read_bulk
from .properties import RawArray, object_props
from .staticmesh import Section, _unpack


@dataclass
class Bone:
    name: str
    parent: int
    rotation: tuple      # quaternion x, y, z, w (parent space, already conjugated for non-root bones as stored)
    position: tuple


@dataclass
class Socket:
    name: str
    bone: str
    location: tuple
    rotation: tuple
    scale: tuple


@dataclass
class SkelLod:
    sections: list
    positions: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    uvs: list
    colors: np.ndarray | None
    indices: np.ndarray
    bones: np.ndarray      # (n,4) indices into the skeleton
    weights: np.ndarray    # (n,4) float, sums to 1


@dataclass
class SkeletalMesh:
    name: str
    path: str
    bounds: tuple
    materials: list        # object indices
    origin: tuple
    rot_origin: tuple
    bones: list
    sockets: list = field(default_factory=list)
    lods: list = field(default_factory=list)


def _multi_index(r: Reader) -> np.ndarray:
    r.skip(4)                                  # CPU access flag
    size = r.u8()
    esize, n = r.i32(), r.count()
    if size not in (2, 4) or esize != size:
        raise ParseError(f"index element size {size}/{esize}")
    return r.array("<u2" if size == 2 else "<u4", n)


def _chunk_vertices(r: Reader, uvs: int = 4) -> None:
    """CPU copies of the vertices; the cooker strips them."""
    if r.count() or r.count():
        raise ParseError("uncooked chunk vertices")


def _lod(r: Reader, has_colors: bool) -> SkelLod:
    raw = []
    for _ in range(r.count(4096)):
        mat, chunk, first, tris = r.u16(), r.u16(), r.u32(), r.u32()
        r.u8()                                 # triangle sorting
        raw.append((mat, chunk, first, tris))
    idx = _multi_index(r)
    r.skip(2 * r.count(1 << 16))               # active bones
    chunks = []
    for _ in range(r.count(4096)):
        base = r.u32()
        _chunk_vertices(r)
        bone_map = r.array("<u2", r.count(1024)).astype(np.int32)
        rigid, soft, _most = r.ints(3)
        chunks.append((base, rigid + soft, bone_map))
    r.skip(4)                                  # size
    n = r.i32()
    r.skip(r.count(1 << 16))                   # required bones
    read_bulk(r)                               # raw point indices
    ntex = r.i32()
    vtex, full, packed = r.i32(), r.i32(), r.i32()
    ext, org = r.floats(3), r.floats(3)
    if not 1 <= ntex <= 4 or vtex != ntex:
        raise ParseError(f"skeletal vertex layout: {ntex}/{vtex} uvs")
    pos = ("p", "<u4") if packed else ("p", "<f4", 3)
    dt = [("tx", "u1", 4), ("tz", "u1", 4), ("b", "u1", 4), ("w", "u1", 4), pos, ("uv", "<f4" if full else "<f2", (ntex, 2))]
    start = r.pos
    size = r.i32()
    r.pos = start
    if size != np.dtype(dt).itemsize and packed:   # flag kept although positions are full floats
        dt[4], packed = ("p", "<f4", 3), 0
    v = r.bulk_array(np.dtype(dt))
    if len(v) != n:
        raise ParseError(f"{len(v)} vertices, expected {n}")
    if packed:
        q = v["p"]
        x, y, z = (q & 0x7FF).astype(np.int32), ((q >> 11) & 0x7FF).astype(np.int32), (q >> 22).astype(np.int32)
        x, y, z = np.where(x > 1023, x - 2048, x) / 1023.0, np.where(y > 1023, y - 2048, y) / 1023.0, np.where(z > 511, z - 1024, z) / 511.0
        p = (np.stack([x, y, z], 1) * np.array(ext) + np.array(org)).astype(np.float32)
    else:
        p = v["p"].astype(np.float32)
    colors = None
    if has_colors:
        colors = r.bulk_array(np.dtype([("c", "u1", 4)]))["c"][:, [2, 1, 0, 3]]
    for _ in range(r.count(64)):               # alternative vertex influences
        r.bulk_array(np.dtype([("w", "u1", 4), ("b", "u1", 4)]))
        r.skip(8 * 0)
        raise ParseError("alternative influences are not supported")
    _multi_index(r)                            # adjacency
    bones = v["b"].astype(np.int32)
    for base, count, m in chunks:
        if count and len(m):
            bones[base:base + count] = m[np.minimum(bones[base:base + count], len(m) - 1)]
    w = v["w"].astype(np.float32)
    w /= np.maximum(w.sum(1, keepdims=True), 1)
    tz, tan = _unpack(v["tz"]), _unpack(v["tx"])
    tan = np.column_stack([tan[:, :3], np.where(tz[:, 3] < 0, -1.0, 1.0)]).astype(np.float32)
    if len(idx) and int(idx.max()) >= n:
        raise ParseError("index out of range")
    return SkelLod([Section(m, f, t, m) for m, _, f, t in raw], p, tz[:, :3].copy(), tan,
                   [v["uv"][:, i].astype(np.float32) for i in range(ntex)], colors, idx.astype(np.uint32), bones, w)


def read_skeletal_mesh(pkg: Package, e: Export, lods: int = 1) -> SkeletalMesh:
    """``lods`` limits how many levels of detail are read; they come largest first."""
    props, r = object_props(pkg, e)
    bounds = r.floats(7)
    mats = list(r.ints(r.count(256)))
    origin, rot = r.floats(3), r.ints(3)
    m = SkeletalMesh(e.name, pkg.object_path(e.index + 1), bounds, mats, origin, rot, [])
    for i in range(r.count(1024)):
        name = pkg.fname(r)
        r.skip(4)
        q, p = r.floats(4), r.floats(3)
        _children, parent, _color = r.ints(3)
        m.bones.append(Bone(name, parent if i else -1, q, p))
    r.skip(4)                                  # skeletal depth
    count = r.count(16)
    for _ in range(min(count, lods)):
        m.lods.append(_lod(r, bool(props.get("bHasVertexColors"))))
    raw = props.get("Sockets")
    if isinstance(raw, RawArray):
        for i in np.frombuffer(raw.data, "<i4"):
            if 0 < i <= len(pkg.exports):
                s, _ = object_props(pkg, pkg.exports[i - 1])
                m.sockets.append(Socket(str(s.get("SocketName", "")), str(s.get("BoneName", "")), s.get("RelativeLocation", (0, 0, 0)),
                                        s.get("RelativeRotation", (0, 0, 0)), s.get("RelativeScale", (1, 1, 1))))
    return m
