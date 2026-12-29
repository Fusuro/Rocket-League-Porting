"""Skeletal animation: AnimSet / AnimSequence decoding and skeleton maths.

Matrices follow Unreal's row-vector convention (``v @ M``) in game space until
:func:`skin_matrices` converts the result to export space."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from ..core.library import Library, Ref
from ..core.reader import ParseError
from .properties import RawArray, object_props

IDENTITY = 6


@dataclass
class Track:
    pos: np.ndarray       # (k,3)
    pos_t: np.ndarray     # key times in frames
    rot: np.ndarray       # (r,4) xyzw
    rot_t: np.ndarray


@dataclass
class Sequence:
    name: str
    length: float
    frames: int
    rate: float
    bones: list
    tracks: list = field(default_factory=list)
    rotation_only: bool = False
    translated: set = field(default_factory=set)


def names(pkg, v) -> list:
    if not isinstance(v, RawArray) or len(v.data) != 8 * v.count:
        return []
    out = []
    for i in range(v.count):
        a, n = struct.unpack_from("<2i", v.data, 8 * i)
        out.append(pkg.names[a] if n == 0 else f"{pkg.names[a]}_{n - 1}")
    return out


def _times(buf, off, keys, frames, variable):
    if keys <= 1:
        return np.zeros(max(keys, 1)), off
    if not variable:
        return np.linspace(0, frames - 1, keys), off
    off = (off + 3) & ~3
    size = 1 if frames <= 0xFF else 2
    t = np.frombuffer(buf, "u1" if size == 1 else "<u2", keys, off).astype(float)
    return t, off + size * keys


def _per_track(buf, off, frames, rotation):
    """One track of a "per track" sequence: its own header, format and key times."""
    if off < 0:
        return (np.array([[0.0, 0, 0, 1]]) if rotation else np.zeros((1, 3))), np.zeros(1)
    h = struct.unpack_from("<I", buf, off)[0]
    fmt, flags, keys = h >> 28, (h >> 24) & 15, h & 0xFFFFFF
    parts = [i for i in range(3) if flags & (1 << i)] or [0, 1, 2]
    off += 4
    v = np.zeros((keys, 3))
    if fmt in (0, 1):
        if fmt == 0 and rotation:
            parts = [0, 1, 2, 3]
            v = np.zeros((keys, 4))
        a = np.frombuffer(buf, "<f4", keys * len(parts), off).astype(float)
        off += 4 * a.size
    elif fmt == 2:
        a = (np.frombuffer(buf, "<u2", keys * len(parts), off).astype(float) - 32767) / (32767 if rotation else 255)
        off += 2 * a.size
    elif fmt == 6:
        return (np.array([[0.0, 0, 0, 1]]) if rotation else np.zeros((1, 3))), np.zeros(1)
    else:
        raise ParseError(f"animation track format {fmt} is not supported")
    v[:, parts] = a.reshape(keys, -1)
    t, _ = _times(buf, off, keys, frames, bool(flags & 8))
    if rotation and v.shape[1] == 3:
        v = np.column_stack([v, np.sqrt(np.maximum(1 - (v * v).sum(1), 0))])
    return v, t


def read_sequence(lib: Library, ref: Ref) -> Sequence:
    d, r = object_props(ref.pkg, ref.export)
    owner = Ref(ref.pkg, ref.pkg.exports[ref.export.outer - 1]) if ref.export.outer > 0 else None
    if owner is None or owner.cls != "AnimSet":
        raise ParseError(f"{ref.path}: no animation set")
    sp = lib.own_props(owner)
    bones = names(owner.pkg, sp.get("TrackBoneNames"))
    if r.count(1 << 16):
        raise ParseError(f"{ref.path}: uncompressed tracks")
    data = r.bytes(r.count())
    off = d.get("CompressedTrackOffsets")
    p = lib.props(ref)
    per = "PerTrack" in str(p.get("KeyEncodingFormat", ""))
    if not per and (str(p.get("RotationCompressionFormat", "ACF_None")) not in ("ACF_Float96NoW", "1") or str(p.get("TranslationCompressionFormat", "ACF_None")) not in ("ACF_None", "0")):
        raise ParseError(f"{ref.path}: compressed animation format is not supported")
    variable = "Variable" in str(d.get("KeyEncodingFormat", ""))
    frames = int(d.get("NumFrames", 1))
    s = Sequence(str(d.get("SequenceName", ref.export.name)), float(d.get("SequenceLength", 0.0)), frames, float(d.get("RateScale", 1.0)), bones,
                 rotation_only=bool(lib.props(owner).get("bAnimRotationOnly", True)), translated=set(names(owner.pkg, sp.get("UseTranslationBoneNames"))))
    if not isinstance(off, RawArray) or off.count != (2 if per else 4) * len(bones):
        raise ParseError(f"{ref.path}: {getattr(off, 'count', 0)} track offsets for {len(bones)} bones")
    ofs = struct.unpack(f"<{off.count}i", off.data)
    for i in range(len(bones)):
        if per:
            s.tracks.append(Track(*_per_track(data, ofs[2 * i], frames, False), *_per_track(data, ofs[2 * i + 1], frames, True)))
            continue
        to, tk, ro, rk = ofs[4 * i:4 * i + 4]
        pos = np.frombuffer(data, "<f4", 3 * tk, to).reshape(-1, 3).astype(float) if tk else np.zeros((1, 3))
        pt, _ = _times(data, to + 12 * tk, tk, frames, variable)
        q = np.frombuffer(data, "<f4", 3 * rk, ro).reshape(-1, 3).astype(float) if rk else np.zeros((1, 3))
        rt, _ = _times(data, ro + 12 * rk, rk, frames, variable)
        w = np.sqrt(np.maximum(1 - (q * q).sum(1), 0))
        s.tracks.append(Track(pos, pt, np.column_stack([q, -w if i else w]), rt))   # stored inverted, except for the root
    return s


def quat_matrix(q) -> np.ndarray:
    """(...,4) xyzw -> (...,3,3) for row vectors, as FQuatRotationTranslationMatrix."""
    q = np.asarray(q, float)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = np.moveaxis(q, -1, 0)
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0], m[..., 0, 1], m[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)
    m[..., 1, 0], m[..., 1, 1], m[..., 1, 2] = 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)
    m[..., 2, 0], m[..., 2, 1], m[..., 2, 2] = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
    return m


def _matrix(q, p) -> np.ndarray:
    m = np.zeros(np.shape(p)[:-1] + (4, 4))
    m[..., :3, :3], m[..., 3, :3], m[..., 3, 3] = quat_matrix(q), p, 1
    return m


def rest_pose(bones) -> np.ndarray:
    """Component-space matrix of every bone in the reference pose."""
    out = np.zeros((len(bones), 4, 4))
    for i, b in enumerate(bones):
        m = _matrix(b.rotation, np.array(b.position, float))
        out[i] = m if b.parent < 0 else m @ out[b.parent]
    return out


def _sample(keys, times, f, quat=False):
    if len(keys) == 1:
        return np.broadcast_to(keys[0], (len(f), keys.shape[1]))
    i = np.clip(np.searchsorted(times, f, "right") - 1, 0, len(keys) - 2)
    a = np.clip((f - times[i]) / np.maximum(times[i + 1] - times[i], 1e-6), 0, 1)[:, None]
    p, q = keys[i], keys[i + 1]
    if quat:
        q = np.where((p * q).sum(1, keepdims=True) < 0, -q, q)
    return p + (q - p) * a


def pose(bones, seq: Sequence | None, times) -> np.ndarray:
    """(frames, bones, 4, 4) component-space matrices at ``times`` in seconds."""
    times = np.atleast_1d(np.asarray(times, float))
    n = len(times)
    out = np.zeros((n, len(bones), 4, 4))
    index = {b.lower(): i for i, b in enumerate(seq.bones)} if seq else {}
    f = times / max(seq.length, 1e-6) * (seq.frames - 1) if seq else times
    for i, b in enumerate(bones):
        k = index.get(b.name.lower())
        if k is None:
            m = np.broadcast_to(_matrix(b.rotation, np.array(b.position, float)), (n, 4, 4))
        else:
            t = seq.tracks[k]
            moved = i == 0 or not seq.rotation_only or b.name in seq.translated
            p = _sample(t.pos, t.pos_t, f) if moved else np.broadcast_to(np.array(b.position, float), (n, 3))
            m = _matrix(_sample(t.rot, t.rot_t, f, True), p)
        out[:, i] = m if b.parent < 0 else m @ out[:, b.parent]
    return out


def skin_matrices(bones, posed) -> np.ndarray:
    """(frames, bones, 3, 4) column-vector matrices that move rest vertices, in
    export space (metres, Y mirrored)."""
    inv = np.linalg.inv(rest_pose(bones))
    m = np.swapaxes(inv[None] @ posed, -1, -2)[..., :3, :]
    flip = np.array([1.0, -1.0, 1.0])
    m = m * flip[None, None, :, None]
    m[..., :3] = m[..., :3] * flip
    m[..., 3] *= 0.01
    return m.astype(np.float32)
