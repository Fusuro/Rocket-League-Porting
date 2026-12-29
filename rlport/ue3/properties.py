"""UE3 tagged property parsing.

Array properties do not record their element type, so elements are decoded by
name where the type is known and by structure otherwise. Anything that cannot be
decoded safely is kept as ``RawArray`` rather than guessed at.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from ..core.package import Export, Package
from ..core.reader import ParseError, Reader

RF_HAS_STACK = 0x0200000000000000
RF_CLASS_DEFAULT = 0x0000020000000000

TYPES = {
    "IntProperty", "FloatProperty", "BoolProperty", "ByteProperty", "NameProperty",
    "StrProperty", "ObjectProperty", "ClassProperty", "ComponentProperty",
    "InterfaceProperty", "ArrayProperty", "StructProperty", "DelegateProperty",
    "QWordProperty", "MapProperty",
}

# Structs serialized as raw values instead of tagged properties.
NATIVE = {
    "Vector": "3f", "Rotator": "3i", "Vector2D": "2f", "Vector4": "4f", "Plane": "4f",
    "Quat": "4f", "LinearColor": "4f", "Color": "4B", "Guid": "4I", "TwoVectors": "6f",
    "Box": "6fB", "BoxSphereBounds": "7f", "Matrix": "16f", "IntPoint": "2i",
    "PackedNormal": "I", "SHVector": "9f", "SHVectorRGB": "27f",
}

OBJECT_ARRAYS = {
    "Materials", "Expressions", "StaticMeshComponents", "Components", "Skins",
    "ReferencedTextures", "Emitters", "LODLevels", "Modules", "AttachedComponents",
}


@dataclass(slots=True, frozen=True)
class ObjRef:
    index: int

    def __bool__(self):
        return self.index != 0


@dataclass(slots=True, frozen=True)
class RawArray:
    count: int
    data: bytes


def _native(r: Reader, name: str):
    s = struct.Struct("<" + NATIVE[name])
    v = s.unpack(r.bytes(s.size))
    if name == "Color":  # stored BGRA
        return (v[2], v[1], v[0], v[3])
    return v


def read_props(pkg: Package, r: Reader, depth: int = 0) -> dict:
    """Read tagged properties up to and including the ``None`` terminator."""
    if depth > 12:
        raise ParseError("property nesting too deep")
    out: dict = {}
    while True:
        name = pkg.fname(r)
        if name == "None":
            return out
        typ = pkg.fname(r)
        if typ not in TYPES:
            raise ParseError(f"unknown property type {typ!r}")
        size, idx = r.i32(), r.i32()
        if size < 0 or idx < 0 or idx > 4096:
            raise ParseError("bad property tag")
        if typ == "StructProperty":
            sname = pkg.fname(r)
            stop = r.pos + size
            val = _struct(pkg, r, sname, stop, depth)
        elif typ == "BoolProperty":
            val = bool(r.u8())
            stop = r.pos
        elif typ == "ByteProperty":
            pkg.fname(r)  # enum name
            stop = r.pos + size
            val = r.u8() if size == 1 else pkg.fname(r)
        else:
            stop = r.pos + size
            if stop > r.end:
                raise ParseError("property passes the end of its object")
            val = _value(pkg, r, typ, name, stop, depth)
        if stop > r.end:
            raise ParseError("property passes the end of its object")
        r.pos = stop
        if idx:
            out[f"{name}[{idx}]"] = val
        else:
            out[name] = val


def _struct(pkg, r, sname, stop, depth):
    if sname in NATIVE and stop - r.pos >= struct.calcsize("<" + NATIVE[sname]):
        return _native(r, sname)
    sub = Reader(r.buf, r.pos, stop)
    try:
        return read_props(pkg, sub, depth + 1)
    except ParseError:
        return bytes(r.buf[r.pos:stop])


def _value(pkg, r, typ, name, stop, depth):
    if typ == "IntProperty":
        return r.i32()
    if typ == "FloatProperty":
        return r.f32()
    if typ == "NameProperty":
        return pkg.fname(r)
    if typ == "StrProperty":
        return r.fstring()
    if typ == "QWordProperty":
        return r.u64()
    if typ in ("ObjectProperty", "ClassProperty", "ComponentProperty", "InterfaceProperty"):
        return ObjRef(r.i32())
    if typ == "ArrayProperty":
        return _array(pkg, r, name, stop, depth)
    return bytes(r.buf[r.pos:stop])


def _array(pkg, r, name, stop, depth):
    n = r.count()
    body = stop - r.pos
    if n == 0:
        return []
    if name in OBJECT_ARRAYS and body == 4 * n:
        return [ObjRef(v) for v in r.ints(n)]
    if body >= 8 * n:  # maybe an array of tagged structs
        sub = Reader(r.buf, r.pos, stop)
        try:
            items = [read_props(pkg, sub, depth + 1) for _ in range(n)]
            if sub.pos == stop:
                return items
        except (ParseError, struct.error):
            pass
    return RawArray(n, bytes(r.buf[r.pos:stop]))


def object_props(pkg: Package, e: Export) -> tuple[dict, Reader]:
    """Parse an export's properties. The returned reader is positioned at the
    class-specific binary data that follows them."""
    if e.size == 0:
        return {}, pkg.reader(e)
    r = pkg.reader(e)
    if e.object_flags & RF_HAS_STACK:
        try:
            node = r.i32()
            r.skip(4 + 4 + 2)            # state node, probe mask, latent action
            r.skip(12 * r.count(1024))   # state stack
            if node:
                r.skip(4)                # code offset
            r.skip(4)                    # net index
            return read_props(pkg, r), r
        except ParseError:
            pass
    last = None
    # Plain objects start after the net index; components also store their
    # template owner (and, for templates, a template name) first.
    order = (8, 16, 4, 12, 26, 30, 22, 34) if "Component" in e.class_name or "Distribution" in e.class_name else (4, 8, 16, 26, 30, 22, 34, 12)
    for start in order:
        if start + 8 > e.size:
            continue
        r = Reader(pkg.data, e.offset + start, e.offset + e.size)
        try:
            return read_props(pkg, r), r
        except (ParseError, struct.error) as ex:
            last = ex
    raise ParseError(f"{e.class_name} {e.name}: {last}")
