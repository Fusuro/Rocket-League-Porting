"""Rocket League .upk reader.

Rocket League ships Unreal Engine 3 packages (file version 868) with Psyonix
changes: the name/import/export tables are AES-256-ECB encrypted, the compressed
chunk table lives inside that encrypted region, and file offsets are 64-bit.
"""
from __future__ import annotations

import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from .reader import ParseError, Reader

PACKAGE_TAG = 0x9E2A83C1
COMPRESS_ZLIB = 1

# Header key published in UE Viewer's (umodel) open source code.
DEFAULT_KEYS = [
    bytes.fromhex("c7df6b13252acc7147bb51c98ad7e34b7fe500b77fa5fab293e2f24e6b17e779"),
]

# Package in lower case: the key it is known to use. Tried first.
HINTS: dict = {}


class UnsupportedPackage(ParseError):
    pass


class LockedPackage(UnsupportedPackage):
    """Encrypted with a key this program does not have."""


def add_keys(path: str) -> int:
    """Add keys from a text file the user supplies: one 64-digit hex key per line."""
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.split("#")[0].strip().removeprefix("0x")
            if len(t) == 64:
                try:
                    key = bytes.fromhex(t)
                except ValueError:
                    continue
                if key not in DEFAULT_KEYS:
                    DEFAULT_KEYS.append(key)
                    n += 1
    return n


def key_count() -> int:
    return len(DEFAULT_KEYS)


def is_locked(path: str) -> bool:
    try:
        Package(path, header_only=True)
    except LockedPackage:
        return True
    return False


@dataclass(slots=True)
class Import:
    index: int
    class_package: str
    class_name: str
    outer: int
    name: str


@dataclass(slots=True)
class Export:
    index: int            # zero-based; object references use index + 1
    class_index: int
    super_index: int
    outer: int
    name: str
    archetype: int
    object_flags: int
    size: int
    offset: int
    export_flags: int
    class_name: str = ""


@dataclass
class Summary:
    version: int = 0
    licensee: int = 0
    header_size: int = 0
    folder: str = ""
    flags: int = 0
    name_count: int = 0
    name_offset: int = 0
    export_count: int = 0
    export_offset: int = 0
    import_count: int = 0
    import_offset: int = 0
    depends_offset: int = 0
    guid: str = ""
    engine_version: int = 0
    cooker_version: int = 0
    compression: int = 0
    additional_packages: list = field(default_factory=list)
    garbage_size: int = 0
    chunk_table_offset: int = 0
    last_block_size: int = 0


def read_summary(r: Reader) -> Summary:
    if r.u32() != PACKAGE_TAG:
        raise UnsupportedPackage("not an Unreal package")
    s = Summary()
    v = r.u32()
    s.version, s.licensee = v & 0xFFFF, v >> 16
    if not (s.version == 868 and s.licensee >= 22):
        raise UnsupportedPackage(f"package version {s.version}/{s.licensee} is not supported")
    s.header_size = r.i32()
    s.folder = r.fstring()
    s.flags = r.u32()
    s.name_count, s.name_offset = r.i32(), r.i32()
    s.export_count, s.export_offset = r.i32(), r.i32()
    s.import_count, s.import_offset = r.i32(), r.i32()
    s.depends_offset = r.i32()
    r.skip(16)  # import/export guid offset and counts, thumbnail offset
    s.guid = r.bytes(16).hex()
    r.skip(12 * r.count(1 << 16))
    s.engine_version, s.cooker_version = r.i32(), r.i32()
    s.compression = r.u32()
    r.skip(16 * r.count(1 << 16))
    r.skip(4)  # package source hash
    s.additional_packages = [r.fstring() for _ in range(r.count(1 << 16))]
    for _ in range(r.count(1 << 16)):  # texture allocations
        r.skip(20)
        r.skip(4 * r.count(1 << 20))
    s.garbage_size = r.i32()
    s.chunk_table_offset = r.i32()
    s.last_block_size = r.i32()
    return s


def inflate_chunk(data, pos: int, compression: int = COMPRESS_ZLIB) -> bytes:
    """Decompress one UE3 compressed chunk (header + block table + blocks)."""
    tag, block_size, _csum, usum = struct.unpack_from("<4I", data, pos)
    if tag != PACKAGE_TAG:
        raise ParseError(f"bad compressed chunk tag {tag:#x}")
    if not compression & COMPRESS_ZLIB:
        raise UnsupportedPackage(f"compression flags {compression:#x} are not supported")
    pos += 16
    n = (usum + block_size - 1) // block_size
    sizes = struct.unpack_from(f"<{2 * n}I", data, pos)
    pos += 8 * n
    out = []
    for i in range(n):
        c, u = sizes[2 * i], sizes[2 * i + 1]
        block = zlib.decompress(memoryview(data)[pos:pos + c])
        if len(block) != u:
            raise ParseError("compressed block size mismatch")
        out.append(block)
        pos += c
    return b"".join(out)


class Package:
    """A parsed package. ``data`` is the fully decrypted, decompressed image."""

    def __init__(self, path: str, keys=None, header_only: bool = False):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        with open(path, "rb") as f:
            raw = f.read(1 << 20) if header_only else f.read()
            r = Reader(raw)
            self.summary = s = read_summary(r)
            if header_only and s.header_size + 16 > len(raw):
                raw += f.read(s.header_size + 16 - len(raw))
        size = (s.header_size - s.garbage_size - s.name_offset + 15) & ~15
        blob = raw[s.name_offset:s.name_offset + size]
        plain = self._decrypt(blob, keys or DEFAULT_KEYS)
        self._tables = Reader(raw[:s.name_offset] + plain)
        self._read_tables()
        self.data = None
        if not header_only:
            self._inflate(raw, plain)

    def _decrypt(self, blob: bytes, keys) -> bytes:
        hint = HINTS.get(self.name.lower().replace("_t_sf", "_sf"))
        for key in ([hint] if hint else []) + list(keys):
            dec = Cipher(algorithms.AES(key), modes.ECB()).decryptor()
            head = dec.update(blob[:64])
            n = struct.unpack_from("<i", head)[0]
            ok = (0 < n < 1024 and (n + 4 > 64 or head[3 + n] == 0)) or -1024 < n < 0
            if ok and n > 0:                     # one wrong key in a few million passes the test above
                ok = all(32 <= c < 256 for c in head[4:min(3 + n, 64)])
            if ok:
                return head + dec.update(blob[64:])
        raise LockedPackage(f"{self.name}: no known key decrypts this package")

    def _read_tables(self) -> None:
        r, s = self._tables, self.summary
        r.pos = s.name_offset
        self.names = names = []
        for _ in range(s.name_count):
            names.append(r.fstring())
            r.skip(8)
        r.pos = s.import_offset
        self.imports = []
        for i in range(s.import_count):
            cp, cn = self.fname(r), self.fname(r)
            outer = r.i32()
            self.imports.append(Import(i, cp, cn, outer, self.fname(r)))
        r.pos = s.export_offset
        self.exports = []
        for i in range(s.export_count):
            ci, si, outer = r.ints(3)
            name = self.fname(r)
            arch, flags, size, off, ef = r.i32(), r.u64(), r.i32(), r.i64(), r.i32()
            r.skip(4 * r.count(1 << 16))
            r.skip(20)
            self.exports.append(Export(i, ci, si, outer, name, arch, flags, size, off, ef))
        for e in self.exports:
            e.class_name = self.object_name(e.class_index) if e.class_index else "Class"

    def _read_chunk_table(self, raw: bytes):
        """The table offset is relative to the encrypted region. Entries are
        24 bytes in older cooks and carry 12 extra bytes in current ones."""
        s = self.summary
        for pad in (12, 0):
            r = Reader(self._tables.buf, s.name_offset + s.chunk_table_offset)
            try:
                chunks = []
                for _ in range(r.count(1 << 16)):
                    chunks.append((r.i64(), r.i32(), r.i64(), r.i32()))
                    if r.remaining() >= pad:
                        r.skip(pad)
            except ParseError:
                continue
            if chunks and all(0 < c[2] < len(raw) and raw[c[2]:c[2] + 4] == b"\xc1\x83\x2a\x9e" for c in chunks):
                return chunks
        raise UnsupportedPackage(f"{self.name}: compressed chunk table not found")

    def _inflate(self, raw: bytes, plain: bytes) -> None:
        s = self.summary
        chunks = self._read_chunk_table(raw)
        total = max(c[0] + c[1] for c in chunks)
        out = bytearray(total)
        head = self._tables.buf[:chunks[0][0]]
        out[:len(head)] = head

        def work(c):
            block = inflate_chunk(raw, c[2], s.compression)
            if len(block) != c[1]:
                raise ParseError("chunk size mismatch")
            out[c[0]:c[0] + c[1]] = block

        if len(chunks) > 3:
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(work, chunks))
        else:
            for c in chunks:
                work(c)
        self.data = bytes(out)

    # -- names and object references -------------------------------------
    def fname(self, r: Reader) -> str:
        i, num = r.i32(), r.i32()
        if not 0 <= i < len(self.names):
            raise ParseError(f"name index {i} out of range at {r.pos - 8}")
        return self.names[i] if num == 0 else f"{self.names[i]}_{num - 1}"

    def object_name(self, ref: int) -> str:
        if ref > 0:
            return self.exports[ref - 1].name
        if ref < 0:
            return self.imports[-ref - 1].name
        return "None"

    def object_class(self, ref: int) -> str:
        if ref > 0:
            return self.exports[ref - 1].class_name
        if ref < 0:
            return self.imports[-ref - 1].class_name
        return "None"

    def object_path(self, ref: int) -> str:
        """Dotted path. Imports start with their package; exports with the
        first export-table outer (forced exports keep their source package)."""
        parts = []
        while ref:
            o = self.exports[ref - 1] if ref > 0 else self.imports[-ref - 1]
            parts.append(o.name)
            ref = o.outer
        return ".".join(reversed(parts))

    def reader(self, export: Export) -> Reader:
        return Reader(self.data, export.offset, export.offset + export.size)
