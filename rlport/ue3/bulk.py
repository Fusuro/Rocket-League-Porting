"""FUntypedBulkData as serialized by Rocket League."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass

from ..core.package import inflate_chunk
from ..core.reader import ParseError, Reader

BULK_EXTERNAL = 0x1
BULK_ZLIB = 0x2
BULK_UNUSED = 0x20
BULK_NO_OFFSET = 0x10000   # payload follows inline and no offset is stored


@dataclass(slots=True)
class BulkData:
    flags: int
    count: int        # element count (uncompressed bytes for textures)
    size: int         # stored size
    offset: int       # file offset, or -1 when the payload is inline
    inline: bytes = b""

    @property
    def external(self) -> bool:
        return bool(self.flags & BULK_EXTERNAL)


def read_bulk(r: Reader, elem: int = 1) -> BulkData:
    flags = r.u32()
    if flags & ~0x100FF:
        raise ParseError(f"unknown bulk flags {flags:#x}")
    count, size = r.i32(), r.i32()
    if flags & BULK_EXTERNAL:
        return BulkData(flags, count, size, r.i64())
    if not flags & BULK_NO_OFFSET:
        r.skip(8)
    if flags & BULK_UNUSED or size <= 0:
        return BulkData(flags, count, size, -1)
    return BulkData(flags, count, size, -1, r.bytes(size))


class TextureCaches:
    """Random access to the game's .tfc files."""

    def __init__(self, cooked_dir: str):
        self.dir = cooked_dir
        self._files: dict = {}
        self._lock = threading.Lock()

    def read(self, cache: str, offset: int, size: int) -> bytes:
        with self._lock:
            f = self._files.get(cache.lower())
            if f is None:
                path = os.path.join(self.dir, cache + ".tfc")
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"texture cache {cache}.tfc not found")
                f = self._files[cache.lower()] = open(path, "rb")
            f.seek(offset)
            data = f.read(size)
        if len(data) != size:
            raise ParseError(f"{cache}.tfc: short read at {offset}")
        return data

    def payload(self, b: BulkData, cache: str | None) -> bytes:
        if b.external:
            if not cache or cache == "None":
                raise ParseError("external mip without a texture cache name")
            data = self.read(cache, b.offset, b.size)
        else:
            data = b.inline
        if data[:4] == b"\xc1\x83\x2a\x9e" and (b.flags & BULK_ZLIB or len(data) != b.count):
            data = inflate_chunk(data, 0)
        return data

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.close()
            self._files.clear()
