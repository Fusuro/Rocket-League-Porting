"""Little-endian binary reader used by every parser."""
from __future__ import annotations

import struct

import numpy as np

_I32 = struct.Struct("<i")
_U32 = struct.Struct("<I")
_I64 = struct.Struct("<q")
_U64 = struct.Struct("<Q")
_F32 = struct.Struct("<f")
_U16 = struct.Struct("<H")
_I16 = struct.Struct("<h")


class ParseError(Exception):
    """Raised when serialized data does not match the expected layout."""


class Reader:
    __slots__ = ("buf", "pos", "end")

    def __init__(self, buf, pos: int = 0, end: int | None = None):
        self.buf = buf
        self.pos = pos
        self.end = len(buf) if end is None else end

    def remaining(self) -> int:
        return self.end - self.pos

    def _take(self, n: int) -> int:
        p = self.pos
        if n < 0 or p + n > self.end:
            raise ParseError(f"read of {n} bytes at {p} passes end {self.end}")
        self.pos = p + n
        return p

    def skip(self, n: int) -> None:
        self._take(n)

    def bytes(self, n: int) -> bytes:
        p = self._take(n)
        return bytes(self.buf[p:p + n])

    def u8(self) -> int:
        return self.buf[self._take(1)]

    def u16(self) -> int:
        return _U16.unpack_from(self.buf, self._take(2))[0]

    def i16(self) -> int:
        return _I16.unpack_from(self.buf, self._take(2))[0]

    def i32(self) -> int:
        return _I32.unpack_from(self.buf, self._take(4))[0]

    def u32(self) -> int:
        return _U32.unpack_from(self.buf, self._take(4))[0]

    def i64(self) -> int:
        return _I64.unpack_from(self.buf, self._take(8))[0]

    def u64(self) -> int:
        return _U64.unpack_from(self.buf, self._take(8))[0]

    def f32(self) -> float:
        return _F32.unpack_from(self.buf, self._take(4))[0]

    def floats(self, n: int) -> tuple:
        return struct.unpack_from(f"<{n}f", self.buf, self._take(4 * n))

    def ints(self, n: int) -> tuple:
        return struct.unpack_from(f"<{n}i", self.buf, self._take(4 * n))

    def count(self, limit: int = 1 << 28) -> int:
        n = self.i32()
        if n < 0 or n > limit:
            raise ParseError(f"implausible array count {n} at {self.pos - 4}")
        return n

    def fstring(self) -> str:
        n = self.i32()
        if n == 0:
            return ""
        if abs(n) > 1 << 20:
            raise ParseError(f"implausible string length {n} at {self.pos - 4}")
        if n > 0:
            return self.bytes(n)[:-1].decode("latin-1")
        return self.bytes(-2 * n)[:-2].decode("utf-16-le", "replace")

    def array(self, dtype, n: int) -> np.ndarray:
        dt = np.dtype(dtype)
        p = self._take(dt.itemsize * n)
        return np.frombuffer(self.buf, dtype=dt, count=n, offset=p)

    def bulk_array(self, dtype) -> np.ndarray:
        """TArray::BulkSerialize — element size, count, raw elements."""
        dt = np.dtype(dtype)
        size, n = self.i32(), self.count()
        if n and size != dt.itemsize:
            raise ParseError(f"bulk element size {size}, expected {dt.itemsize}")
        return self.array(dt, n)
