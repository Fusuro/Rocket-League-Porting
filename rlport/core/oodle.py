"""Optional Oodle decompression using a library already on this computer.

Rocket League's shader cache is Oodle-compressed. Oodle is proprietary, so it is
never bundled: an ``oo2core`` DLL is looked up in ``tools/`` or in an installed
Unreal Engine. Without one, compiled-shader material recovery is unavailable and
materials fall back to parameter-based reconstruction.
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import struct
from functools import lru_cache

from .reader import ParseError

PACKAGE_TAG = 0x9E2A83C1


def _candidates():
    env = os.environ.get("RLPORT_OODLE")
    if env:
        yield env
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    yield from glob.glob(os.path.join(here, "tools", "oo2core*.dll"))
    roots = set()
    dat = os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), "Epic", "UnrealEngineLauncher", "LauncherInstalled.dat")
    try:
        with open(dat, encoding="utf-8") as f:
            for x in json.load(f).get("InstallationList", []):
                if x.get("AppName", "").startswith("UE_"):
                    roots.add(x["InstallLocation"])
    except (OSError, ValueError, KeyError):
        pass
    roots.update(glob.glob(r"C:\Program Files\Epic Games\UE_*"))
    for r in sorted(roots, reverse=True):
        base = os.path.join(r, "Engine", "Binaries", "DotNET")
        for d, _, files in os.walk(base):
            if "win-x64" in d.lower() and "oo2core.dll" in (n.lower() for n in files):
                yield os.path.join(d, "oo2core.dll")
                break


@lru_cache(maxsize=1)
def library():
    for path in _candidates():
        try:
            dll = ctypes.CDLL(path)
            fn = dll.OodleLZ_Decompress
        except (OSError, AttributeError):
            continue
        P, I = ctypes.c_void_p, ctypes.c_int
        N = ctypes.c_ssize_t
        fn.argtypes = [ctypes.c_char_p, N, P, N, I, I, I, P, N, P, P, P, N, I]
        fn.restype = N
        return fn, path
    return None


def available() -> str | None:
    lib = library()
    return lib[1] if lib else None


def decompress(src: bytes, size: int) -> bytes:
    lib = library()
    if lib is None:
        raise ParseError("Oodle library not found")
    out = ctypes.create_string_buffer(size + 64)
    n = lib[0](src, len(src), out, size, 1, 0, 0, None, 0, None, None, None, 0, 3)
    if n != size:
        raise ParseError(f"Oodle returned {n}, expected {size}")
    return out.raw[:size]


def inflate(data, pos: int) -> bytes:
    """Decompress one UE3 chunk whose blocks are Oodle streams."""
    tag, block, _c, usum = struct.unpack_from("<4I", data, pos)
    if tag != PACKAGE_TAG:
        raise ParseError("bad compressed chunk tag")
    n = (usum + block - 1) // block
    sizes = struct.unpack_from(f"<{2 * n}I", data, pos + 16)
    pos += 16 + 8 * n
    out = []
    for i in range(n):
        out.append(decompress(bytes(data[pos:pos + sizes[2 * i]]), sizes[2 * i + 1]))
        pos += sizes[2 * i]
    return b"".join(out)
