"""Index of the game's compiled material shaders (RefShaderCache).

The cache holds one Oodle chunk per cache object. A one-time scan records where
each material's shader map lives; later lookups decompress only what they need.
"""
from __future__ import annotations

import os
import pickle
import re
import struct
from dataclasses import dataclass, field

from .dxbc import disassemble
from ..core import oodle
from ..core.package import UnsupportedPackage
from ..core.reader import ParseError, Reader

FILE = "RefShaderCache-PC-D3D-SM5.upk"
INDEX_VERSION = 3
MESH_FACTORIES = ("FLocalVertexFactory", "FGPUSkinVertexFactory")
FACTORIES = {
    "mesh": MESH_FACTORIES,
    "sprite": ("FParticleDynamicParameterVertexFactory", "FParticleVertexFactory", "FParticleSubUVDynamicParameterVertexFactory", "FParticleSubUVVertexFactory", *MESH_FACTORIES),
    "flare": ("FLensFlareVertexFactory",),
    "trail": ("FParticleBeamTrailDynamicParameterVertexFactory", "FParticleBeamTrailVertexFactory", "FParticleDynamicParameterVertexFactory", "FParticleVertexFactory", *MESH_FACTORIES),
}
PIXEL_SHADER = "TBasePassPixelShaderFNoLightMapPolicyNoSkyLightNoPixelVelocity"
# Lit translucent surfaces are shaded forward: only this variant contains their diffuse term.
VERTEX_SHADER = "TBasePassVertexShaderFNoLightMapPolicyFNoDensityPolicyNoPixelVelocity"
# The same surface under one light: the only variant that holds the shine and what lamps give off by themselves.
LIT_SHADER = "TBasePassPixelShaderFDirectionalLightLightMapPolicyNoSkyLightNoPixelVelocity"
FORWARD_SHADER = "TBasePassPixelShaderFDirectionalVertexLightMapPolicyNoSkyLightNoPixelVelocity"


def _partner(pixel: str) -> str:
    """The vertex shader that feeds a pixel shader."""
    return pixel.replace("Pixel", "Vertex", 1).replace("NoSkyLight", "FNoDensityPolicy")


def _code(data: bytes, shaders: dict, guid) -> tuple | None:
    if guid not in shaders:
        return None
    a, b = shaders[guid]
    size = struct.unpack_from("<i", data, a + 54)[0]
    return data[a + 58:a + 58 + size], data[a + 58 + size:b]


def paints(vertex: tuple | None) -> bool:
    """Whether a vertex shader hands on the vertex colour as TEXCOORD6."""
    if vertex is None:
        return False
    head, _, tail = disassemble(vertex[0]).partition("Output signature")
    out = re.search(r"^// TEXCOORD\s+6\s+\w+\s+(\d+)", tail, re.M)
    if not out:
        return False
    move = re.search(rf"^\s*mov o{out.group(1)}\.\w+, v(\d+)\.", tail, re.M)
    return bool(move and re.search(rf"^// COLOR\s+\d+\s+\w+\s+{move.group(1)}\s", head, re.M))


@dataclass
class Program:
    """One material's base-pass pixel shader and its uniform expressions."""
    code: bytes
    params: bytes
    vectors: list = field(default_factory=list)
    scalars: list = field(default_factory=list)
    textures: list = field(default_factory=list)
    cubes: list = field(default_factory=list)
    particle: bool = False          # reads its inputs in the particle layout
    factory: str = ""
    unlit: bool = False             # a lit material drawn with its own glow only
    lit: tuple | None = None        # code and parameters of the variant with one light
    painted: bool = False           # TEXCOORD6 carries the vertex colour instead of the way to the camera
    vertex: tuple | None = None     # code, parameters, vector and scalar expressions, input layout


def key(guid: bytes, switches=(), masks=()) -> tuple:
    return guid, frozenset((n, bool(v)) for n, v in switches), frozenset((n, tuple(bool(x) for x in v)) for n, v in masks)


class ShaderCache:
    def __init__(self, cooked: str, cache_dir: str):
        self.path = os.path.join(cooked, FILE)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"{FILE} not found")
        if not oodle.available():
            raise ParseError("Oodle library not found, compiled shaders cannot be read")
        with open(self.path, "rb") as f:
            self._head(f.read(4 << 20))
        st = os.stat(self.path)
        self._stamp = (INDEX_VERSION, st.st_size, int(st.st_mtime))
        self._index_path = os.path.join(cache_dir, "shader-index.pkl")
        self.index = None
        self._chunk = (None, b"")

    def _head(self, raw: bytes) -> None:
        # Unlike map packages this file has a plain header with an inline chunk table.
        if struct.unpack_from("<I", raw)[0] != 0x9E2A83C1:
            raise UnsupportedPackage("shader cache header")
        flen = struct.unpack_from("<i", raw, 12)[0]
        p = 16 + flen + 4
        self.name_count, self.name_offset, exports, export_off = struct.unpack_from("<4i", raw, p)
        p += 16 + 8 + 4 + 16 + 16
        p += 4 + 12 * struct.unpack_from("<i", raw, p)[0] + 8
        self.flags, n = struct.unpack_from("<Ii", raw, p)
        if self.flags != 32:
            raise UnsupportedPackage(f"shader cache compression {self.flags:#x}")
        self.chunks = [struct.unpack_from("<qiqi", raw, p + 8 + 36 * i) for i in range(n)]
        first = self.chunks[0]
        head = bytes(self.name_offset) + oodle.inflate(raw, first[2])
        r = Reader(head, self.name_offset)
        self.names = []
        for _ in range(self.name_count):
            self.names.append(r.fstring())
            r.skip(8)
        r.pos = export_off
        self.objects = []
        for _ in range(exports):
            r.skip(12 + 8 + 12)
            size, off = r.i32(), r.i64()
            r.skip(4)
            r.skip(4 * r.count(1 << 16) + 20)
            self.objects.append((off, size))

    def _object(self, i: int) -> bytes:
        if self._chunk[0] == i:
            return self._chunk[1]
        off, size = self.objects[i]
        with open(self.path, "rb") as f:
            parts = []
            for u, us, c, cs in self.chunks:
                if u < off + size and u + us > off:
                    f.seek(c)
                    data = oodle.inflate(f.read(cs), 0)
                    parts.append(data[max(0, off - u):off + size - u])
        data = b"".join(parts)
        if len(data) != size:
            raise ParseError("shader cache object is incomplete")
        self._chunk = (i, data)
        return data

    def _name(self, r: Reader) -> str:
        i, n = r.ints(2)
        if not 0 <= i < len(self.names):
            raise ParseError(f"shader cache name {i}")
        return self.names[i] if n == 0 else f"{self.names[i]}_{n - 1}"

    def _static_set(self, r: Reader):
        guid = r.bytes(16)
        sw, masks = [], []
        for _ in range(r.count(4096)):
            n = self._name(r)
            sw.append((n, r.ints(2)[0]))
            r.skip(16)
        for _ in range(r.count(4096)):
            n = self._name(r)
            masks.append((n, r.ints(5)[:4]))
            r.skip(16)
        r.skip(29 * r.count(4096))   # normal parameters
        r.skip(32 * r.count(4096))   # terrain layer weights
        return guid, sw, masks

    def _records(self, data: bytes):
        """Yield ('shader', guid, pos, end) then ('map', key, pos, end)."""
        r = Reader(data, 21)
        for _ in range(r.count()):
            p = r.pos
            end = p + 44 + struct.unpack_from("<i", data, p + 44)[0]
            yield "shader", data[p + 8:p + 24], p, end
            r.pos = end
        for _ in range(r.count()):
            g, sw, masks = self._static_set(r)
            r.skip(8)
            q = r.pos
            end = q + r.i32()
            yield "map", key(g, sw, masks), r.pos, end
            r.pos = end

    def load_index(self, progress=None) -> dict:
        if self.index is not None:
            return self.index
        try:
            with open(self._index_path, "rb") as f:
                stamp, index = pickle.load(f)
            if stamp == self._stamp:
                self.index = index
                return index
        except (OSError, ValueError, EOFError, pickle.UnpicklingError):
            pass
        index: dict = {}
        for i in range(len(self.objects)):
            for kind, k, a, b in self._records(self._object(i)):
                if kind == "map":
                    index.setdefault(k, (i, a, b))
            if progress:
                progress((i + 1) / len(self.objects))
        os.makedirs(os.path.dirname(self._index_path), exist_ok=True)
        tmp = self._index_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump((self._stamp, index), f, protocol=5)
        os.replace(tmp, self._index_path)
        self.index = index
        return index

    def _shader_map(self, r: Reader) -> dict:
        d = {}
        for _ in range(r.count(1 << 16)):
            n = self._name(r)
            d[n] = r.bytes(16)
            r.skip(8)
        return d

    def read_map(self, data: bytes, a: int, b: int):
        r = Reader(data, a, b)
        self._shader_map(r)
        meshes = {}
        for _ in range(r.count(4096)):
            d = self._shader_map(r)
            meshes[self._name(r)] = d
        r.skip(16)            # material id
        r.fstring()
        self._static_set(r)
        sets = [[self.expression(r) for _ in range(r.count(4096))] for _ in range(6)]
        return meshes, sets, r

    def expression(self, r: Reader):
        """Decode one FMaterialUniformExpression into a nested tuple."""
        t = self._name(r).replace("FMaterialUniformExpression", "")
        sub = self.expression
        if t == "Constant":
            v = r.floats(4)
            return t, v, r.u8()
        if t == "VectorParameter":
            n = self._name(r)
            return t, n, r.floats(4)
        if t == "ScalarParameter":
            n = self._name(r)
            return t, n, r.f32()
        if t == "Texture":
            return t, r.i32()
        if t in ("TextureParameter", "FlipBookTextureParameter"):
            if t == "FlipBookTextureParameter":
                return t, r.i32()
            n = self._name(r)
            return t, n, r.i32()
        if t in ("Time", "RealTime"):
            return (t,)
        if t == "FoldedMath":
            a, b = sub(r), sub(r)
            return t, a, b, r.u8()
        if t == "AppendVector":
            a, b = sub(r), sub(r)
            return t, a, b, r.i32()
        if t == "Sine":
            a = sub(r)
            return t, a, r.i32()
        if t == "Clamp":
            return t, sub(r), sub(r), sub(r)
        if t in ("Min", "Max", "Fmod"):
            return t, sub(r), sub(r)
        if t in ("Abs", "Ceil", "Floor", "Frac", "SquareRoot", "Periodic"):
            return t, sub(r)
        raise ParseError(f"uniform expression {t}")

    def programs(self, keys: list, progress=None, forward=frozenset(), kind="mesh") -> dict:
        """Load base-pass programs for many materials, one cache object at a time."""
        index = self.load_index()
        by_obj: dict = {}
        for k in keys:
            if k in index:
                by_obj.setdefault(index[k][0], []).append(k)
        out = {}
        for n, (i, ks) in enumerate(sorted(by_obj.items())):
            data = self._object(i)
            shaders = {g: (a, b) for kind, g, a, b in self._records(data) if kind == "shader"}
            for k in ks:
                try:
                    meshes, sets, _ = self.read_map(data, *index[k][1:])
                except ParseError:
                    continue
                for vf in FACTORIES[kind]:
                    own = meshes.get(vf, {})
                    # Particles have no baked light, so the forward variant does not exist for them.
                    g = own.get(FORWARD_SHADER, own.get(PIXEL_SHADER)) if k in forward else own.get(PIXEL_SHADER)
                    if g in shaders:
                        a, b = shaders[g]
                        size = struct.unpack_from("<i", data, a + 54)[0]
                        out[k] = p = Program(data[a + 58:a + 58 + size], data[a + 58 + size:b], *sets[:4], particle="Particle" in vf or "LensFlare" in vf, factory=vf, unlit=k in forward and FORWARD_SHADER not in own)
                        if not p.particle:
                            code = lambda name: _code(data, shaders, own.get(name))
                            used = FORWARD_SHADER if g == own.get(FORWARD_SHADER) and k in forward else PIXEL_SHADER
                            p.painted = paints(code(_partner(used)))
                            if g := code(LIT_SHADER):
                                p.lit = *g, paints(code(_partner(LIT_SHADER)))
                        # sprites and ribbons move alike; the ribbon program takes corners that are already placed
                        own = [] if "LensFlare" in vf else [vf] if "Particle" not in vf else [f for f in FACTORIES["trail"][:2] if f in meshes]
                        g = meshes[own[0]].get(VERTEX_SHADER) if own else None
                        if g in shaders:
                            a, b = shaders[g]
                            size = struct.unpack_from("<i", data, a + 54)[0]
                            p.vertex = data[a + 58:a + 58 + size], data[a + 58 + size:b], sets[4], sets[5], own[0]
                        break
            if progress:
                progress((n + 1) / len(by_obj))
        self._chunk = (None, b"")
        return out
