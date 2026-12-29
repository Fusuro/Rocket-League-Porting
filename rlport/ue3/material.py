"""Material and MaterialInstanceConstant parsing with full parent inheritance."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..core.library import Library, Ref
from ..core.reader import ParseError, Reader
from ..shader.cache import key as shader_key
from .properties import object_props

CHANNELS = ("DiffuseColor", "EmissiveColor", "SpecularColor", "SpecularPower", "Normal", "Opacity", "OpacityMask")


@dataclass
class Resource:
    guid: bytes
    textures: list            # object references
    static_guid: bytes | None
    switches: list
    masks: list


@dataclass
class MaterialInfo:
    path: str
    base: str
    blend: str = "BLEND_Opaque"
    lighting: str = "MLM_Phong"
    two_sided: bool = False
    clip: float = 0.3333
    scalars: dict = field(default_factory=dict)
    vectors: dict = field(default_factory=dict)
    tex_params: dict = field(default_factory=dict)     # name -> Ref
    switches: dict = field(default_factory=dict)
    textures: list = field(default_factory=list)       # compiled texture list, Refs or None
    connected: list = field(default_factory=list)
    moves: bool = False                                # vertices displaced by the material
    key: tuple | None = None


def read_resource(pkg, r: Reader, is_instance: bool) -> Resource | None:
    """First (highest quality) FMaterialResource after the properties."""
    if r.remaining() < 44:
        return None
    r.skip(4)                                    # quality mask
    if r.count(64):                              # compile errors
        return None
    r.skip(12 * r.count(4096))                   # texture dependency map
    r.skip(4)
    guid = r.bytes(16)
    r.skip(4)                                    # texture coordinate count
    textures = [r.i32() for _ in range(r.count(256))]
    res = Resource(guid, textures, None, [], [])
    if is_instance:
        r.skip(24)                               # shader usage flags
        r.skip(16 * r.count(256))                # texture lookups
        r.skip(16)
        res.static_guid = r.bytes(16)
        for _ in range(r.count(4096)):
            n = pkg.fname(r)
            res.switches.append((n, r.ints(2)[0]))
            r.skip(16)
        for _ in range(r.count(4096)):
            n = pkg.fname(r)
            res.masks.append((n, r.ints(5)[:4]))
            r.skip(16)
    return res


def read_material(lib: Library, ref: Ref) -> MaterialInfo:
    info = MaterialInfo(ref.path, ref.path)
    cur, depth, found = ref, 0, None
    overrides: dict = {}
    while cur is not None and depth < 16:
        depth += 1
        props, r = object_props(cur.pkg, cur.export)
        for k in ("BlendMode", "LightingModel", "TwoSided", "OpacityMaskClipValue"):
            if k in props:
                overrides.setdefault(k, props[k])
        inst = cur.cls != "Material"
        for group, dst in (("ScalarParameterValues", info.scalars), ("VectorParameterValues", info.vectors)):
            for x in props.get(group) or []:
                if isinstance(x, dict) and "ParameterName" in x:
                    dst.setdefault(x["ParameterName"].lower(), x.get("ParameterValue", 0.0 if dst is info.scalars else (0, 0, 0, 1)))
        for x in props.get("TextureParameterValues") or []:
            if isinstance(x, dict) and x.get("ParameterValue"):
                t = lib.resolve(cur.pkg, x["ParameterValue"])
                if t:
                    info.tex_params.setdefault(x["ParameterName"].lower(), t)
        if found is None and (not inst or props.get("bHasStaticPermutationResource")):
            try:
                res = read_resource(cur.pkg, r, inst)
            except ParseError:
                res = None
            if res:
                found = res
                info.textures = [lib.resolve(cur.pkg, t) for t in res.textures]
                info.switches = {n: bool(v) for n, v in res.switches}
                info.key = shader_key(res.static_guid or res.guid, res.switches, res.masks)
        if not inst:
            info.base = cur.path
            info.moves = isinstance(props.get("WorldPositionOffset"), dict) and "Expression" in props["WorldPositionOffset"]
            info.connected = [c for c in CHANNELS if isinstance(props.get(c), dict) and "Expression" in props[c]]
            break
        parent = props.get("Parent")
        cur = lib.resolve(cur.pkg, parent) if parent else None
    for own, dst in (("scalars", info.scalars), ("vectors", info.vectors), ("textures", info.tex_params)):
        dst.update(getattr(ref, own, {}))        # values set on this one copy
    info.blend = overrides.get("BlendMode", info.blend)
    info.lighting = overrides.get("LightingModel", info.lighting)
    info.two_sided = bool(overrides.get("TwoSided", False))
    info.clip = overrides.get("OpacityMaskClipValue", info.clip)
    return info
