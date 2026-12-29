"""Collects everything placed in an arena: persistent level plus streamed sub-levels."""
from __future__ import annotations

import collections
import re
import struct
from dataclasses import dataclass, field

import numpy as np

from ..core.library import Library, Props, Ref
from ..core.package import Package
from ..core.reader import ParseError, Reader
from ..ue3.lightmap import LightMap1D, LightMap2D, read_component_lighting
from ..ue3.properties import ObjRef, RawArray, object_props
from .effects import EffectReader, refs as effect_refs
from .motion import Movers
from .transform import compose, from_planes, srgb_to_linear, to_blender

MESH_COMPONENTS = {"StaticMeshComponent", "InteractiveFoliageComponent", "StaticMeshComponent_TA", "InstancedStaticMeshComponent"}
LIGHTS = {
    "PointLightComponent": "POINT", "SpotLightComponent": "SPOT", "DirectionalLightComponent": "SUN",
    "DominantDirectionalLightComponent": "SUN", "DominantSpotLightComponent": "SPOT", "DominantPointLightComponent": "POINT",
}
UNSUPPORTED = {
        "LensFlareComponent": "lens flares", "DecalComponent": "projected decals", "ModelComponent": "BSP geometry",
    "SplineComponent": "splines", "CarMeshComponent_TA": "vehicle meshes", "HeightFogComponent": "legacy height fog",
}
IGNORED = {
    "CylinderComponent", "BrushComponent", "DynamicLightEnvironmentComponent", "AudioComponent", "AkPlaySoundComponent",
    "ParticleLightEnvironmentComponent", "SpriteComponent", "ArrowComponent", "WindDirectionalSourceComponent",
    "SceneCaptureCubeMapComponent", "DrawLightRadiusComponent", "DrawLightConeComponent", "DrawSphereComponent",
}


# Flat stand-in for the pitch that the game only shows far away, under the real blades.
GRASS_LOD = re.compile(r"grass\w*lod|lod\w*grass", re.I)
SKELETAL = {"SkeletalMeshComponent", "SkeletalMeshComponent_TA", "SkeletalMeshComponentMAT"}
PARTICLES = {"ParticleSystemComponent", "ParticleSystemComponent_TA"}


@dataclass
class Placed:
    name: str
    level: str
    category: str
    mesh: Ref
    materials: list            # Ref or None per slot
    matrix: list
    hidden: bool
    two_sided_shadow: bool
    cast_shadow: bool
    sort: int
    parent: str
    max_draw: float
    lightmap: object = None    # LightMap1D / LightMap2D with refs resolved
    lm_refs: tuple = ()
    colors: object = None
    instances: list = field(default_factory=list)
    lm_biases: list = field(default_factory=list)      # place of every instance in the lightmap
    channels: list = field(default_factory=list)
    mover: str | None = None   # what carries this object around
    pose: dict | None = None   # skeletal animation: {"component", "sets", "clips"...}
    # Items only: when it shows, which bone carries it, and its part in the car.
    show: list | None = None
    state: str | None = None
    attach: str | None = None
    group: str = ""
    wheel: str | None = None
    spinner: str | None = None
    bend: bool = False


@dataclass
class Scene:
    name: str
    levels: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    lights: list = field(default_factory=list)
    fogs: list = field(default_factory=list)
    sky: list = field(default_factory=list)
    captures: list = field(default_factory=list)
    effects: list = field(default_factory=list)      # placed particle systems
    fx: object = None                                # EffectReader holding their definitions
    movers: object = None
    world: dict = field(default_factory=dict)
    skipped: collections.Counter = field(default_factory=collections.Counter)
    car: dict | None = None
    arrays: dict = field(default_factory=dict)       # samples that ``car`` refers to
    one_shot: bool = False
    timeline: float = 0.0      # seconds, for things that play once
    notes: list = field(default_factory=list)       # what was staged rather than read
    problems: list = field(default_factory=list)


def level_actors(pkg: Package) -> list:
    """Actor list from the Level object itself, so deleted or orphaned exports
    are not placed."""
    for e in pkg.exports:
        if e.class_name == "Level" and e.name == "PersistentLevel":
            _, r = object_props(pkg, e)
            r.skip(4)
            refs = [r.i32() for _ in range(r.count(1 << 20))]
            return [pkg.exports[i - 1] for i in refs if 0 < i <= len(pkg.exports)]
    return []


def sublevels(lib: Library, pkg: Package) -> list:
    out = []
    for e in pkg.exports:
        if e.class_name.startswith("LevelStreaming"):
            d = lib.own_props(Ref(pkg, e))
            n = d.get("PackageName")
            if n and n != "None":
                out.append((n, e.class_name, d.get("Offset", (0.0, 0.0, 0.0))))
    return out


def _category(actor: str, mesh: str, cls: str) -> str:
    s = f"{actor}.{mesh}".lower()
    rules = (
        ("Boost Pads", ("boostpad", "boostpill", "pickup")), ("Goals", ("goal",)),
        ("Skybox", ("sky", "skydome", "clouds")), ("Foliage", ("tree", "grass_sprite", "bush", "foliage", "plant", "ivy", "fern")),
        ("Crowd", ("crowd", "spectator")),
        ("Field", ("field", "floor", "ground", "grass", "wall", "ceiling", "cage", "forcefield", "sideline", "curve", "ramp")),
        ("Lights and Glows", ("light", "glow", "lamp", "flare", "beam")),
        ("Signs and Adverts", ("advert", "banner", "billboard", "sign", "screen", "scoreboard")),
        ("Background", ("building", "city", "mountain", "terrain", "skyline", "background", "road", "bridge", "house")),
        ("Stadium", ("stadium", "stand", "seat", "roof", "truss", "tower", "arch", "beam", "frame")),
    )
    if cls == "GroundStaticMeshActor_TA" or "groundmesh" in s:
        return "Field"
    for name, keys in rules:
        if any(k in s for k in keys):
            return name
    return "Props"


class Extractor:
    def __init__(self, lib: Library, log=lambda level, msg: None, scripted: bool = False):
        self.lib, self.log, self.scripted, self.mover = lib, log, scripted, None

    def run(self, package: str, progress=lambda f, msg: None) -> Scene:
        sc = Scene(package)
        sc.fx, sc.movers = EffectReader(self.lib, sc.problems), Movers(self.lib)
        queue, seen = [(package, (0.0, 0.0, 0.0), "persistent")], set()
        while queue:
            name, offset, kind = queue.pop(0)
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            progress(0.0, f"Reading level {name}")
            try:
                pkg = self.lib.package(name)
            except (OSError, ParseError) as ex:
                if kind == "persistent":
                    raise
                sc.problems.append(f"Sub-level {name}: {ex}")
                self.log("warning", f"Sub-level {name}: {ex}")
                continue
            sc.levels.append({"name": pkg.name, "kind": kind})
            subs = sublevels(self.lib, pkg)
            scripted = sum(cls == "LevelStreamingKismet" for _, cls, _ in subs)
            for n, cls, off in subs:
                # Loaded by script for one situation only: lessons, or one of the
                # many alternative menu backdrops.
                if cls == "LevelStreamingKismet" and not self.scripted and (n.lower().startswith("tutorial") or scripted > 12):
                    sc.levels.append({"name": n, "kind": "not loaded by default"})
                    continue
                queue.append((n, tuple(a + b for a, b in zip(offset, off)), cls))
            sc.movers.level(pkg)
            self._level(sc, pkg, offset, kind)
        self._far_grass(sc)
        self._repeated_pads(sc)
        for what, n in sc.movers.notes.items():
            sc.skipped[what] += n
        for what, n in sc.fx.unsupported.items():
            sc.skipped[f"particle feature {what}"] += n
        return sc

    @staticmethod
    def _far_grass(sc: Scene) -> None:
        """Hide the low-detail pitch where the arena also has the real grass."""
        flat, real = [], 0
        for o in sc.objects:
            mesh, mats = o.mesh.export.name, [m.export.name for m in o.materials if m]
            if GRASS_LOD.search(mesh) or mats and all(GRASS_LOD.search(m) for m in mats):
                flat.append(o)
            elif any("groomed" in m.lower() or "grass_3d" in m.lower() for m in mats):
                real += 1
        if real >= 8:
            for o in flat:
                o.hidden = True

    @staticmethod
    def _repeated_pads(sc: Scene) -> None:
        """Some arenas place the same boost pad twice in the same spot: keep one."""
        seen = collections.defaultdict(list)
        for o in sc.objects:
            if o.category != "Boost Pads" or o.hidden or o.mover is not None:
                continue
            at = np.asarray(o.matrix, float).reshape(-1, 4)[:3, 3]
            same = seen[o.mesh.path, tuple(m.path if m else "" for m in o.materials)]
            if any(np.abs(at - q).max() < 0.1 for q in same):        # metres; a pad is over one metre wide
                o.hidden = True
                sc.skipped["boost pad repeated in the same place (hidden)"] += 1
            else:
                same.append(at)

    def _level(self, sc: Scene, pkg: Package, offset, kind) -> None:
        shift = compose(offset)
        actors = level_actors(pkg)
        for a in actors:
            if a.class_name in ("InterpActor", "DynamicSMActor_Spawnable", "SkeletalMeshActor", "SkeletalMeshActorMAT"):
                sc.movers.spinning(Ref(pkg, a), self.lib.props(Ref(pkg, a)))
        for a in actors:
            try:
                self._actor(sc, pkg, Ref(pkg, a), shift)
            except (ParseError, struct.error, IndexError) as ex:
                sc.problems.append(f"{pkg.name}.{a.name}: {ex}")
                self.log("warning", f"{pkg.name}.{a.name}: {ex}")

    def _actor(self, sc: Scene, pkg: Package, ref: Ref, shift, depth: int = 0) -> None:
        p = self.lib.props(ref)
        cls = ref.cls
        if cls == "WorldInfo" and not sc.world:
            sc.world = self._world(p)
            return
        world = compose(p.get("Location", (0, 0, 0)), p.get("Rotation", (0, 0, 0)), p.get("DrawScale", 1.0),
                        p.get("DrawScale3D", (1, 1, 1)), p.get("PrePivot", (0, 0, 0))) @ shift
        hidden = bool(p.get("bHidden", False))
        self.mover = self._carrier(sc, ref)
        if cls == "SceneCaptureCubeMapActor":
            comp = p.obj("SceneCapture")
            cp = self.lib.props(comp) if comp else None
            target, chain = (cp.obj("TextureTarget"), cp.obj("PostProcess")) if cp else (None, None)
            blur = 0.0
            raw = self.lib.own_props(chain).get("Effects") if chain else None
            for i in struct.unpack(f"<{raw.count}i", raw.data) if isinstance(raw, RawArray) else ():
                e = self.lib.resolve(chain.pkg, i)
                if e and "Bloom" in e.cls:
                    q = self.lib.props(e)
                    blur = q.get("BlurKernelSize", 16.0) * q.get("MinBlurAmount", 0.0)
            sc.captures.append({"location": to_blender(world)[3::4][:3], "level": pkg.name, "target": target.path if target else None,
                                "size": self.lib.props(target).get("SizeX", 256) if target else 256, "blur": blur, "near": cp.get("NearPlane", 20.0) if cp else 20.0})
            return
        comps, seen = [], set()
        for key in ("Components", "StaticMeshComponents", "LightComponents"):
            comps += p.objs(key)
        for key in ("StaticMeshComponent", "LightComponent", "Component", "InstancedStaticMeshComponents"):
            c = p.obj(key) if not key.endswith("s") else None
            if c:
                comps.append(c)
        # Collection actors list their children only as exports.
        if cls.endswith("CollectionActor") or cls == "InstancedFoliageActor":
            comps += [Ref(pkg, e) for e in pkg.exports if e.outer == ref.export.index + 1]
        placed = self._collected_lights(ref) if cls == "StaticLightCollectionActor" else {}
        for c in comps:
            if c is None or c.key in seen:
                continue
            seen.add(c.key)
            m = placed[c.export.index] @ shift if c.export.index in placed else world
            self._component(sc, pkg, ref, c, m, hidden, None if placed else shift)
        if cls == "VehiclePickup_Boost_TA" and depth == 0 and not p.obj("FXActor"):
            self._pickup(sc, pkg, ref, p, world)

    def _carrier(self, sc: Scene, ref: Ref) -> str | None:
        """Name of the moving actor this one is, or is attached to."""
        cur, seen = ref, set()
        while cur is not None and cur.key not in seen and len(seen) < 8:
            seen.add(cur.key)
            name = Movers.name(cur)
            if "move" in sc.movers.out.get(name, ()):
                return name
            cur = self.lib.props(cur).obj("Base")
        return None

    @staticmethod
    def _collected_lights(ref: Ref) -> dict:
        """Light collectors store one plain 4x4 matrix per light after their
        properties, in the order of the LightComponents array."""
        d, r = object_props(ref.pkg, ref.export)
        v = d.get("LightComponents")
        if not isinstance(v, RawArray) or r.remaining() < 64 * v.count:
            return {}
        ids = struct.unpack(f"<{v.count}i", v.data)
        mats = np.frombuffer(r.bytes(64 * v.count), "<f4").reshape(-1, 4, 4).astype(float)
        return {i - 1: m for i, m in zip(ids, mats) if i > 0}

    def _pickup(self, sc, pkg, ref, p: Props, world) -> None:
        """Boost pads spawn their meshes from an effect archetype at runtime."""
        fx = p.obj("FXActorArchetype") or p.obj("FXActorTemplate")
        if fx is None:
            for q, d in p.chain:
                for v in d.values():
                    if isinstance(v, ObjRef) and v and "FXActor" in q.object_class(v.index):
                        fx = self.lib.resolve(q, v)
                        break
                if fx:
                    break
        if fx is None:
            return
        fp = self.lib.props(fx)
        local = compose(rot=fp.get("Rotation", (0, 0, 0)), scale=fp.get("DrawScale", 1.0), scale3=fp.get("DrawScale3D", (1, 1, 1)))
        comps = [c for c in fp.objs("Components") if c]
        comps += [Ref(fx.pkg, e) for e in fx.pkg.exports if e.outer == fx.export.index + 1 and e.class_name in MESH_COMPONENTS | PARTICLES]
        seen = set()
        for c in comps:
            if c.key not in seen:
                seen.add(c.key)
                self._component(sc, pkg, ref, c, local @ world, False, None)

    def _capture_only(self, actor: Ref) -> bool:
        """Glow cards on this layer are only drawn while reflections are captured."""
        return "cubemapvisibleonly" in str(self.lib.props(actor).get("Layer", "")).lower()

    def _component(self, sc, pkg, actor: Ref, c: Ref, world, hidden, shift) -> None:
        cls = c.cls
        if cls in IGNORED:
            return
        if cls in MESH_COMPONENTS:
            return self._mesh(sc, pkg, actor, c, world, hidden)
        if cls in SKELETAL:
            return self._skeletal(sc, pkg, actor, c, world, hidden)
        p = self.lib.props(c)
        if cls in PARTICLES:
            return self._particles(sc, pkg, actor, c, p, world, hidden)
        if cls in LIGHTS:
            return self._light(sc, pkg, actor, c, p, world, shift)
        if cls in ("SkyLightComponent", "SkyLightVolumeComponent_TA"):
            if cls == "SkyLightComponent":
                sc.sky.append({
                    "name": actor.export.name, "enabled": bool(p.get("bEnabled", True)),
                    "upper": srgb_to_linear(p.get("LightColor", (255, 255, 255, 0))), "upper_brightness": p.get("Brightness", 1.0),
                    "lower": srgb_to_linear(p.get("LowerColor", (255, 255, 255, 0))), "lower_brightness": p.get("LowerBrightness", 0.0),
                    "channels": {k: bool(v) for k, v in p.struct("LightingChannels").items()}, "level": pkg.name})
            return
        if cls == "ExponentialHeightFogComponent":
            sc.fogs.append({
                "name": actor.export.name, "enabled": bool(p.get("bEnabled", True)), "level": pkg.name,
                "height": p.get("FogHeight", float(world[3, 2])), "density": p.get("FogDensity", 0.02),
                "falloff": p.get("FogHeightFalloff", 0.2), "max_opacity": p.get("FogMaxOpacity", 1.0),
                "start": p.get("StartDistance", 0.0), "terminator": p.get("LightTerminatorAngle", 45.0),
                "opposite": srgb_to_linear(p.get("OppositeLightColor", (177, 208, 255, 0))), "opposite_brightness": p.get("OppositeLightBrightness", 0.2),
                "inscatter": srgb_to_linear(p.get("LightInscatteringColor", (245, 212, 41, 0))), "inscatter_brightness": p.get("LightInscatteringBrightness", 1.0)})
            return
        sc.skipped[UNSUPPORTED.get(cls, cls)] += 1

    def _particles(self, sc, pkg, actor: Ref, c: Ref, p: Props, world, hidden) -> None:
        t = p.obj("Template")
        if t is None or hidden or p.get("HiddenGame") or not p.get("bAutoActivate", True):
            return
        if actor.cls in ("FXActor_TA", "VehiclePickup_Boost_TA"):      # only what the effect shows at rest
            keep, a = None, actor
            while a is not None and keep is None:
                for x in self.lib.props(a).get("Attachments") or []:
                    q = self.lib.resolve(a.pkg, x.get("Component")) if isinstance(x, dict) else None
                    if q is not None and self.lib.props(q).obj("Template") and self.lib.props(q).obj("Template").path == t.path:
                        on = [a.pkg.object_path(i) if i else "" for i in effect_refs(x.get("AttachAny"))]
                        keep = not on or any(n.endswith("Spawned") for n in on)
                        break
                a = self.lib.parent_of(a)
                if a is not None and a.export.name.startswith("Default__"):
                    break
            if keep is False:
                return
        sc.effects.append({"name": t.export.name, "system": sc.fx.system(t), "actor": actor.export.name, "level": pkg.name, "category": _category(actor.export.name, t.path, actor.cls),
                           "matrix": self._local(p) @ world, "params": sc.fx.parameters(p.get("InstanceParameters")), "mover": self.mover})

    def _skeletal(self, sc, pkg, actor: Ref, c: Ref, world, hidden) -> None:
        p = self.lib.props(c)
        mesh = p.obj("SkeletalMesh")
        if mesh is None or mesh.cls != "SkeletalMesh":
            return
        name = Movers.name(actor)
        anim = sc.movers.out.get(name, {}).get("anim")
        if anim is None:
            node = p.obj("Animations") or p.obj("AnimTreeTemplate")
            for n in ([node] if node else []) + ([Ref(node.pkg, e) for e in node.pkg.exports if node and e.outer == node.export.index + 1 and e.class_name.startswith("AnimNodeSequence")] if node else []):
                np_ = self.lib.props(n)
                clip = str(np_.get("AnimSeqName", "None"))
                if clip != "None" and (np_.get("bPlaying", False) or p.get("AnimTreeTemplate")):
                    loop = bool(np_.get("bLooping", False)) or p.obj("AnimTreeTemplate") is not None      # idle trees never stop
                    anim = {"start": 0.0, "length": 0.0, "loop": loop, "rate": np_.get("Rate", 1.0), "sets": [], "clips": [{"name": clip, "at": 0.0, "from": 0.0, "to": 0.0, "rate": np_.get("Rate", 1.0), "loop": loop}]}
                    break
        if anim is not None:
            own = [self.lib.resolve(p.chain[0][0], i) for q, d in p.chain[:3] for i in effect_refs(d.get("AnimSets"))]
            anim = {**anim, "sets": [*anim["sets"], *(x for x in own if x and x.cls == "AnimSet")]}
        m = self._local(p) @ world
        sc.objects.append(Placed(
            name=actor.export.name, level=pkg.name, category=_category(actor.export.name, mesh.path, actor.cls), mesh=mesh, materials=p.objs("Materials"),
            matrix=to_blender(m), hidden=hidden or bool(p.get("HiddenGame", False)), two_sided_shadow=False, cast_shadow=bool(p.get("CastShadow", True)),
            sort=p.get("TranslucencySortPriority", 0), parent=actor.export.name, max_draw=p.get("MaxDrawDistance", 0.0), mover=self.mover, pose=anim,
            channels=[k for k, v in p.struct("LightingChannels").items() if v and k != "bInitialized"]))

    def _local(self, p: Props):
        return compose(p.get("Translation", (0, 0, 0)), p.get("Rotation", (0, 0, 0)), p.get("Scale", 1.0), p.get("Scale3D", (1, 1, 1)))

    def _mesh(self, sc, pkg, actor: Ref, c: Ref, world, hidden) -> None:
        p = self.lib.props(c)
        mesh = p.obj("StaticMesh")
        if mesh is None:
            return
        if mesh.cls != "StaticMesh":
            sc.problems.append(f"{actor.path}: mesh reference is a {mesh.cls}")
            return
        base = world.copy()
        if p.get("AbsoluteTranslation"):
            base[3, :3] = 0
        if p.get("AbsoluteRotation") or p.get("AbsoluteScale"):
            t = base[3].copy()
            base = np.eye(4)
            base[3] = t
        m = self._local(p) @ base
        instances, biases = [], []
        lightmap = colors = None
        refs = ()
        try:
            _, r = object_props(c.pkg, c.export)
            lms, cols = read_component_lighting(r)
            lightmap = lms[0] if lms else None
            colors = cols[0] if cols else None
            if c.cls == "InstancedStaticMeshComponent" and r.remaining() >= 8:
                size, n = r.i32(), r.count(1 << 20)
                if n and size >= 64:
                    raw = np.frombuffer(r.bytes(size * n), "<f4").reshape(n, size // 4)
                    instances = [to_blender(x[:16].reshape(4, 4).astype(float) @ m) for x in raw]
                    if isinstance(lightmap, LightMap2D) and size >= 72:     # the component's own value is left uninitialised
                        biases = raw[:, 16:18].astype(float).tolist()
        except ParseError as ex:
            sc.problems.append(f"{c.path}: baked lighting not readable ({ex})")
        if isinstance(lightmap, LightMap2D):
            refs = (self.lib.resolve(c.pkg, lightmap.average), self.lib.resolve(c.pkg, lightmap.directional))
            if None in refs:
                lightmap, refs = None, ()
        mats = p.objs("Materials")
        name = c.export.name if actor.cls.endswith("CollectionActor") else actor.export.name
        sc.objects.append(Placed(
            name=name, level=pkg.name, category="Reflection capture only" if self._capture_only(actor) else _category(name, mesh.path, actor.cls), mesh=mesh, materials=mats,
            matrix=to_blender(m), hidden=hidden or bool(p.get("HiddenGame", False)),
            two_sided_shadow=bool(p.get("bCastShadowAsTwoSided", False)), cast_shadow=bool(p.get("CastShadow", True)),
            sort=p.get("TranslucencySortPriority", 0), parent=actor.export.name, max_draw=p.get("MaxDrawDistance", 0.0),
            lightmap=lightmap, lm_refs=refs, colors=colors, instances=instances, lm_biases=biases, mover=self.mover,
            channels=[k for k, v in p.struct("LightingChannels").items() if v and k != "bInitialized"]))

    def _light(self, sc, pkg, actor, c, p: Props, world, shift) -> None:
        cached = p.own("CachedParentToWorld")
        m = from_planes(cached) @ shift if cached and shift is not None else world
        local = compose(p.get("Translation", (0, 0, 0)))
        m = local @ m
        lm = p.struct("LightmassSettings")
        sc.lights.append({
            "name": c.export.name if actor.cls.endswith("CollectionActor") else actor.export.name,
            "type": LIGHTS[c.cls], "level": pkg.name, "matrix": to_blender(m),
            "color": srgb_to_linear(p.get("LightColor", (255, 255, 255, 0))), "brightness": p.get("Brightness", 1.0),
            "enabled": bool(p.get("bEnabled", True)), "radius": p.get("Radius", 1024.0), "falloff": p.get("FalloffExponent", 2.0),
            "inner": p.get("InnerConeAngle", 0.0), "outer": p.get("OuterConeAngle", 44.0),
            "shadows": bool(p.get("CastShadows", True)), "source_radius": lm.get("LightSourceRadius", 100.0), "source_angle": lm.get("LightSourceAngle", 1.0),
            "baked": bool(p.get("bHasLightEverBeenBuiltIntoLightMap", False)),
            "channels": {k: bool(v) for k, v in p.struct("LightingChannels").items()},
            "light_shafts": bool(p.get("bRenderLightShafts", False))})

    def _world(self, p: Props) -> dict:
        def clean(d):
            return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items() if isinstance(v, (int, float, bool, str, tuple))}
        pp = p.struct("DefaultPostProcessSettings")
        chain = p.obj("WorldPostProcessChain")
        effects = []
        if chain:
            raw = self.lib.own_props(chain).get("Effects")
            ids = struct.unpack(f"<{raw.count}i", raw.data) if isinstance(raw, RawArray) else []
            for i in ids:
                e = self.lib.resolve(chain.pkg, i)
                if e:
                    ep = self.lib.props(e)
                    merged = {}
                    for _, d in reversed(ep.chain):
                        merged.update(clean(d))
                    effects.append({"class": e.cls, **{k: v for k, v in merged.items() if not k.startswith(("Node", "Draw", "OutDraw", "InDraw"))}})
        return {"post_process": clean(pp), "chain": chain.path if chain else None, "effects": effects,
                "lightmass": clean(p.struct("LightmassSettings"))}
