"""Garage items: the product catalogue, and scenes put together from products.

A scene built here has the same form as an arena's, so the exporter, the preview
and the Blender importer treat a car, a boost or a goal explosion like any map."""
from __future__ import annotations

import collections
import json
import os
import re
import struct

import numpy as np

from ..core import toga
from ..core.library import Library, Ref
from ..core.package import is_locked
from ..core.reader import ParseError
from ..ue3.material import read_material
from ..ue3.properties import ObjRef, RawArray, object_props
from ..ue3.skeletalmesh import read_skeletal_mesh
from ..ue3.staticmesh import read_static_mesh
from .effects import EffectReader, refs
from .extract import Extractor, Placed, Scene
from .motion import Movers
from .names import BODIES, NOT_ITEMS
from .transform import compose, rotation, to_blender

SLOTS = {"Body": "body", "Skin": "skin", "Wheels": "wheels", "Boost": "boost", "Hat": "hat", "Antenna": "antenna",
         "PaintFinish": "finish", "CustomFinish": "finish", "GoalExplosion": "explosion"}
SOCKETS = ("HatSocket", "FrontSocket", "AntennaSocket", "Underglow", "chassis_jnt")
SOCKET_NAMES = ("PAS_Hat", "PAS_Front", "PAS_Antenna", "PAS_UnderGlow", "PAS_Root")
VARIANTS = ("Primary", "LightAccent", "DarkAccent", "Emissive", "DeEmissive", "Complementary", "Balanced", "Tertiary", "Additive", "Unused3", "Unused4", "Unused5")
WHEELS = ("FL", "FR", "BL", "BR")
CATALOGUE_VERSION = 4
SPEEDS = {"drive": 1410.0, "boost": 2300.0, "supersonic": 2300.0}      # cm/s: the fastest a car drives without and with boost
CAR_STATES = {"Spawned": "idle", "Boost": "boost", "SuperSonic": "supersonic", "Throttling": "drive"}
FPS = 30


def shown_in(x: dict, states: dict) -> str | None:
    """When an effect part shows: a state, "a|b" for any of them, "a&b" for all. None when never."""
    need = [n.split(".")[-1] for n in x["all"] if not n.endswith(".Painted")]
    if any(n not in states for n in need):
        return None                                 # also waits for something that is not shown here
    if need:
        return "&".join(dict.fromkeys(s for n in need if (s := states[n]) != "idle")) or "idle"
    on = [n.split(".")[-1] for n in x["on"] if n and not n.endswith(".Painted")]
    if not on:
        return states.get("")
    got = list(dict.fromkeys(states[n] for n in on if n in states))
    return "idle" if "idle" in got else "|".join(got) or None


class Variant(Ref):
    """A material with some parameters replaced, as the game does per car."""
    __slots__ = ("tag", "scalars", "vectors", "textures")

    def __init__(self, ref: Ref, tag: str, scalars=None, vectors=None, textures=None):
        super().__init__(ref.pkg, ref.export)
        self.tag = tag
        self.scalars, self.vectors, self.textures = dict(getattr(ref, "scalars", {})), dict(getattr(ref, "vectors", {})), dict(getattr(ref, "textures", {}))
        for own, new in ((self.scalars, scalars), (self.vectors, vectors), (self.textures, textures)):
            own.update({k.lower(): v for k, v in (new or {}).items()})

    @property
    def path(self) -> str:
        return f"{super().path}#{self.tag}"


def names(ref: Ref, raw) -> list:
    """Entries of a cooked name array."""
    if not isinstance(raw, RawArray):
        return []
    out = []
    for i in range(raw.count):
        n, k = struct.unpack_from("<ii", raw.data, 8 * i)
        out.append(ref.pkg.names[n] + (f"_{k - 1}" if k else ""))
    return out


def title(name: str) -> str:
    """Readable form of an internal product name. The shop name is not in the files."""
    s = re.sub(r"^(body|skin|wheel|boost|explosion|hat|antenna|paintfinish)_", "", name, flags=re.I)
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s.replace("_", " "))
    return " ".join(w if w.isupper() or any(c.isdigit() for c in w) else w[:1].upper() + w[1:] for w in s.split())


# -- catalogue -------------------------------------------------------------
class Products:
    def __init__(self, lib: Library):
        self.lib, self.pkg = lib, lib.package("TAGame")
        db = lib.find("ProductsDB.ProductsDB") or next(Ref(self.pkg, e) for e in self.pkg.exports if e.class_name == "ProductDatabase_TA" and e.name == "ProductsDB")
        self.ids = refs(lib.own_props(db).get("Products_New"))
        self.by_name = {}
        for i, x in enumerate(self.ids):
            if x > 0:
                self.by_name.setdefault(self.pkg.exports[x - 1].name.lower(), i)

    def product(self, ident) -> Ref:
        if isinstance(ident, str):
            if ident.lower() not in self.by_name:
                raise ParseError(f"the game has no product called {ident}")
            ident = self.by_name[ident.lower()]
        return Ref(self.pkg, self.pkg.exports[self.ids[ident] - 1])

    def asset(self, ident) -> Ref:
        p = self.lib.own_props(self.product(ident))
        path, package = str(p.get("AssetPath", "")), str(p.get("AssetPackageName", ""))
        pk = self.lib.package(package + "_SF" if self.lib.has(package + "_SF") else package)
        r = self.lib.find(path, pk)
        if r is None:
            raise ParseError(f"{path} is not in {package}")
        if not r.cls.startswith("ProductAsset"):        # its effect can carry the same name
            e = next((e for e in r.pkg.exports if e.class_name.startswith("ProductAsset") and e.name.lower() == r.export.name.lower()), None)
            r = Ref(r.pkg, e) if e else r
        return r

    def paints(self) -> list:
        db = self.lib.find("ProductPaint.PaintDB") or next(Ref(self.pkg, e) for e in self.pkg.exports if e.class_name == "PaintDatabase_TA" and e.name == "PaintDB")
        return [self.lib.resolve(self.pkg, x) for x in refs(self.lib.own_props(db).get("Paints"))]

    def palette(self, name: str) -> dict:
        p = self.lib.own_props(self.lib.find(f"CarColors.{name}"))
        raw = p["Colors"]
        c = np.frombuffer(raw.data, "<f4").reshape(-1, 4)[:, :3]
        return {"columns": p.get("HueCount", 10), "default": p.get("DefaultId", 0), "colors": [[round(float(v), 4) for v in x] for x in c]}

    def catalogue(self, progress=lambda f, m: None) -> dict:
        items, lib = [], self.lib
        shop = toga.products()
        locked: dict = {}
        for i, x in enumerate(self.ids):
            if x <= 0:
                continue
            r = Ref(self.pkg, self.pkg.exports[x - 1])
            p = lib.own_props(r)
            slot = lib.resolve(self.pkg, p.get("Slot"))
            kind = SLOTS.get(slot.export.name if slot else "")
            package = str(p.get("AssetPackageName", ""))
            if not kind or p.get("bPack") or not package or package == "None" or any(w in r.export.name.lower() for w in NOT_ITEMS):
                continue
            if i % 200 == 0:
                progress(i / len(self.ids), f"Product {r.export.name}")
            f = package + "_SF"
            if f.lower() not in locked:
                locked[f.lower()] = "missing"
                if lib.has(f):
                    try:
                        locked[f.lower()] = "locked" if is_locked(os.path.join(lib.cooked, lib.files[f.lower()])) else "ok"
                    except (ParseError, OSError):
                        locked[f.lower()] = "unreadable"
            d = {"id": i, "name": r.export.name, "title": shop.get(i) or BODIES.get(i) or title(r.export.name), "kind": kind, "package": package, "state": locked[f.lower()],
                 "quality": str(p.get("Quality", "")).replace("EPQ_", "")}
            for a in refs(p.get("Attributes")):
                a = lib.resolve(self.pkg, a)
                if a is None:
                    continue
                if a.cls == "ProductAttribute_PaintSettingsUpload_TA":
                    d["paintable"] = True
                elif a.cls == "ProductAttribute_BodyCompatibility_TA":
                    d["bodies"] = [self.pkg.exports[b - 1].name for b in refs(lib.own_props(a).get("CompatibleBodies")) if b > 0]
            items.append(d)
        fits = collections.defaultdict(list)            # decals say in their shop name which vehicle they are for
        for d in items:
            if d["kind"] == "body":
                fits[d["title"].lower()].append(d["name"])
        for d in items:
            if d["kind"] == "skin" and "bodies" not in d and (own := fits.get(d["title"].rpartition(":")[0].strip().lower())):
                d["bodies"] = own
        paints = []
        for i, r in enumerate(self.paints()):
            if r is not None:
                p = lib.own_props(r)
                paints.append({"id": i, "name": p.get("Label", r.export.name), "color": [round(max(float(v), 0), 4) for v in p.get("Colors", (0, 0, 0, 1))[:3]],
                               "common": bool(p.get("bVisible", True)), "metallic": "Metallic" in str(p.get("FinishType", ""))})
        progress(1, "Done")
        return {"version": CATALOGUE_VERSION, "items": items, "paints": paints,
                "palettes": {"blue": self.palette("BlueTeamV3"), "orange": self.palette("OrangeTeamV3"), "accent": self.palette("Accent")}}


def catalogue(lib: Library, cache_dir: str, progress=lambda f, m: None) -> dict:
    """The product list, kept on disk until the game is updated."""
    st = os.stat(os.path.join(lib.cooked, lib.files["tagame"]))
    from ..core.package import key_count
    stamp = [CATALOGUE_VERSION, st.st_size, st.st_mtime_ns, len(lib.files), key_count(), *toga.stamp()]
    path = os.path.join(cache_dir, "catalogue.json")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("stamp") == stamp:
            return d
    except (OSError, ValueError):
        pass
    d = {**Products(lib).catalogue(progress), "stamp": stamp}
    os.makedirs(cache_dir, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    return d


def thumbnail(lib: Library, package: str, asset: str = ""):
    """The game's own picture of a product, as an RGBA array."""
    from ..ue3.texture import load_pixels, read_texture
    p = lib.package(package + "_T_SF")
    found = [e for e in p.exports if e.class_name == "ProductThumbnailAsset_TA"]
    found.sort(key=lambda e: e.name.lower() != f"{asset}_t".lower())
    for e in found:
        t = lib.props(Ref(p, e)).obj("Thumbnail")
        if t:
            return load_pixels(read_texture(t.pkg, t.export), lib.tfc)
    raise ParseError("no thumbnail")


# -- paint -----------------------------------------------------------------
class Paint:
    def __init__(self, lib: Library, ref: Ref):
        p = lib.props(ref)
        self.ref, self.name = ref, str(p.get("Label", ref.export.name))
        self.colors = [tuple(p.get("Colors" + (f"[{i}]" if i else ""), (0, 0, 0, 1))) for i in range(12)]
        self.group = 1 if "Metallic" in str(p.get("FinishType", "")) else 0
        self.emissive = {str(p.get("EmissiveParameterName")): float(p.get("EmissiveAmount", 0))} if p.get("EmissiveAmount") else {}

    def variant(self, kind) -> tuple:
        k = str(kind).replace("PaintColorVariant_", "")
        return self.colors[VARIANTS.index(k) if k in VARIANTS else 0]


def _part(m, f: float):
    """``f`` (0 to 1) of the way from no movement to the row matrix ``m``."""
    out = np.eye(4)
    r = m[:3, :3]
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if angle > 1e-6:
        w, v = np.linalg.eigh(r + r.T)                  # the axis stays where it is
        a = v[:, 2]
        k = np.array([[0, a[2], -a[1]], [-a[2], 0, a[0]], [a[1], -a[0], 0]])
        turn = lambda t: np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k
        if np.abs(turn(angle) - r).max() > np.abs(turn(-angle) - r).max():
            angle = -angle
        out[:3, :3] = turn(angle * f)
    out[3, :3] = m[3, :3] * f
    return out


class Builder:
    """Puts products together into a Scene."""

    def __init__(self, lib: Library, log=lambda level, msg: None):
        self.lib, self.log, self.products = lib, log, Products(lib)
        self.ex = Extractor(lib, log)
        self._tag = 0

    def scene(self, name: str) -> Scene:
        sc = Scene(name)
        sc.fx, sc.movers = EffectReader(self.lib, sc.problems), Movers(self.lib)
        return sc

    # -- shared pieces -----------------------------------------------------
    def attribute(self, asset: Ref, cls: str) -> Ref | None:
        p = self.lib.props(asset)
        for pkg, d in p.chain:
            if "Attributes" in d:
                for i in refs(d["Attributes"]):
                    r = self.lib.resolve(pkg, i)
                    if r and r.cls == cls:
                        return r
                break
        return None

    def slots(self, mesh: Ref, materials=()) -> list:
        """Every material slot of a mesh, own materials filled in."""
        if mesh.cls == "SkeletalMesh":
            own = [self.lib.resolve(mesh.pkg, i) for i in read_skeletal_mesh(mesh.pkg, mesh.export).materials]
        else:
            m = read_static_mesh(mesh.pkg, mesh.export)
            own = [None] * (max([s.slot for s in m.lods[0].sections] + [-1]) + 1 if m.lods else 0)
            for s in m.lods[0].sections if m.lods else ():
                own[s.slot] = self.lib.resolve(mesh.pkg, s.material)
        out = [materials[i] if i < len(materials) and materials[i] else own[i] for i in range(len(own))]
        return out

    def variant(self, m: Ref | None, scalars=None, vectors=None, textures=None) -> Ref | None:
        if m is None or not (scalars or vectors or textures):
            return m
        self._tag += 1
        return Variant(m, f"car{self._tag}", scalars, vectors, textures)

    @staticmethod
    def values(ref_pkg, d: dict, lib: Library, how="ParameterName", what="ParameterValue") -> tuple:
        """(scalars, vectors, textures) of a group of parameter arrays."""
        def pick(*keys):
            return next((d[k] for k in keys if d.get(k)), None) or []
        s = {str(x[how]): float(x.get(what, 0)) for x in pick("ScalarParameterValues", "ScalarParameters") if isinstance(x, dict)}
        v = {str(x[how]): tuple(x.get(what, (0, 0, 0, 1))) for x in pick("VectorParameterValues", "VectorParameters") if isinstance(x, dict)}
        t = {}
        for x in pick("TextureParameterValues", "TextureParameters"):
            r = lib.resolve(ref_pkg, x.get(what)) if isinstance(x, dict) and x.get(what) else None
            if r:
                t[str(x[how])] = r
        return s, v, t

    def paint(self, asset: Ref, paint_id: int, mats: list) -> tuple:
        """Painted materials of one mesh, plus parameters for its particles."""
        if not paint_id:
            return mats, {}
        a = self.attribute(asset, "ProductAttribute_PaintSettings_TA")
        found = self.products.paints()
        ref = found[paint_id] if 0 < paint_id < len(found) else None
        if a is None or ref is None:
            self.sc.problems.append(f"{asset.export.name} cannot be painted")
            return mats, {}
        paint, p = Paint(self.lib, ref), self.lib.props(a)
        name, main = str(p.get("PaintParameterName", "CustomColor")), paint.variant(p.get("PaintType", "Primary"))
        gain = float(p.get("PaintEmissiveMultiplier", 1.0))
        vectors, particles = {name: main}, {name.lower(): {"v": list(main[:3])}}
        for x in p.get("PaintAdditionalParameters") or []:
            if isinstance(x, dict) and x.get("bEnabled"):
                c = paint.variant(x.get("PaintVariant"))
                vectors[str(x["ParameterName"])] = c
                particles[str(x["ParameterName"]).lower()] = {"v": list(c[:3])}
        scalars = {k: v * gain for k, v in paint.emissive.items()}
        group, swap = [], {}
        for key in (["MaterialGroups[1]"] if paint.group else []) + ["MaterialGroups"]:
            pkg, d = next(((k, v) for k, v in p.chain if key in v), (None, None))
            if d:
                group = [self.lib.resolve(pkg, x) if isinstance(x, ObjRef) else None for x in (d[key] or {}).get("Materials") or []]
                break
        per_name: dict = collections.defaultdict(lambda: ({}, {}, {}))
        for pkg, d in p.chain[:1]:
            for x in d.get("PaintsToOverride") or []:
                q = self.lib.resolve(pkg, x.get("PaintToOverride")) if isinstance(x, dict) else None
                if q is None or q.path != ref.path:
                    continue
                for o in refs(x.get("Overrides")):
                    o = self.lib.resolve(pkg, o)
                    if o is None:
                        continue
                    op = self.lib.props(o)
                    if o.cls == "ProductOverride_MaterialParameter_TA":
                        for dst, src in zip(per_name[str(op.get("MaterialName")).lower()], self.values(o.pkg, self.lib.own_props(o), self.lib)):
                            dst.update(src)
                    elif o.cls == "ProductOverride_Materials_TA":
                        group = op.objs("Materials")
                    elif o.cls == "ProductOverride_SpecificMaterials_TA":
                        for y in op.get("MaterialOverrides") or []:
                            f, t = self.lib.resolve(o.pkg, y.get("MICToOverride")), self.lib.resolve(o.pkg, y.get("MICTOOverrideWith"))
                            if f and t:
                                swap[f.path] = t
                    elif o.cls == "ProductOverride_ParticleSystemColorParameter_TA":
                        for y in op.get("ParameterOverrides") or []:
                            q2 = self.lib.resolve(o.pkg, y.get("Paint")) if y.get("Paint") else None
                            c = Paint(self.lib, q2).variant(y.get("PaintType")) if q2 else y.get("CustomColor", (0, 0, 0, 1))
                            particles[str(y["PaintParameterName"]).lower()] = {"v": list(c[:3])}
                    elif o.cls == "ProductOverride_ParticleSystemFloatParameter_TA":
                        for y in op.get("ParameterOverrides") or []:
                            particles[str(y["Key"]).lower()] = {"v": [float(y.get("Value", 0))]}
                    elif o.cls == "ProductOverride_ParticleSystemVectorParameter_TA":
                        for y in op.get("ParameterOverrides") or []:
                            particles[str(y["Key"]).lower()] = {"v": list(y.get("Value", (0, 0, 0)))}
                    else:
                        self.sc.skipped[f"paint override {o.cls}"] += 1
        out = []
        for i, m in enumerate(mats):
            m = group[i] if i < len(group) and group[i] else m
            if m is None:
                out.append(None)
                continue
            m = swap.get(Ref(m.pkg, m.export).path, m)
            s, v, t = per_name.get(m.export.name.lower(), ({}, {}, {}))
            out.append(self.variant(m, {**scalars, **s}, {**vectors, **v}, t))
        return out, particles

    def _place(self, sc: Scene, mesh: Ref, mats: list, matrix, name: str, category: str, **kw) -> Placed:
        o = Placed(name=name, level=sc.name, category=category, mesh=mesh, materials=mats, matrix=to_blender(matrix), hidden=False, two_sided_shadow=False,
                   cast_shadow=True, sort=0, parent=name, max_draw=0.0, channels=["Dynamic"], **kw)
        sc.objects.append(o)
        return o

    def actor(self, sc: Scene, fx: Ref, socket, category: str, states=None, params=None, group="", at=None, painted=False, drop=()) -> list:
        """Add what an effect actor shows. ``socket(name)`` gives (matrix, bone)."""
        added, curves = [], {}
        parts = sc.fx.actor(fx)
        carriers = {x["name"]: x for x in parts if x["kind"] == "skeletal"}
        fed = {}                                    # meshes that take the effect's own values, and in which slot
        for x in parts:
            if x["kind"].startswith("MICParamDispenser"):
                q = self.lib.props(x["component"])
                fed.setdefault(str(q.get("AttachedComponentName")), []).append(int(q.get("MaterialIndex", 0)))
        for x in parts:
            if x["name"] in drop:
                continue
            on = [n.split(".")[-1] for n in x["on"]]
            if painted if any(n.endswith(".Painted") for n in x["until"]) else "Painted" in on and not painted:
                continue
            state = None
            if states is not None:
                state = shown_in(x, states)
                if state is None:
                    continue
            place = (at or {}).get(x["name"])
            mover = None
            if place is None and x["bone"] != "None" and x["bone"] in carriers:
                place, mover = self._on_bone(sc, fx, carriers[x["bone"]], x, socket)
            place = place or [socket(x["socket"])]
            for k, (base, bone) in enumerate(place):
                extra = {"state": state, "attach": bone, "group": group}
                fast = next((s for s in ("supersonic", "boost", "drive") if state and s in state), None)
                if fast:
                    extra["speed"] = [SPEEDS[fast], 0.0, 0.0]
                par = {**x["params"], **(params or {})}
                if x["kind"] == "flare":
                    name, tint = x["tint"]
                    if par.get(name, {}).get("v"):
                        tint = [*par[name]["v"][:3], tint[3]]
                    x["system"] = sc.fx.flare(x["flare"], tint)
                    extra.pop("speed", None)
                if x["kind"] in ("particles", "flare"):
                    sc.effects.append({"name": x["name"], "system": x["system"], "actor": fx.export.name, "level": sc.name, "category": category, "matrix": x["matrix"] @ base,
                                       "params": par, "mover": mover, "delay": x["delay"], **({"stop": x["delay"] + x["life"]} if x["life"] else {}),
                                       "place": x["actor"], **{a: b for a, b in extra.items() if b}})
                    added.append(sc.effects[-1])
                elif x["kind"] in ("mesh", "skeletal"):
                    n, c = len(sc.objects), x["component"]
                    self.ex.mover = None
                    cp = self.lib.props(c)
                    own = self.ex._local(cp)
                    getattr(self.ex, "_mesh" if x["kind"] == "mesh" else "_skeletal")(sc, fx.pkg, fx, c, np.linalg.inv(own) @ x["matrix"] @ base if abs(np.linalg.det(own)) > 1e-9 else base, False)
                    for o in sc.objects[n:]:
                        o.name, o.category, o.hidden = x["name"], category, False
                        o.state, o.attach, o.group, o.mover = state, bone, group, mover
                        if o.pose and x["delay"]:                # it starts to move when it appears
                            o.pose = {**o.pose, "start": x["delay"]}
                        if x["name"] in fed:
                            mats = [m for m in o.materials] if any(o.materials) else self.slots(o.mesh)
                            for j in fed[x["name"]]:
                                if j < len(mats) and mats[j] is not None:
                                    info = read_material(self.lib, mats[j])
                                    mats[j] = self.variant(mats[j], {n: v["v"][0] for n, v in par.items() if n in info.scalars and len(v.get("v", ())) == 1},
                                                           {n: tuple([*v["v"][:3], 1.0]) for n, v in par.items() if n in info.vectors and len(v.get("v", ())) >= 3})
                            o.materials = mats
                        if x["delay"] or x["life"]:
                            o.show = [x["delay"], x["delay"] + x["life"] if x["life"] else 1e6]
                        added.append(o)
                elif x["kind"].startswith("AnimateParameters"):
                    for c in self.lib.props(x["component"]).get("FloatParameters") or []:
                        pts = (c.get("ValueOverTime") or {}).get("Points") or []
                        if pts:
                            curves[str(c.get("ParamName")).lower()] = [[x["delay"] + p.get("InVal", 0.0), float(p.get("OutVal", 0.0))] for p in pts]
                elif not any(k in x["kind"] for k in ("Sound", "Shake", "MICParam", "AudioState", "BallLocation")):
                    sc.skipped[f"effect part {x['kind']}"] += 1
        if curves:                                 # the actor hands these to the materials of its meshes
            for o in added:
                if not isinstance(o, dict):
                    mats = [m for m in o.materials if m] or self.slots(o.mesh)
                    o.materials = [self.variant(m, {k: v for k, v in curves.items() if k in read_material(self.lib, m).scalars}) for m in mats]
        return added

    def _on_bone(self, sc: Scene, fx: Ref, parent: dict, x: dict, socket) -> tuple:
        """Place of a part that hangs on a bone of another part, and the movement it gets from it."""
        from ..ue3.anim import pose, rest_pose
        c = parent["component"]
        p = self.lib.props(c)
        mesh = p.obj("SkeletalMesh")
        if mesh is None:
            return None, None
        sk = read_skeletal_mesh(mesh.pkg, mesh.export)
        base, holder = socket(parent["socket"])
        world = compose(sk.origin, sk.rot_origin) @ parent["matrix"] @ base
        low = x["socket"].lower()
        spot = next((s for s in sk.sockets if s.name.lower() == low), None)
        at = next((i for i, b in enumerate(sk.bones) if b.name.lower() == (spot.bone if spot else x["socket"]).lower()), None)
        if at is None:
            return [(world, holder)], None
        local = compose(spot.location, spot.rotation, 1.0, spot.scale) if spot else np.eye(4)
        rest = local @ rest_pose(sk.bones)[at] @ world
        # a throwaway placement reads which animation the component plays
        tmp = Scene("")
        tmp.movers = sc.movers
        self.ex.mover = None
        self.ex._skeletal(tmp, fx.pkg, fx, c, np.eye(4), False)
        clip = (tmp.objects[0].pose or {}) if tmp.objects else {}
        seq = self.ex_clip(clip, mesh) if clip.get("clips") else None
        if seq is None:
            return [(rest, holder)], None
        rate = max(float(clip["clips"][0].get("rate", 1.0)) * seq.rate, 1e-3)
        n = max(int(seq.length / rate * FPS), 1)
        t = np.arange(n + 1) / FPS
        posed = local @ pose(sk.bones, seq, np.minimum(t * rate, seq.length))[:, at] @ world
        if np.abs(posed - posed[:1]).max() < 1e-3:
            return [(posed[0], holder)], None
        name = f"{fx.export.name}.{parent['name']}.{x['socket']}"
        if name not in sc.movers.out:
            sc.movers.out[name] = {"move": {"type": "track", "matrices": posed, "start": parent["delay"], "length": n / FPS, "loop": bool(clip["loop"]), "rest": posed[0]}}
        return [(posed[0], holder)], name

    def ex_clip(self, clip: dict, mesh: Ref):
        """The first animation sequence of a pose description."""
        from ..ue3.anim import read_sequence
        want = clip["clips"][0]["name"]
        found = [r for s in clip["sets"] for r in self.lib.props(s).objs("Sequences") if r]
        found += [Ref(mesh.pkg, e) for e in mesh.pkg.exports if e.class_name == "AnimSequence"]
        for r in found:
            if str(self.lib.props(r).get("SequenceName", r.export.name)) == want:
                try:
                    return read_sequence(self.lib, r)
                except (ParseError, struct.error) as ex:
                    self.sc.problems.append(f"Animation {want}: {ex}")
                    return None
        return None

    @staticmethod
    def studio(sc: Scene) -> None:
        """Neutral light to look at items. Ours: the game lights them with the arena they are in."""
        on = {"Dynamic": True, "Static": True}
        sc.sky.append({"name": "Studio", "enabled": True, "upper": [0.75, 0.85, 1.0], "upper_brightness": 0.55, "lower": [1.0, 0.95, 0.9], "lower_brightness": 0.25, "channels": on, "level": sc.name})
        for n, rot, c, b in (("Key", (-7800, 24500, 0), [1.0, 0.96, 0.9], 1.5), ("Fill", (-3000, -13500, 0), [0.7, 0.82, 1.0], 0.55), ("Rim", (-4500, -2500, 0), [0.9, 0.95, 1.0], 0.8)):
            sc.lights.append({"name": f"Studio {n}", "type": "SUN", "level": sc.name, "matrix": to_blender(compose(rot=rot)), "color": c, "brightness": b, "enabled": True, "radius": 0.0, "falloff": 0.0,
                              "inner": 0.0, "outer": 0.0, "shadows": True, "source_radius": 0.0, "source_angle": 4.0, "baked": False, "channels": on, "light_shafts": False, "studio": True})

    # -- car ---------------------------------------------------------------
    def car(self, spec: dict, name: str = "Car", into: Scene | None = None, at=None, mover: str | None = None) -> Scene:
        """``spec``: product names under body/skin/wheels/boost/hat/antenna/team_finish/custom_finish,
        ``paints`` {slot: paint id}, ``team`` 0 or 1, ``team_color``/``custom_color`` as screen RGB 0..1."""
        lib = self.lib
        sc = self.sc = into or self.scene(name)
        first = len(sc.objects), len(sc.effects)
        paints = {k: int(v or 0) for k, v in (spec.get("paints") or {}).items()}
        body = self.products.asset(spec.get("body") or "Body_Octane")
        p = lib.props(body)
        mesh = p.obj("Mesh")
        if mesh is None:
            raise ParseError(f"{body.path} has no mesh")
        sk = read_skeletal_mesh(mesh.pkg, mesh.export)
        from ..ue3.anim import rest_pose
        origin = compose(sk.origin, sk.rot_origin)
        rest = {b.name: m @ origin for b, m in zip(sk.bones, rest_pose(sk.bones))}
        sockets = {s.name: (compose(s.location, s.rotation, 1.0, s.scale) @ rest[s.bone], s.bone) for s in sk.sockets if s.bone in rest}

        def socket(n):
            low = str(n).lower()
            for k, v in sockets.items():
                if k.lower() == low:
                    return v
            for k, v in rest.items():
                if k.lower() == low:
                    return v, k
            return np.eye(4), "root_jnt" if "root_jnt" in rest else sk.bones[0].name

        team = 1 if spec.get("team") else 0
        teams = self._teams()
        color = lambda key, i: [max(float(x), 0) ** 2.2 for x in spec[key][:3]] + [1.0] if spec.get(key) else list(teams[team][i])
        main, accent = color("team_color", 0), color("custom_color", 1)
        skin = self.products.asset(spec["skin"]) if spec.get("skin") else None
        for a in (body, skin):                 # items that bring their own colours
            for dst, key in (("main", f"ForcedTeamColors{'[1]' if team else ''}"), ("accent", f"ForcedCustomColor{'[1]' if team else ''}")):
                v = lib.own_props(a).get(key) if a else None
                if v:
                    if dst == "main":
                        main = list(v)
                    else:
                        accent = list(v)
        colors = {"TeamColor": tuple(main), "CustomColor": tuple(accent)}
        mats = self.slots(mesh)
        si = p.get("SkinMaterialIndex")
        if si is None:                              # the first one, except where that is the chassis
            si = int(len(mats) > 1 and mats[0] is not None and "chassis" in mats[0].path.lower())
        si = si if si < len(mats) else len(mats) - 1
        scalars, vectors, textures = self.values(body.pkg, p.struct("SkinParameters"), lib, "Name", "Value")
        extra: dict = {}
        blocked = {}
        if skin is not None:
            q = lib.props(skin)
            own = q.obj("Skin")
            body_id = self.products.by_name.get(str(spec.get("body") or "Body_Octane").lower())
            if own is not None:
                mats[si] = own
            for b in q.get("BodySettings") or []:
                r = lib.resolve(skin.pkg, b.get("Body")) if isinstance(b, dict) else None
                if r is None or self._product_id(r) != body_id:
                    continue
                for dst, src in zip((scalars, vectors, textures), self.values(skin.pkg, b.get("Parameters") or {}, lib, "Name", "Value")):
                    dst.update(src)
                for y in b.get("AdditionalBodyParameters") or []:
                    m = lib.resolve(skin.pkg, y.get("Material"))
                    if m:
                        extra[m.path] = self.values(skin.pkg, y.get("Params") or {}, lib, "Name", "Value")
            for b in q.get("BodyChassisOverrides") or []:
                r, o = lib.resolve(skin.pkg, b.get("Body")), lib.resolve(skin.pkg, b.get("MaterialOverride"))
                if r and o and self._product_id(r) == body_id:
                    for y in lib.props(o).get("MaterialOverrides") or []:
                        f, t = lib.resolve(o.pkg, y.get("MICToOverride")), lib.resolve(o.pkg, y.get("MICTOOverrideWith"))
                        mats = [t if m and f and t and m.path == f.path else m for m in mats]
            blocked = {"team_finish": (q.get("bTeamFinishDisabled"), q.get("TeamFinishToApply")), "custom_finish": (q.get("bCustomFinishDisabled"), q.get("CustomFinishToApply"))}
        for key, pre in (("team_finish", "F1"), ("custom_finish", "F2")):
            off, own = blocked.get(key, (False, None))
            if off:
                if not isinstance(own, dict):
                    continue
                got = self.values(skin.pkg, own, lib)
            else:
                f = self.products.asset(spec.get(key) or "PaintFinish_Default")
                got = self.values(f.pkg, lib.own_props(f), lib)
            for dst, src in zip((scalars, vectors, textures), got):
                dst.update({pre + k: v for k, v in src.items()})
        painted = p.get("Attributes") is not None and paints.get("body", 0)
        if painted:
            mats, _ = self.paint(body, painted, mats)
        for i, m in enumerate(mats):
            if m is None:
                continue
            s, v, t = extra.get(Ref(m.pkg, m.export).path, ({}, {}, {}))
            if i == si:
                s, v, t = {**scalars, **s}, {**vectors, **v}, {**textures, **t}
            mats[i] = self.variant(m, s, {**colors, **v}, t)
        if skin is not None and paints.get("skin"):
            mats[si] = self.paint(skin, paints["skin"], [mats[si]])[0][0]
        root = compose((0, 0, 0))
        self._place(sc, mesh, mats, root, spec.get("body") or "Body_Octane", "Body", attach=None)
        car = {"rest": {}, "wheels": {}, "suspension": [float(p.get("SuspensionTravelMin", 0) or 0) * 0.01, float(p.get("SuspensionTravelMax", 8)) * 0.01],
               "steer_scale": float(p.get("SteerScale", 1.0)), "lookat": self._lookat(p.obj("AnimTreeTemplate"), {b.name for b in sk.bones})}
        ground = self._wheels(sc, spec, paints, p, rest, colors, car, body)
        for a in (body, skin):                     # headlight covers, wings, engines and the like
            if a is not None and lib.props(a).get("Attachments"):
                self._attachments(sc, a, "Body", paints.get("body" if a is body else "skin", 0), socket, colors, "body")
        self._moves(sc, p, sk, car)
        for key in ("hat", "antenna"):
            if spec.get(key):
                self._ornament(sc, key, spec[key], paints.get(key, 0), socket, colors)
        fx = p.obj("FXActor")
        if fx:
            first_fx = len(sc.effects)
            self.actor(sc, fx, socket, "Body effects", {**CAR_STATES, "Active": "idle", f"Team{team}": "idle"}, {k.lower(): {"v": list(v[:3])} for k, v in colors.items()}, "body", painted=bool(painted), drop=self._placeholders(fx))
            move = p.get("SupersonicTrailOffset")
            for e in sc.effects[first_fx:]:
                if move and e["name"].startswith("SupersonicParticle"):
                    e["matrix"] = e["matrix"] @ compose(move)
        wheel_fx = p.obj("SupersonicWheelTemplate")
        if wheel_fx is not None and "ParticleSystem" in wheel_fx.cls:
            for w, d in car["wheels"].items():
                c = d["center"]
                sc.effects.append({"name": f"Supersonic wheel {w}", "system": sc.fx.system(wheel_fx), "actor": body.export.name, "level": sc.name, "category": "Body effects",
                                   "matrix": compose((c[0] * 100, -c[1] * 100, (c[2] - d["radius"]) * 100)), "params": {}, "mover": None, "state": "supersonic", "speed": [SPEEDS["supersonic"], 0.0, 0.0], "group": "body"})
        if spec.get("boost"):
            drop = {str(x.get("BoostAttachment")) for x in p.get("BoostAttachmentsToModify") or [] if isinstance(x, dict) and not refs(x.get("AttachAny"))}
            self.boost_on(sc, spec["boost"], paints.get("boost", 0), socket, names(body, p.get("BoostEmitterSockets")), drop)
        car["lift"] = round(-ground * 0.01, 5)
        move = compose((0, 0, -ground)) @ (np.eye(4) if at is None else at)
        self._lift(sc, move, *first)
        self.socket = lambda n: (socket(n)[0] @ move, socket(n)[1])
        self.exhausts = names(body, p.get("BoostEmitterSockets"))
        if into is not None:                       # a car that only stands in for a player
            for o in sc.objects[first[0]:]:
                o.mover, o.attach, o.wheel, o.spinner = mover, None, None, None
            for e in sc.effects[first[1]:]:
                e["mover"] = mover
                e.pop("attach", None)
            return sc
        for w in car["wheels"].values():
            w["center"][2] = round(w["center"][2] - ground * 0.01, 6)
        car["spec"] = {k: v for k, v in spec.items() if v}
        sc.car = car
        self.studio(sc)
        return sc

    @staticmethod
    def _lift(sc: Scene, m, o0: int = 0, e0: int = 0) -> None:
        b = np.array(to_blender(m)).reshape(4, 4)
        for o in sc.objects[o0:]:
            o.matrix = [round(float(x), 7) for x in (b @ np.array(o.matrix).reshape(4, 4)).ravel()]
        for e in sc.effects[e0:]:
            e["matrix"] = e["matrix"] @ m

    def _teams(self) -> list:
        out = []
        for i in (0, 1):
            v = self.lib.own_props(self.lib.find(f"Archetypes.Teams.Team{i}")).get("DefaultColorList")
            f = np.frombuffer(v.data, "<f4").reshape(-1, 4)
            out.append([[float(x) ** 2.2 for x in c[:3]] + [1.0] for c in f])
        return out

    def _product_id(self, ref: Ref) -> int:
        return int(self.lib.props(ref).get("ProductID", -1))

    def _lookat(self, tree: Ref | None, bones: set) -> list:
        """Bones that always point at another one: shock absorbers and axles."""
        out = []
        if tree is None:
            return out
        for x in self.lib.own_props(tree).get("SkelControlLists") or []:
            c, seen = self.lib.resolve(tree.pkg, x.get("ControlHead")) if isinstance(x, dict) else None, 0
            while c is not None and seen < 8:
                seen += 1
                q = self.lib.props(c)
                if c.cls == "SkelControlLookAt" and str(q.get("TargetSpaceBoneName")) in bones and str(x["BoneName"]) in bones:
                    out.append({"bone": str(x["BoneName"]), "target": str(q.get("TargetSpaceBoneName")), "axis": str(q.get("LookAtAxis", "AXIS_X"))[-1],
                                "invert": bool(q.get("bInvertLookAtAxis")), "up": str(q.get("UpAxis", "AXIS_Z"))[-1]})
                c = q.obj("NextControl")
        return out

    def _placeholders(self, fx: Ref) -> set:
        """Flames nobody fitted to the vehicle: the stock cone, still at the middle of the car and pointing at the ground."""
        out = set()
        for x in self.sc.fx.actor(fx):
            mesh = self.lib.props(x["component"]).obj("StaticMesh") if x["kind"] == "mesh" and x["name"].startswith("BoostConeMesh") and x["socket"] == "chassis_jnt" else None
            if mesh is not None and read_static_mesh(mesh.pkg, mesh.export).lods[0].positions[:, 2].min() < -60:
                out.add(x["name"])
        return out

    def forced_wheels(self, body: Ref) -> dict:
        """Axles that always carry a wheel of their own, whatever the player picked: {"F" or "B": product}."""
        a = self.attribute(body, "AssetAttribute_ForceWheelAxle_TA")
        if a is None:
            return {}
        q = self.lib.props(a)
        wheel, axle = q.obj("ForcedWheel"), str(q.get("AxleToForce", ""))
        return {k: wheel for k, n in (("F", "Front"), ("B", "Back")) if wheel is not None and (n in axle or "Both" in axle or "All" in axle)}

    def _wheels(self, sc: Scene, spec, paints, p, rest, colors, car, body) -> float:
        lib, ground = self.lib, 0.0
        axles = {"F": p.struct("FrontAxle"), "B": p.struct("BackAxle")}
        forced = self.forced_wheels(body)
        places = [(i, w, axles[w[0]], True) for i, w in enumerate(WHEELS)]
        for x in p.get("AdditionalAxles") or []:       # second wheels on an axle
            if isinstance(x, dict):
                places += [(i, w, x, False) for i, w in enumerate(WHEELS) if w[0] == "B"]
        for i, w, axle, main in places:
            side = -1 if w[1] == "L" else 1
            bone = str((axle.get("LeftWheel" if side < 0 else "RightWheel") or {}).get("BoneName", f"{w}_Disc_jnt"))
            if bone not in rest:
                bone = f"{w}_Disc_jnt"
            if bone not in rest:
                sc.problems.append(f"no bone for wheel {w}")
                continue
            at = rest[bone][3, :3].copy()
            at[1] += side * float(axle.get("WheelMeshOffsetSide", 0))
            radius, width = float(axle.get("WheelMeshRadius", 15)), float(axle.get("WheelWidth", 15))
            ground = min(ground, at[2] - radius)
            rear = w[0] == "B" and spec.get("wheels_rear")
            product = rear or spec.get("wheels") or "WHEEL_Star"
            asset = forced.get(w[0]) or self.products.asset(product)
            q = lib.props(asset)
            if main:
                car["wheels"][w] = {"bone": bone, "center": [round(at[0] * 0.01, 6), round(-at[1] * 0.01, 6), round(at[2] * 0.01, 6)], "radius": round(radius * 0.01, 5)}
            settings, flip = self._wheel_settings(q, i)
            if settings is None:
                sc.problems.append(f"{asset.export.name}: no wheel mesh settings")
                continue
            s = lib.props(settings)
            mesh = s.obj("SkeletalMesh") or s.obj("StaticMesh")
            if mesh is None:
                sc.problems.append(f"{asset.export.name}: wheel without mesh")
                continue
            size = compose(scale3=(radius / float(q.get("MeshRadius", 16)), width / float(q.get("MeshWidth", 15)), radius / float(q.get("MeshRadius", 16))))
            own = compose(s.get("Translation", (0, 0, 0)), s.get("Rotation", (0, 0, 0)), 1.0, s.get("Scale3D", (1, 1, 1)))
            m = own @ flip @ size @ compose(at)
            mats, par = self.paint(asset, paints.get("wheels", 0), self.slots(mesh, s.objs("Materials")))
            mats = [self.variant(x, vectors=self._inherit(asset, colors)) for x in mats]
            pose = None
            anim = next((b for b in self._behaviors(settings, s.get("Behaviors")) if b.cls == "AttachmentAnim_TA"), None)
            if anim is not None and mesh.cls == "SkeletalMesh":
                pose = self._anim(anim)
            self._place(sc, mesh, mats, m, f"Wheel {w}", "Wheels", attach=bone, wheel=w, pose=pose)
            self._wheel_parts(sc, asset, settings, s, mesh, m, w, bone, paints.get("wheels", 0), par)
        return ground

    def _wheel_parts(self, sc, asset, settings, s, mesh, m, w, bone, paint, par) -> None:
        inner = {}
        if mesh.cls == "SkeletalMesh":
            from ..ue3.anim import rest_pose
            sk = read_skeletal_mesh(mesh.pkg, mesh.export)
            org = compose(sk.origin, sk.rot_origin)
            inner = {b.name.lower(): r @ org for b, r in zip(sk.bones, rest_pose(sk.bones))}
            inner.update({x.name.lower(): compose(x.location, x.rotation, 1.0, x.scale) @ inner[x.bone.lower()] for x in sk.sockets if x.bone.lower() in inner})
        for a in s.get("Attachments") or []:
            c = self.lib.resolve(settings.pkg, a.get("Component")) if isinstance(a, dict) else None
            if c is None:
                continue
            base = inner.get(str(a.get("Socket")).lower(), np.eye(4)) @ m
            cp = self.lib.props(c)
            spins = any(b.cls == "RimSpinner_TA" for b in self._behaviors(settings, a.get("Behaviors")))
            if "Particle" in c.cls:
                t = cp.obj("Template")
                if t:
                    sc.effects.append({"name": f"Wheel {w} effect", "system": sc.fx.system(t), "actor": asset.export.name, "level": sc.name, "category": "Wheels", "matrix": self.ex._local(cp) @ base,
                                       "params": {**sc.fx.parameters(cp.get("InstanceParameters")), **par}, "mover": None, "state": "idle", "attach": bone, "group": "wheels", "wheel": w})
                continue
            q = cp.obj("StaticMesh") or cp.obj("SkeletalMesh")
            if q is None:
                sc.skipped[f"wheel part {c.cls}"] += 1
                continue
            mats, _ = self.paint(asset, 0, self.slots(q, cp.objs("Materials")))
            if paint:
                have = {Ref(x.pkg, x.export).path for x in mats if x}
                new, _ = self.paint(asset, paint, self.slots(q, cp.objs("Materials")))
                old = {str(self.lib.resolve(settings.pkg, i).path) for i in refs(a.get("PaintableMaterials")) if self.lib.resolve(settings.pkg, i)}
                mats = [n if o is not None and (Ref(o.pkg, o.export).path in old) else o for o, n in zip(mats, new)] if have else mats
            self._place(sc, q, mats, self.ex._local(cp) @ base, f"Wheel {w} part", "Wheels", attach=bone, wheel=None if spins else w, spinner=w if spins else None)

    def _wheel_settings(self, q, i: int):
        """Settings of one wheel (FL, FR, BL, BR) and the mirroring still to apply."""
        for key in ("Generator", "PrevGenerator"):
            g = q.obj(key)
            if g is None or g.export.name.startswith("Default"):
                continue
            gp = self.lib.props(g)
            made = [self.lib.resolve(g.pkg, x) for x in refs(self.lib.own_props(g).get("Wheels"))]
            if len(made) == 4 and made[i]:
                return made[i], np.eye(4)
            front, left = i < 2, i % 2 == 0
            exact = gp.obj(("Front" if front else "Back") + ("Left" if left else "Right")) or (gp.obj("BackRight") if not front and not left else None)
            if exact is not None and self.lib.props(exact).get("StaticMesh") or exact is not None and self.lib.props(exact).get("SkeletalMesh"):
                return exact, np.eye(4)
            src = (gp.obj("BackRight") if not front else None) or gp.obj("FrontRight")
            if src is None:
                continue
            turn = str(gp.get("MirrorMode", "")).endswith("Rotate")
            return src, (compose(rot=(0, 32768, 0)) if turn else compose(scale3=(1, -1, 1))) if left else np.eye(4)
        return None, np.eye(4)

    def _behaviors(self, ref: Ref, raw) -> list:
        return [r for r in (self.lib.resolve(ref.pkg, i) for i in refs(raw)) if r]

    def _anim(self, b: Ref) -> dict | None:
        q = self.lib.props(b)
        name, sets = str(q.get("AnimName", "None")), q.obj("AnimSet")
        if name == "None":
            return None
        return {"start": 0.0, "length": 0.0, "loop": True, "rate": 1.0, "sets": [sets] if sets else [], "clips": [{"name": name, "at": 0.0, "from": 0.0, "to": 0.0, "rate": 1.0, "loop": True}]}

    def _inherit(self, asset: Ref, colors: dict) -> dict:
        a = self.attribute(asset, "ProductAttribute_InheritCarSetting_TA")
        return self._inherited(a, colors) if a else {}

    def _inherited(self, a: Ref, colors: dict) -> dict:
        return {str(x["AssetParameterName"]): colors[str(x["ParentParameterName"])] for x in self.lib.props(a).get("Parameters") or []
                if isinstance(x, dict) and str(x.get("ParentParameterName")) in colors and str(x.get("AssetParameterName")) != "None"}

    def _moves(self, sc: Scene, p, sk, car: dict) -> None:
        """Flaps that open while boosting, wings that unfold and body animations.

        Every entry says in which state it plays and holds, per frame, how far each
        of its bones turns away from its rest place under its parent."""
        from ..ue3.anim import _matrix, pose, read_sequence, rest_pose
        lib, tree, body_fx = self.lib, p.obj("AnimTreeTemplate"), p.obj("FXActor")
        if tree is None:
            return
        rest = rest_pose(sk.bones)
        index = {b.name.lower(): i for i, b in enumerate(sk.bones)}
        when = {}                                    # name of a control or animation -> state
        for x in sc.fx.actor(body_fx) if body_fx else ():
            q = self.lib.props(x["component"])
            for cls, field in (("SkelControlBlendTarget", "SkelControlName"), ("ActivateAnimSeries", "AnimNodeName")):
                if x["kind"].startswith(cls):
                    s = shown_in(x, CAR_STATES)
                    if s:
                        when[str(q.get(field)).lower()] = s
        made = []

        def add(state, own, start, loop):
            """``own``: {bone index: (frames, 4, 4) row matrices from rest to posed, in mesh space}."""
            own = {i: m for i, m in own.items() if np.abs(m - np.eye(4)).max() > 1e-4}
            if not own:
                return
            key = f"car_{len(made)}"
            sc.arrays[key] = np.stack([[np.array(to_blender(x))[:12].reshape(3, 4) for x in m] for m in own.values()], 1).astype(np.float32)
            made.append({"state": state, "start": start, "loop": loop, "key": key, "fps": FPS, "bones": [sk.bones[i].name for i in own]})

        q = lib.own_props(tree)
        flaps = float(p.get("BoostFlapsAngle", -45.0)) if p.get("bOverrideBoostFlapsAngle", True) else None
        ramp = np.arange(int(0.25 * FPS) + 1) / int(0.25 * FPS)
        together = {}
        for x in q.get("SkelControlLists") or []:
            c, n = lib.resolve(tree.pkg, x.get("ControlHead")) if isinstance(x, dict) else None, 0
            i = index.get(str(x.get("BoneName")).lower()) if isinstance(x, dict) else None
            while c is not None and n < 12:
                n += 1
                cp = lib.props(c)
                name = str(cp.get("ControlName"))
                boost = name.lower().startswith("boostcontrol")
                state = "boost" if boost else when.get(name.lower())
                if state and i is not None and c.cls == "SkelControlSingleBone":
                    rot = cp.get("BoneRotation", (0, 0, 0)) if cp.get("bApplyRotation") else (0, 0, 0)
                    if boost and flaps is not None:
                        rot = (flaps * 65536 / 360, 0, 0)
                    loc = cp.get("BoneTranslation", (0, 0, 0)) if cp.get("bApplyTranslation") else (0, 0, 0)
                    full, m = compose(loc, rot), []
                    for f in ramp:                       # part of the way: turn about the same axis
                        m.append(_part(full, f))
                    m = np.array(m)
                    if "BoneSpace" in str(cp.get("BoneRotationSpace", "BCS_BoneSpace")):
                        own = np.linalg.inv(rest[i]) @ m @ rest[i]
                    else:                                # the car's axes, still about the bone itself
                        at = compose(rest[i][3, :3])
                        own = np.linalg.inv(at) @ m @ at
                    prev = together.setdefault(state, {}).get(i)
                    together[state][i] = own if prev is None else prev @ own
                c = cp.obj("NextControl")
        for state, own in together.items():
            add(state, own, len(ramp) - 1, 0)

        sets = [s for s in p.objs("AnimSets") if s]
        clips = {}
        for s in sets:
            for r in lib.props(s).objs("Sequences"):
                if r:
                    clips.setdefault(str(lib.props(r).get("SequenceName", r.export.name)).lower(), r)

        def sampled(name, once):
            r = clips.get(str(name).lower())
            if r is None:
                return None
            try:
                s = read_sequence(lib, r)
            except (ParseError, struct.error) as ex:
                sc.problems.append(f"Animation {name}: {ex}")
                return None
            n = max(int(round(s.length / max(s.rate, 1e-3) * FPS)), 1)
            t = np.arange(n + (1 if once else 0)) / FPS * s.rate
            return pose(sk.bones, s, np.minimum(t, s.length))

        def relative(full):
            """Component poses to the turn every bone adds under its parent."""
            out = {}
            for i, b in enumerate(sk.bones):
                if any(k in b.name.lower() for k in ("wheel", "pivot", "disc", "shock", "axle")):
                    continue                             # these follow the wheels
                up = np.eye(4) if b.parent < 0 else np.linalg.inv(np.linalg.inv(rest[b.parent]) @ full[:, b.parent])
                out[i] = np.linalg.inv(rest[i]) @ full[:, i] @ up
            return out
        nodes = [Ref(tree.pkg, e) for e in tree.pkg.exports if e.outer == tree.export.index + 1 and e.class_name == "AnimNodeSeries_X"]
        for c in nodes:
            cp = lib.props(c)
            state = when.get(str(cp.get("NodeName")).lower())
            seqs = {}
            for x in cp.get("Children") or []:
                a = lib.resolve(tree.pkg, x.get("Anim")) if isinstance(x, dict) and x.get("Anim") else None
                if a is not None and a.cls == "AnimNodeSequence":
                    seqs[str(x.get("Name"))] = lib.props(a).get("AnimSeqName")
            if state is None:
                continue
            intro, loop = sampled(seqs.get("Intro"), True), sampled(seqs.get("Loop"), False)
            full = [m for m in (intro, loop) if m is not None]
            if full:
                add(state, relative(np.concatenate(full)), len(intro) - 1 if intro is not None else 0, len(loop) if loop is not None else 0)
        for c in [Ref(tree.pkg, e) for e in tree.pkg.exports if e.outer == tree.export.index + 1 and e.class_name == "AnimNodeSequence"]:
            cp = lib.props(c)                             # an idle animation that never stops
            if cp.get("bPlaying") and cp.get("bLooping") and not refs(cp.get("ParentNodes")):
                m = sampled(cp.get("AnimSeqName"), False)
                if m is not None:
                    add("idle", relative(m), 0, len(m))
        if made:
            car["moves"] = made

    def _ornament(self, sc: Scene, key: str, product: str, paint: int, socket, colors) -> None:
        """Toppers and antennas."""
        self._attachments(sc, self.products.asset(product), "Topper" if key == "hat" else "Antenna", paint, socket, colors, key)

    def _attachments(self, sc: Scene, asset: Ref, cat: str, paint: int, socket, colors, key: str) -> None:
        """The parts a product adds to the sockets of a car."""
        lib = self.lib
        raw = lib.props(asset).get("Attachments") or []
        tip = None
        order = sorted((a for a in raw if isinstance(a, dict)), key=lambda a: not a.get("Antenna"))
        for a in order:
            where = SOCKETS[SOCKET_NAMES.index(str(a.get("Socket")))] if str(a.get("Socket")) in SOCKET_NAMES else "chassis_jnt"
            base, bone = socket(where)
            local = compose(a.get("Translation", (0, 0, 0)), a.get("Rotation", (0, 0, 0)), float(a.get("Scale", 1.0)))
            get = lambda k: lib.resolve(asset.pkg, a[k]) if a.get(k) else None
            inherit = self._inherited(get("InheritCarAttribute"), colors) if a.get("InheritCarAttribute") else {}
            ant = get("Antenna")
            if ant is not None:
                q = lib.props(ant)
                rod = q.obj("AntennaMesh")
                if rod is not None:
                    m = self.ex._local(q) @ base
                    mats, _ = self.paint(asset, paint, self.slots(rod, q.objs("Materials"))) if not any(a.get(k) for k in ("StaticMesh", "SkeletalMesh")) else (self.slots(rod, q.objs("Materials")), None)
                    self._place(sc, rod, [self.variant(x, vectors=inherit) for x in mats], m, "Antenna", cat, attach=bone, bend=True)
                    from ..ue3.anim import rest_pose
                    sk = read_skeletal_mesh(rod.pkg, rod.export)
                    org = compose(sk.origin, sk.rot_origin)
                    rp = {b.name: r @ org for b, r in zip(sk.bones, rest_pose(sk.bones))}
                    want = str(q.get("TopperSocket", "TopperSocket")).lower()
                    tip = next((compose(x.location, x.rotation, 1.0, x.scale) @ rp[x.bone] @ m for x in sk.sockets if x.name.lower() == want), rp[sk.bones[-1].name] @ m)
            if tip is not None:
                base = tip
            mesh = get("SkeletalMesh") or get("StaticMesh")
            m = local @ base
            par = {}
            if mesh is not None:
                own = get("Material")
                mats, par = self.paint(asset, paint, self.slots(mesh, [own] if own else []))
                anim = next((b for b in self._behaviors(asset, a.get("Behaviors")) if b.cls == "AttachmentAnim_TA"), None)
                self._place(sc, mesh, [self.variant(x, vectors=inherit) for x in mats], m, cat, cat, attach=bone, pose=self._anim(anim) if anim and mesh.cls == "SkeletalMesh" else None)
            if get("ParticleSystem"):
                sc.effects.append({"name": f"{cat} effect", "system": sc.fx.system(get("ParticleSystem")), "actor": asset.export.name, "level": sc.name, "category": cat, "matrix": m,
                                   "params": par, "mover": None, "state": "idle", "attach": bone, "group": key})
            if get("FXActor"):
                self.actor(sc, get("FXActor"), lambda n, v=(m, bone): v, cat, {**CAR_STATES, "": "idle", "Active": "idle"}, par, key, painted=bool(paint))

    # -- boost -------------------------------------------------------------
    def boost_on(self, sc: Scene, product: str, paint: int, socket, emitters: list, drop=()) -> None:
        """Rocket boost at the exhausts of a car, or at the origin."""
        lib = self.lib
        asset = self.products.asset(product)
        p = lib.props(asset)
        fx = (p.obj("PaintedFXActor") if paint else None) or p.obj("FXActor")
        if fx is None:
            raise ParseError(f"{product} has no effect")
        self.sc = sc
        _, par = self.paint(asset, paint, []) if paint else ([], {})
        fp = lib.props(fx)
        single = "Single" in str(fp.get("BoostEmitterSocketBehavior", ""))
        points = [socket(n) for n in emitters]
        states = {"Active": "boost", "Boost": "boost", "Throttling": "drive", "SuperSonic": "supersonic", "Spawned": "idle"}
        start = len(sc.effects)
        first = {}
        for x in sc.fx.actor(fx):
            if x["kind"] not in ("particles", "flare") or not points:
                continue
            trait = next((lib.resolve(q, i) for q, i in self._traits(fx, x["name"]) if (r := lib.resolve(q, i)) and r.cls == "FXTrait_BoostParticle_TA"), None)
            if single:
                m = points[0][0].copy()
                m[3, :3] = np.mean([q[0][3, :3] for q in points], 0)
                first[x["name"]] = [(m, points[0][1])]
            elif trait is not None:
                first[x["name"]] = points
        self.actor(sc, fx, socket, "Boost", states, par, "boost", first, painted=bool(paint))
        if drop:
            sc.effects[start:] = [e for e in sc.effects[start:] if e["name"] not in drop]
        if not single and len(points) > 1:           # the second exhaust may use its own system or values
            seen = collections.Counter()
            for e in sc.effects[start:]:
                seen[e["name"]] += 1
                if seen[e["name"]] < 2:
                    continue
                for q, i in self._traits(fx, e["name"]):
                    t = lib.resolve(q, i)
                    if t and t.cls == "FXTrait_BoostParticle_TA":
                        tp = lib.props(t)
                        if tp.obj("DuplicateParticle"):
                            e["system"] = sc.fx.system(tp.obj("DuplicateParticle"))
                        e["params"] = {**e["params"], **sc.fx.parameters(tp.get("DuplicateParameters")), **par}

    def _traits(self, fx: Ref, name: str) -> list:
        cur, seen = fx, 0
        while cur is not None and seen < 8:
            seen += 1
            p = self.lib.props(cur)
            pkg = next((k for k, v in p.chain if "Attachments" in v), cur.pkg)
            for x in p.get("Attachments") or []:
                if isinstance(x, dict) and str(x.get("Name")) == name:
                    return [(pkg, i) for i in refs(x.get("Traits"))]
            cur = p.obj("Parent")
        return []

    def boost(self, product: str, paint: int = 0, name: str = "Boost") -> Scene:
        """A boost on its own, leaving the origin towards -X."""
        sc = self.scene(name)
        self.boost_on(sc, product, paint, lambda n: (np.eye(4), None), [])
        if not sc.effects:
            raise ParseError(f"{product} has no particles")
        return sc

    # -- goal explosion ----------------------------------------------------
    def explosion(self, product: str, paint: int = 0, team: int = 0, name: str = "Explosion") -> Scene:
        lib = self.lib
        sc = self.sc = self.scene(name)
        asset = self.products.asset(product)
        fx = (lib.props(asset).obj("PaintedGoalExplosionFX") if paint else None) or lib.props(asset).obj("GoalExplosionFX") or lib.props(asset).obj("FXActor")
        if fx is None:
            raise ParseError(f"{product} has no effect")
        _, par = self.paint(asset, paint, []) if paint else ([], {})
        c = self._teams()[1 if team else 0]
        base = {"teamcolor": {"v": c[0][:3]}, "customcolor": {"v": c[1][:3]}}
        self.actor(sc, fx, lambda n: (np.eye(4), None), "Goal explosion", {"Spawned": "idle", "Active": "idle", "": "idle", f"Team{1 if team else 0}": "idle"}, {**base, **par}, "explosion", painted=bool(paint))
        if not sc.effects and not sc.objects:
            raise ParseError(f"{product} shows nothing")
        sc.one_shot = True
        self.studio(sc)
        return sc


def timeline(sc: Scene) -> float:
    """Seconds until everything that plays once has faded."""
    from ..gl.shared import cascade
    end = 0.0
    for e in sc.effects:
        n = cascade.length(sc.fx.systems[e["system"]], e.get("params"))
        d = e.get("delay", 0.0)
        end = max(end, d + n if n else min(e.get("stop", 2.5), 6.0) + 1.0)
    for o in sc.objects:
        if o.show and o.show[1] < 1e5:
            end = max(end, o.show[1])
    return round(min(max(end, 1.5), 12.0), 3)


def extras(sc: Scene, kind: str) -> dict:
    """What an item's scene.json holds on top of an arena's."""
    out = {"kind": kind}
    if sc.car:
        out["car"] = sc.car
    if sc.one_shot:
        out["timeline"] = sc.timeline or timeline(sc)
    return out
