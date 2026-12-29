"""Reads particle systems and effect actors into the plain description that
``cascade.py`` of the add-on plays."""
from __future__ import annotations

import collections
import struct

import numpy as np

from ..core.library import Library, Ref
from ..core.reader import ParseError
from ..ue3.properties import ObjRef, RawArray
from .transform import compose, srgb_to_linear

INTERPOLATION = {"PSUVIM_None": "", "PSUVIM_Linear": "linear", "PSUVIM_Linear_Blend": "blend", "PSUVIM_Random": "random", "PSUVIM_Random_Blend": "random_blend"}
ALIGN = {"PSA_Square": "square", "PSA_Rectangle": "rectangle", "PSA_Velocity": "velocity", "PSA_TypeSpecific": "square"}
EVENTS = {"EPET_Any": "any", "EPET_Spawn": "spawn", "EPET_Death": "death", "EPET_Collision": "collision", "EPET_Burst": "burst", "EPET_Kismet": "kismet"}
# Centimetres that fill half the screen at the default camera distance (270 cm) and field of view (110 degrees).
FLARE = 385.0
SILENT = {"RequiredModule", "SourceMovement", "TrailSource", "EventGenerator", "EventReceiverSpawn", "LocationMesh"}


def refs(v) -> list:
    """Object indices of an array property that could not be typed."""
    if isinstance(v, RawArray) and len(v.data) == 4 * v.count:
        return list(struct.unpack(f"<{v.count}i", v.data))
    if isinstance(v, list):
        return [x.index for x in v if isinstance(x, ObjRef)]
    return []


def _floats(v) -> list:
    if isinstance(v, RawArray) and len(v.data) == 4 * v.count:
        return [round(float(x), 6) for x in struct.unpack(f"<{v.count}f", v.data)]
    return []


class EffectReader:
    def __init__(self, lib: Library, problems: list | None = None):
        self.lib, self.problems = lib, problems if problems is not None else []
        self.systems: dict = {}              # path -> description
        self.materials: dict = {}            # (path, kind) -> Ref
        self.meshes: dict = {}               # path -> Ref
        self.unsupported = collections.Counter()

    # -- distributions -----------------------------------------------------
    def _object(self, ref: Ref, dim: int) -> dict | None:
        p, c = self.lib.props(ref), ref.cls
        vec = lambda k, d=0.0: list(np.resize(np.atleast_1d(p.get(k, d)), dim).astype(float))
        if "ConstantCurveParticleParameter" in c:
            return {"curve": [[x.get("InVal", 0.0), list(np.atleast_1d(x.get("OutVal", 0.0)).astype(float)), x.get("ParameterName")] for x in p.get("Points") or [] if isinstance(x, dict)] or [[0, [0.0] * dim]]}
        if "ParticleParameter" in c or "SoundParameter" in c:
            mode = {"DPM_Normal": 0, "DPM_Abs": 1, "DPM_Direct": 2}
            names = ["ParamMode"] if dim == 1 else ["ParamModes", "ParamModes[1]", "ParamModes[2]"]
            d = {"param": str(p.get("ParameterName", "None")), "const": vec("Constant"), "modes": [mode.get(str(p.get(n, "DPM_Normal")), 0) for n in names]}
            if any(m != 2 for m in d["modes"]):
                d["in"], d["out"] = [vec("MinInput"), vec("MaxInput", 1.0)], [vec("MinOutput"), vec("MaxOutput", 1.0)]
            return d
        lock = {"EDVLF_XY": 1, "EDVLF_XZ": 2, "EDVLF_YZ": 3, "EDVLF_XYZ": 4}.get(str(p.get("LockedAxes")), 0) if dim == 3 else 0

        def same(v):                         # axes tied together follow the first of them
            v = list(v)
            for a, b in {1: ((1, 0),), 2: ((2, 0),), 3: ((2, 1),), 4: ((1, 0), (2, 0))}.get(lock, ()):
                v[a] = v[b]
            return v
        if "ConstantCurve" in c:
            curve = p.struct("ConstantCurve")
            return {"curve": [[x.get("InVal", 0.0), same(np.atleast_1d(x.get("OutVal", 0.0)).astype(float))] for x in curve.get("Points") or [] if isinstance(x, dict)] or [[0, [0.0] * dim]]}
        if "UniformRange" in c:
            lo, hi = np.minimum(vec("MinLow"), vec("MinHigh")), np.maximum(vec("MaxLow"), vec("MaxHigh"))
            return {"op": 2, "lock": lock, "v": [0, 0, *lo.tolist(), *hi.tolist()]}
        if "Uniform" in c and "Curve" not in c:
            lo, hi = vec("Min"), vec("Max")
            for i in range(3 if dim == 3 else 0):
                flag = str(p.get(f"MirrorFlags[{i}]" if i else "MirrorFlags"))
                lo[i] = hi[i] if flag == "EDVMF_Same" else -hi[i] if flag == "EDVMF_Mirror" else lo[i]
            return {"op": 2, "lock": lock, "v": [0, 0, *lo, *hi]}
        if "Constant" in c:
            return {"v": [0, 0, *same(vec("Constant"))]}
        self.unsupported[f"{c} values"] += 1
        return None

    def _raw(self, pkg, d: dict, dim: int) -> dict | None:
        """A distribution struct with every field present."""
        table, obj = _floats(d.get("LookupTable")), d.get("Distribution")
        if len(table) > 2:
            out = {"v": table}
            if d.get("LookupTableTimeScale"):
                out["ts"], out["t0"] = d["LookupTableTimeScale"], d.get("LookupTableStartTime", 0.0)
            if d.get("Op", 1) > 1:
                out["op"] = d["Op"]
            if d.get("Type"):
                out["lock"] = d["Type"]
            return out
        ref = self.lib.resolve(pkg, obj) if isinstance(obj, ObjRef) and obj else None
        return self._object(ref, dim) if ref else None

    def dist(self, p, name: str, dim: int) -> dict | None:
        """Module property merged through its archetypes and class defaults."""
        merged, owner = {}, None
        for pkg, d in p.chain:
            v = d.get(name)
            if not isinstance(v, dict):
                continue
            for k, x in v.items():
                if k == "Distribution":
                    if owner is None:
                        owner = pkg
                        if x:
                            ref = self.lib.resolve(pkg, x)
                            if ref is not None and not (isinstance(v.get("LookupTable"), RawArray) and v["LookupTable"].count > 2):
                                got = self._object(ref, dim)
                                if got:
                                    return got
                elif k not in merged:
                    merged[k] = x
        return self._raw(owner, merged, dim) if merged else None

    # -- modules -----------------------------------------------------------
    def _module(self, ref: Ref) -> dict | None:
        p = self.lib.props(ref)
        t = ref.cls.replace("ParticleModule", "").replace("_Seeded", "")
        if p.get("bEnabled", True) is False:
            return None
        g, dims, m = p.get, {}, {"t": t}

        def d(key, prop, dim):
            m[key], dims[key] = self.dist(p, prop, dim), dim
        axes = lambda pre: [bool(g(pre + a, True)) for a in "XYZ"]
        if t == "Lifetime":
            d("life", "LifeTime", 1)
        elif t == "Size":
            d("size", "StartSize", 3)
        elif t == "Color":
            d("color", "StartColor", 3); d("alpha", "StartAlpha", 1)
            m["clamp"] = bool(g("bClampAlpha", True))
        elif t == "ColorOverLife":
            d("color", "ColorOverLife", 3); d("alpha", "AlphaOverLife", 1)
        elif t == "ColorScaleOverLife":
            d("color", "ColorScaleOverLife", 3); d("alpha", "AlphaScaleOverLife", 1)
            m["emitter_time"] = bool(g("bEmitterTime", False))
        elif t == "Location":
            d("loc", "StartLocation", 3)
            if g("DistributeOverNPoints", 0):
                m["points"] = g("DistributeOverNPoints")
        elif t in ("LocationPrimitiveSphere", "LocationPrimitiveCylinder"):
            d("loc", "StartLocation", 3); d("radius", "StartRadius", 1); d("vscale", "VelocityScale", 1)
            m.update(pos=axes("Positive_"), neg=axes("Negative_"), surface=bool(g("SurfaceOnly", False)), velocity=bool(g("Velocity", False)))
            if t.endswith("Cylinder"):
                d("height", "StartHeight", 1)
                m["axis"] = "XYZ".index(str(g("HeightAxis", "PMLPC_HEIGHTAXIS_Z"))[-1])
                m["radial"] = bool(g("RadialVelocity", True))
        elif t == "Velocity":
            d("vel", "StartVelocity", 3); d("radial", "StartVelocityRadial", 1)
            m["world"], m["owner_scale"] = bool(g("bInWorldSpace", False)), bool(g("bApplyOwnerScale", False))
        elif t == "VelocityCone":
            d("angle", "Angle", 1); d("speed", "Velocity", 1)
            m["dir"] = list(g("Direction", (0.0, 0.0, 1.0)))
        elif t == "VelocityOverLifetime":
            d("mul", "VelOverLife", 3)
            m["world"], m["absolute"] = bool(g("bInWorldSpace", False)), bool(g("Absolute", False))
        elif t == "VelocityInheritParent":
            d("scale", "Scale", 3)
            m["max"] = g("MaxAddedVelocity", -1.0)
        elif t in ("Acceleration", "AccelerationOverLifetime"):
            d("acc", "Acceleration" if t == "Acceleration" else "AccelOverLife", 3)
            m["world"], m["owner_scale"] = bool(g("bAlwaysInWorldSpace", False)), bool(g("bApplyOwnerScale", False))
        elif t == "Rotation":
            d("rot", "StartRotation", 1)
        elif t == "RotationRate":
            d("rate", "StartRotationRate", 1)
        elif t == "RotationRateMultiplyLife":
            d("mul", "LifeMultiplier", 1)
        elif t == "MeshRotation":
            d("rot", "StartRotation", 3)
        elif t == "MeshRotationRate":
            d("rate", "StartRotationRate", 3)
        elif t == "MeshRotationRateMultiplyLife":
            d("mul", "LifeMultiplier", 3)
        elif t == "MeshRotationRateOverLife":
            d("rate", "RotRate", 3)
            m["scale_rate"] = bool(g("bScaleRotRate", False))
        elif t == "SizeMultiplyLife":
            d("mul", "LifeMultiplier", 3)
            m["axes"] = axes("Multiply")
        elif t == "SizeScale":
            d("mul", "SizeScale", 3)
            m["axes"] = axes("Enable")
        elif t == "SizeScaleByTime":
            d("mul", "SizeScaleByTime", 3)
            m["axes"] = axes("bEnable")
        elif t == "SizeMultiplyVelocity":
            d("mul", "VelocityMultiplier", 3)
            m.update(axes=axes("Multiply"), min=list(g("CapMinSize", (0, 0, 0))), max=list(g("CapMaxSize", (0, 0, 0))))
        elif t == "SubUV":
            d("index", "SubImageIndex", 1)
        elif t == "SubUVMovie":
            d("fps", "FrameRate", 1)
            m["start"], m["emitter_time"] = g("StartingFrame", 1), bool(g("bUseEmitterTime", False))
        elif t == "CameraOffset":
            d("offset", "CameraOffset", 1)
        elif t == "SpawnPerUnit":
            d("per_unit", "SpawnPerUnit", 1)
            m.update(scalar=g("UnitScalar", 50.0), tolerance=g("MovementTolerance", 0.1), max=g("MaxFrameDistance", 0.0),
                     no_rate=bool(g("bIgnoreSpawnRateWhenMoving", False)) or g("bProcessSpawnRate", True) is False,
                     ignore="".join(a for a in "xyz" if g(f"bIgnoreMovementAlong{a.upper()}", False)))
        elif t == "SourceMovement":
            d("scale", "SourceMovementScale", 3)
        elif t == "Orbit":
            d("offset", "OffsetAmount", 3); d("rotation", "RotationAmount", 3); d("rate", "RotationRateAmount", 3)
            o, r, v = p.struct("OffsetOptions"), p.struct("RotationOptions"), p.struct("RotationRateOptions")
            m.update(chain={"EOChainMode_Add": "add", "EOChainMode_Scale": "scale"}.get(str(g("ChainMode")), "link"), offset_update=bool(o.get("bProcessDuringUpdate")),
                     offset_emitter=bool(o.get("bUseEmitterTime")), rotation_update=bool(r.get("bProcessDuringUpdate")),
                     rate_update=bool(v.get("bProcessDuringUpdate")), rate_emitter=bool(v.get("bUseEmitterTime")))
        elif t == "LocationEmitter":
            m.update(source=str(g("EmitterName", "")), random=str(g("SelectionMethod")) != "ELESM_Sequential", velocity=bool(g("InheritSourceVelocity", False)),
                     vscale=g("InheritSourceVelocityScale", 1.0), rotation=bool(g("bInheritSourceRotation", False)))
        elif t == "LocationEmitterDirect":
            m["source"] = str(g("EmitterName", ""))
        elif t == "LocationDirect":
            d("loc", "Location", 3); d("off", "LocationOffset", 3); d("fac", "ScaleFactor", 3)
        elif t == "TrailSource":
            m.update(method="particle" if str(g("SourceMethod")) == "PET2SRCM_Particle" else "actor" if str(g("SourceMethod")) == "PET2SRCM_Actor" else "default", source=str(g("SourceName", "")))
        elif t in ("BeamSource", "BeamTarget"):
            k = t[4:]
            d("point", k, 3)
            m.update(method={"Actor": "actor", "Emitter": "emitter", "Particle": "particle", "UserSet": "user"}.get(str(g(f"{k}Method", "")).split("_")[-1], "default"),
                     source=str(g(f"{k}Name", "")), absolute=bool(g(f"b{k}Absolute", False)))
        elif t == "BeamNoise":
            if not (g("bLowFreq_Enabled", False)):
                return None
            d("range", "NoiseRange", 3)
            m.update(points=int(g("Frequency", 0)), hold=float(g("NoiseLockTime", 0.0)), smooth=bool(g("bSmooth", False)), taper=bool(g("bTargetNoise", False)))
        elif t == "Collision":
            d("damp", "DampingFactor", 3); d("damp_rot", "DampingFactorRotation", 3); d("max", "MaxCollisions", 1)
            m["done"] = {"EPCC_Kill": "kill", "EPCC_FreezeTranslation": "translation", "EPCC_FreezeRotation": "rotation"}.get(str(g("CollisionCompletionOption", "EPCC_Kill")), "movement")
        elif t == "EventGenerator":
            m["events"] = [{"type": EVENTS.get(str(e.get("Type")), "spawn"), "name": str(e.get("CustomName", "None"))} for e in g("Events") or [] if isinstance(e, dict)]
        elif t == "EventReceiverSpawn":
            d("count", "SpawnCount", 1); d("vscale", "InheritVelocityScale", 3)
            m.update(event=str(g("EventName", "None")), kind=EVENTS.get(str(g("EventGeneratorType", "EPET_Any")), "any"), velocity=bool(g("bInheritVelocity", False)))
        elif t == "ParameterDynamic":
            m["params"] = []
            pkg = next((k for k, v in p.chain if "DynamicParams" in v), ref.pkg)
            method = {"EDPV_UserSet": "user", "EDPV_VelocityX": "x", "EDPV_VelocityY": "y", "EDPV_VelocityZ": "z", "EDPV_VelocityMag": "mag"}
            for x in g("DynamicParams") or []:
                if isinstance(x, dict):
                    m["params"].append({"value": self._raw(pkg, x.get("ParamValue") or {}, 1), "spawn_only": bool(x.get("bSpawnTimeOnly")), "emitter_time": bool(x.get("bUseEmitterTime")),
                                        "method": method.get(str(x.get("ValueMethod")), "user"), "scale_velocity": bool(x.get("bScaleVelocityByParamValue"))})
        elif t in ("AttractorPoint", "AttractorParticle"):
            d("range", "Range", 1); d("strength", "Strength", 1)
            m["by_distance"], m["override"] = bool(g("bStrengthByDistance", True) and g("StrengthByDistance", True)), bool(g("bOverrideVelocity", False))
            if t.endswith("Point"):
                d("pos", "Position", 3)
            else:
                m["source"] = str(g("EmitterName", ""))
        elif t == "KillBox":
            d("lo", "LowerLeftCorner", 3); d("hi", "UpperRightCorner", 3)
            m["inside"], m["absolute"] = bool(g("bKillInside", False)), bool(g("bAbsolute", False))
        elif t == "KillHeight":
            d("height", "Height", 1)
            m["floor"], m["absolute"] = bool(g("bFloor", False)), bool(g("bAbsolute", False))
        elif t == "OrientationAxisLock":
            f = str(g("LockAxisFlags", "EPAL_NONE")).replace("EPAL_", "").lower()
            if f == "none":
                return None
            m["axis"] = f
        elif t in ("LocationSkelVertSurface_X", "LocationSkelVertSurface"):
            m.update(t="LocationMesh", actor=str(g("SkelMeshActorParamName", "")), points=[])
        elif t in ("MeshMaterial", "MaterialByParameter"):
            m["materials"] = [r for i in refs(g("MeshMaterials") or g("DefaultMaterials")) if (r := self.lib.resolve(p.chain[0][0], i))]
        else:
            self.unsupported[t] += 1
            return None
        if dims:
            m["dims"] = dims
        return m

    def material(self, ref: Ref | None, kind: str) -> str | None:
        if ref is None:
            return None
        k = ref.path + {"sprite": "|sprite", "trail": "|trail", "flare": "|flare"}.get(kind, "|mesh")
        self.materials.setdefault(k, (ref, kind))
        return k

    def system(self, ref: Ref) -> str | None:
        """Register a ParticleSystem; returns its key."""
        if ref.path in self.systems:
            return ref.path
        p = self.lib.props(ref)
        out = {"name": ref.export.name, "path": ref.path, "warmup": float(p.get("WarmupTime", 0.0)), "emitters": []}
        self.systems[ref.path] = out
        for er in p.objs("Emitters"):
            if er is None:
                continue
            ep = self.lib.props(er)
            lods = [x for x in ep.objs("LODLevels") if x]
            if not lods or ep.get("bCookedOut"):
                continue
            lod = self.lib.props(lods[0])
            if lod.get("bEnabled", True) is False:
                continue
            try:
                e = self._emitter(ref, er, ep, lod)
            except (ParseError, struct.error, KeyError, ValueError) as ex:
                self.problems.append(f"{er.path}: {ex}")
                continue
            if e:
                out["emitters"].append(e)
        return ref.path

    def _emitter(self, system, er, ep, lod) -> dict | None:
        rm, sm, tm = lod.obj("RequiredModule"), lod.obj("SpawnModule"), lod.obj("TypeDataModule")
        if rm is None or sm is None:
            return None
        r, s = self.lib.props(rm), self.lib.props(sm)
        g = r.get
        kind, typ = "sprite", {}
        if tm is not None:
            t = self.lib.props(tm)
            if tm.cls == "ParticleModuleTypeDataMesh":
                mesh = t.obj("Mesh")
                if mesh is None or mesh.cls != "StaticMesh":
                    return None
                kind = "mesh"
                facing = str(t.get("CameraFacingOption", "XAxisFacing_NoUp")) if t.get("bCameraFacing") else ""
                self.meshes[mesh.path] = mesh
                typ = {"mesh": mesh.path, "rotation": [t.get("Roll", 0.0), t.get("Pitch", 0.0), t.get("Yaw", 0.0)], "facing": facing,
                       "spin": bool(t.get("bApplyParticleRotationAsSpin")), "lock": str(t.get("AxisLockOption", "EPAL_NONE")).replace("EPAL_", "").lower()}
            elif tm.cls == "ParticleModuleTypeDataRibbon":
                kind = "trail"
                up = {"Trails_SourceUp": "source", "Trails_WorldUp": "world", "Trails_SourceSideIsUp": "side"}.get(str(t.get("RenderAxis")), "camera")
                typ = {"tiling": t.get("TilingDistance", 0.0), "step": t.get("DistanceTessellationStepSize", 15.0), "max_particles": t.get("MaxParticleInTrailCount", 500),
                       "max_trails": t.get("MaxTrailCount", 1), "sheets": t.get("SheetsPerTrail", 1), "up": up, "first": bool(t.get("bSpawnInitialParticle"))}
            elif tm.cls == "ParticleModuleTypeDataBeam2":
                kind = "trail"
                typ = {"beam": True, "count": int(t.get("MaxBeamCount", 1)), "tiling": t.get("TextureTileDistance", 0.0), "points": int(t.get("InterpolationPoints", 0)),
                       "sheets": t.get("Sheets", 1), "up": "camera", "distance": self.dist(t, "Distance", 1) if str(t.get("BeamMethod")) == "PEB2M_Distance" else None}
            else:
                self.unsupported[tm.cls.replace("ParticleModule", "")] += 1
                return None
        req = {"local": bool(g("bUseLocalSpace", False)), "duration": g("EmitterDuration", 1.0), "delay": g("EmitterDelay", 0.0), "loops": g("EmitterLoops", 0),
               "delay_first": bool(g("bDelayFirstLoopOnly", False)), "sub": [max(g("SubImages_Horizontal", 1), 1), max(g("SubImages_Vertical", 1), 1)],
               "interp": INTERPOLATION.get(str(g("InterpolationMethod")), ""), "image_changes": g("RandomImageChanges", 0),
               "align": ALIGN.get(str(g("ScreenAlignment", "PSA_Square")), "square"), "max_draw": g("MaxDrawCount", 500) if g("bUseMaxDrawCount", True) else 5000}
        if str(ep.get("EmitterRenderMode")) == "ERM_None":
            req["hidden"] = True
        mods = [m for x in lod.objs("Modules") if x and (m := self._module(x))]
        mat, slots = r.obj("Material"), None
        for m in mods:
            if m["t"] in ("MeshMaterial", "MaterialByParameter"):
                slots = m["materials"]
            if m["t"] == "OrientationAxisLock":
                req["lock"] = m["axis"]
        mods = [m for m in mods if m["t"] not in ("MeshMaterial", "MaterialByParameter", "OrientationAxisLock")]
        e = {"name": str(ep.get("EmitterName", er.export.name)), "kind": kind, "required": req, "type": typ, "modules": mods,
             "spawn": {"rate": self.dist(s, "Rate", 1), "scale": self.dist(s, "RateScale", 1), "process_rate": bool(s.get("bProcessSpawnRate", True)),
                       "bursts": [[b.get("Count", 0), b.get("CountLow", -1), b.get("Time", 0.0)] for b in s.get("BurstList") or [] if isinstance(b, dict)]}}
        if kind == "mesh":
            if slots:
                e["materials"] = [self.material(x, kind) for x in slots]
            elif self.lib.props(tm).get("bOverrideMaterial") and mat:
                e["materials"] = [self.material(mat, kind)]
            else:
                e["own_materials"] = True
        else:
            if kind == "sprite" and mat is not None and "fullscreen" in mat.path.lower():
                note = f"{mat.path}: repaints the whole arena from the game's depth buffer while the explosion lasts; left out"
                if note not in self.problems:
                    self.problems.append(note)
                return None
            e["materials"] = [self.material(mat or self.lib.find("EngineMaterials.DefaultParticle"), kind)]
        return e

    def flare(self, ref: Ref, tint) -> str:
        """Register a lens flare as sprites that face the camera; returns its key.

        The game gives flares a size on the screen. Here they get the size they have
        from the game's usual camera distance, see FLARE."""
        tint = [round(float(x), 4) for x in tint]
        key = f"{ref.path}#{','.join(map(str, tint))}"
        if key in self.systems:
            return key
        p = self.lib.props(ref)
        out = self.systems[key] = {"name": ref.export.name, "path": key, "warmup": 0.0, "flare": True, "emitters": []}

        def value(e, name, dim, default):
            d = self._raw(ref.pkg, e.get(name) or {}, dim)
            v = (d or {}).get("v") or ((d or {}).get("curve") or [[0, None]])[0][1] or (d or {}).get("const")
            if not v:
                return [default] * dim
            return list(np.resize(v[2:] if len(v) >= dim + 2 else v, dim).astype(float))
        const = lambda v: {"v": [0, 0, *map(float, v)]}
        for i, e in enumerate([p.struct("SourceElement"), *(p.get("Reflections") or [])]):
            if not isinstance(e, dict) or not e.get("bIsEnabled", True) or abs(float(e.get("RayDistance", 0.0))) > 0.02:
                continue                            # the others wander over the screen, away from the light
            mats = [r for x in refs(e.get("LFMaterials")) if (r := self.lib.resolve(ref.pkg, x))]
            size = np.array(e.get("Size", (0, 0, 0))[:2], float) * value(e, "Scaling", 1, 1.0)[0] * np.array(value(e, "AxisScaling", 3, 1.0)[:2]) * FLARE
            color = np.array(value(e, "Color", 3, 1.0)) * (tint[:3] if e.get("bModulateColorBySource", True) else 1.0)
            if not mats or size.min() <= 0 or color.max() <= 0:
                continue
            mods = [{"t": "Size", "size": const([*size, size[0]]), "dims": {"size": 3}},
                    {"t": "Color", "color": const(color), "alpha": const(value(e, "Alpha", 1, 1.0)), "clamp": False, "dims": {"color": 3, "alpha": 1}}]
            turn = value(e, "Rotation", 1, 0.0)[0]
            if turn:
                mods.append({"t": "Rotation", "rot": const([turn]), "dims": {"rot": 1}})
            out["emitters"].append({
                "name": f"{ref.export.name} {i}", "kind": "sprite", "type": {}, "modules": mods, "materials": [self.material(mats[0], "flare")],
                "required": {"local": True, "duration": 1.0, "delay": 0.0, "loops": 1, "delay_first": False, "sub": [1, 1], "interp": "", "image_changes": 0, "align": "rectangle", "max_draw": 4},
                "spawn": {"rate": const([0.0]), "scale": const([1.0]), "process_rate": True, "bursts": [[1, -1, 0.0]]}})
        return key

    # -- effect actors -----------------------------------------------------
    @staticmethod
    def parameters(items, colors=None) -> dict:
        """Named values a component hands to its particles."""
        out = {}
        for x in items or []:
            if not isinstance(x, dict) or "Name" not in x:
                continue
            t, k = str(x.get("ParamType", "")), str(x["Name"]).lower()
            if t == "PSPT_Vector":
                out[k] = {"v": list(x.get("Vector", (0, 0, 0)))}
            elif t == "PSPT_VectorRand":
                out[k] = {"lo": list(x.get("Vector_Low", (0, 0, 0))), "hi": list(x.get("Vector", (0, 0, 0)))}
            elif t == "PSPT_Scalar":
                out[k] = {"v": [x.get("Scalar", 0.0)]}
            elif t == "PSPT_ScalarRand":
                out[k] = {"lo": [x.get("Scalar_Low", 0.0)], "hi": [x.get("Scalar", 0.0)]}
            elif t == "PSPT_Color":
                out[k] = {"v": srgb_to_linear(x.get("Color", (255, 255, 255, 255)))}
        return out

    def actor(self, ref: Ref, world=None) -> list:
        """Everything an effect actor shows: [{kind, name, ref, matrix, delay, ...}]."""
        chain, cur = [], ref
        while cur is not None and len(chain) < 8:
            chain.append(cur)
            cur = self.lib.props(cur).obj("Parent")
        out, seen = [], set()
        for a in chain:
            p = self.lib.props(a)
            local = compose(p.get("PrePivot", (0, 0, 0)) if False else (0, 0, 0), (0, 0, 0), p.get("DrawScale", 1.0), p.get("DrawScale3D", (1, 1, 1)))
            pkg = next((k for k, v in p.chain if "Attachments" in v), a.pkg)
            for x in p.get("Attachments") or []:
                if not isinstance(x, dict):
                    continue
                c = self.lib.resolve(pkg, x.get("Component"))
                if c is None or c.key in seen:
                    continue
                seen.add(c.key)
                cp = self.lib.props(c)
                m = compose(cp.get("Translation", (0, 0, 0)), cp.get("Rotation", (0, 0, 0)), cp.get("Scale", 1.0), cp.get("Scale3D", (1, 1, 1))) @ local
                item = {"name": str(x.get("Name", c.export.name)), "component": c, "matrix": m, "delay": float(x.get("AttachDelay", 0.0)), "off": float(x.get("DetachDelay", 0.0)),
                        "life": float(x.get("LifeTime", 0.0)), "socket": str(x.get("SocketOrBoneName", "None")), "on": [pkg.object_path(i) if i else "" for k in ("AttachAny", "AttachAll") for i in refs(x.get(k))],
                        "all": [pkg.object_path(i) for i in refs(x.get("AttachAll")) if i],
                        "until": [pkg.object_path(i) for i in refs(x.get("DetachAny")) if i], "actor": str((x.get("AttachToParameterActor") or {}).get("Parameter", "None")), "bone": str(x.get("SkeletalMeshAttachName", "None"))}
                par = dict(self.parameters(cp.get("InstanceParameters")))
                for i in refs(x.get("Traits")):
                    tr = self.lib.resolve(pkg, i)
                    if tr:
                        for k, v in self.parameters(self.lib.props(tr).get("SharedParameters")).items():
                            par.setdefault(k, v)
                item["params"] = par
                if "ParticleSystem" in c.cls:
                    t = cp.obj("Template")
                    if t is None:
                        continue
                    item["kind"], item["system"] = "particles", self.system(t)
                    item["sort"] = cp.get("TranslucencySortPriority", 0)
                elif "LensFlareComponent" in c.cls:
                    t = cp.obj("Template")
                    if t is None:
                        continue
                    item["kind"], item["flare"] = "flare", t
                    item["tint"] = str(cp.get("SourceColorParamName", "None")).lower(), list(cp.get("SourceColor", (1.0, 1.0, 1.0, 1.0)))
                elif c.cls in ("StaticMeshComponent", "StaticMeshComponent_TA"):
                    item["kind"] = "mesh"
                elif "SkeletalMeshComponent" in c.cls:
                    item["kind"] = "skeletal"
                elif "LightComponent" in c.cls:
                    item["kind"] = "light"
                else:
                    item["kind"] = c.cls
                out.append(item)
        return out
