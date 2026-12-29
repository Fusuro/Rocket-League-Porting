"""Writes an arena to a self-contained folder that the Blender add-on imports."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np


from .. import __version__
from ..core.install import map_name
from ..core.library import Library, Ref
from ..core.reader import ParseError
from ..scene.extract import Extractor, Scene
from ..scene.transform import UNIT, compose, to_blender
from ..shader.cache import ShaderCache
from ..shader.dxbc import Unsupported
from ..shader.evaluate import covers, evaluate, neutral_inputs
from ..shader.program import displacement, translate
from ..ue3.anim import pose, read_sequence, rest_pose, skin_matrices
from ..ue3.lightmap import LightMap1D, LightMap2D
from ..ue3.material import MaterialInfo, read_material
from ..ue3.properties import RawArray
from ..ue3.skeletalmesh import read_skeletal_mesh
from ..ue3.staticmesh import read_static_mesh
from ..ue3.texture import Texture, load_pixels, read_texture
from .images import cube_to_equirect, shrink, write_hdr, write_png

FORMAT = 1


class Cancelled(Exception):
    pass


@dataclass
class Options:
    max_texture: int = 0              # 0 keeps the original resolution
    lods: bool = False
    include_hidden: bool = True
    categories: tuple = ()            # empty = everything
    baked_lighting: bool = True
    effects: bool = True              # particle systems
    motion: bool = True               # moving objects and skeletal animation
    scripted_levels: bool = False     # also load levels the game only streams in tutorials or menus


def lit_translucent(info: MaterialInfo) -> bool:
    return info.lighting != "MLM_Unlit" and info.blend not in ("BLEND_Opaque", "BLEND_Masked", "BLEND_SoftMasked", "BLEND_DitheredTranslucent")


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:120]


class Memo:
    """Work kept between exports to the same folder, so a changed vehicle only pays for what changed."""

    def __init__(self):
        self.meshes, self.textures, self.programs, self.materials, self.means = {}, {}, {}, {}, {}


class Exporter:
    def __init__(self, lib: Library, shaders: ShaderCache | None, log=lambda level, msg: None,
                 progress=lambda f, msg: None, cancelled=lambda: False, memo: Memo | None = None):
        self.lib, self.shaders, self.keep, self.memo = lib, shaders, memo is not None, memo or Memo()
        self.log, self.progress, self.cancelled = log, progress, cancelled

    def _check(self):
        if self.cancelled():
            raise Cancelled()

    def team_colors(self) -> list:
        """Default palettes stored in the game's team archetypes."""
        out = []
        for i in (0, 1):
            r = self.lib.find(f"Archetypes.Teams.Team{i}")
            v = self.lib.own_props(r).get("DefaultColorList") if r else None
            if isinstance(v, RawArray) and v.count >= 2:
                f = struct.unpack(f"<{v.count * 4}f", v.data)
                # Stored gamma-encoded, like the colours players pick in the menus.
                out.append([[x ** 2.2 for x in f[j:j + 3]] + [f[j + 3]] for j in range(0, len(f), 4)])
        if len(out) == 2:
            return out
        self.log("warning", "Team palettes not found; using plain blue and orange")
        return [[[0.1, 0.45, 1, 1]] * 3, [[1, 0.4, 0.1, 1]] * 3]

    def run(self, package: str, out_root: str, opt: Options | None = None) -> str:
        opt = opt or Options()
        t0 = time.time()
        self.progress(0.0, "Reading arena")
        scene = Extractor(self.lib, self.log, opt.scripted_levels).run(package, lambda f, m: self.progress(0.02, m))
        self._check()
        if not opt.effects:
            scene.effects = []
        if opt.categories:
            scene.objects = [o for o in scene.objects if o.category in opt.categories]
        if not opt.include_hidden:
            scene.objects = [o for o in scene.objects if not o.hidden]
        return self.write(scene, map_name(self.lib.cooked, package), out_root, opt, t0, source=package)

    def write(self, scene: Scene, package: str, out_root: str, opt: Options, t0: float, **extra) -> str:
        """Export a scene, extracted from an arena or put together from an item."""
        out = os.path.join(out_root, package)
        for d in ("meshes", "textures", "lighting"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        self.report = {"extracted": collections.Counter(), "approximated": list(scene.notes), "unrecovered": [], "problems": list(scene.problems)}
        self.teams = self.team_colors()
        self.textures: dict = {}
        self.jobs: list = []
        meshes = self._meshes(scene, out, opt)
        self.item = "kind" in extra                         # a vehicle or item: lit by lamps, nothing baked
        materials = self._materials(scene, meshes)
        movers, poses = self._motion(scene, meshes, out, opt)
        lighting = self._lighting(scene, meshes, out) if opt.baked_lighting else {}
        self._textures(out, opt)
        if self.item:                                # no arena around it to reflect
            films = [t["doc"] for t in self.textures.values() if t["doc"].get("kind") == "capture"]
            if films:
                write_png(os.path.join(out, "lighting", "studio.png"), studio())
            for t in films:
                t["file"] = "lighting/studio.png"
        self._simplify(materials, out)
        for what, n in scene.skipped.most_common():
            self.report["unrecovered"].append(f"{n} x {what}")
        doc = {
            "format": FORMAT, "tool": f"Rocket League Porting Tool {__version__}", "map": package,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "unit": "metres, right-handed, Z up (1 Unreal unit = 1 cm)",
            "options": asdict(opt), "levels": scene.levels, "team_colors": self.teams,
            "world": scene.world, "fogs": scene.fogs, "sky": scene.sky, "captures": scene.captures, "lights": scene.lights,
            "meshes": {k: v["doc"] for k, v in meshes.items()}, "materials": materials,
            "textures": {k: v["doc"] for k, v in self.textures.items()}, "objects": self._objects(scene, meshes, lighting, poses),
            "movers": movers, "systems": scene.fx.systems if scene.fx else {},
            "effects": [{**e, "matrix": np.round(e["matrix"], 6).tolist(), "mover": e["mover"] if e.get("mover") in movers else None} for e in scene.effects],
            "report": {**self.report, "extracted": dict(self.report["extracted"])}, "seconds": round(time.time() - t0, 1), **extra,
        }
        path = os.path.join(out, "scene.json")
        old = _files(path)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
        os.replace(path + ".tmp", path)
        for name in () if self.keep else old - _files(path):          # left over from an earlier extraction of this arena
            try:
                os.remove(os.path.join(out, name))
            except OSError:
                pass
        self.progress(1.0, "Done")
        return path

    # -- meshes ------------------------------------------------------------
    def _meshes(self, scene: Scene, out: str, opt: Options) -> dict:
        refs = {}
        for o in scene.objects:
            refs.setdefault(o.mesh.path, o.mesh)
        refs.update(scene.fx.meshes if scene.fx else {})
        done, hashes = {}, {}
        for i, (path, ref) in enumerate(refs.items()):
            self._check()
            self.progress(0.05 + 0.15 * i / max(1, len(refs)), f"Mesh {ref.export.name}")
            if path in self.memo.meshes:
                done[path] = self.memo.meshes[path]
                self.report["extracted"]["meshes"] += 1
                self.report["extracted"]["skeletal meshes"] += "origin" in done[path]
                continue
            try:
                skeletal = ref.cls == "SkeletalMesh"
                m = read_skeletal_mesh(ref.pkg, ref.export, 8 if opt.lods else 1) if skeletal else read_static_mesh(ref.pkg, ref.export)
            except (ParseError, struct.error) as ex:
                self.report["problems"].append(f"Mesh {path}: {ex}")
                self.log("error", f"Mesh {path}: {ex}")
                continue
            if not m.lods or not len(m.lods[0].indices):
                continue
            lods = []
            for li, lod in enumerate(m.lods if opt.lods else m.lods[:1]):
                arrays = {
                    "co": (lod.positions * (UNIT, -UNIT, UNIT)).astype(np.float32),
                    "no": (lod.normals * (1, -1, 1)).astype(np.float32),
                    "ta": (lod.tangents * (1, -1, 1, 1)).astype(np.float32),
                    "ix": lod.indices.reshape(-1, 3).astype(np.uint32),
                    "sec": np.array([(s.first_index // 3, s.triangles, s.slot) for s in lod.sections], np.int32),
                    **{f"uv{k}": uv for k, uv in enumerate(lod.uvs)},
                }
                if lod.colors is not None:
                    arrays["col"] = lod.colors
                if skeletal:
                    arrays["bo"], arrays["we"] = lod.bones.astype(np.int32), lod.weights.astype(np.float32)
                h = hashlib.sha1(b"".join(k.encode() + v.tobytes() for k, v in sorted(arrays.items()))).hexdigest()
                if h not in hashes:
                    hashes[h] = f"meshes/{safe_name(ref.export.name)}{f'_LOD{li}' if li else ''}_{h[:6]}.npz"
                    np.savez(os.path.join(out, hashes[h]), **arrays)
                else:
                    self.report["extracted"]["duplicate meshes reused"] += 1
                lods.append(hashes[h])
            l0 = m.lods[0]
            done[path] = {"ref": ref, "sections": l0.sections, "verts": len(l0.positions), "mesh": m, "doc": {
                "name": ref.export.name, "path": path, "file": lods[0], "lods": lods, "verts": len(l0.positions),
                "tris": len(l0.indices) // 3, "uvs": len(l0.uvs), "lightmap_uv": min(getattr(m, "lightmap_uv", 0), len(l0.uvs) - 1),
                "bounds": [round(x * UNIT, 4) for x in m.bounds]}}
            if skeletal:
                rest = rest_pose(m.bones)
                done[path]["origin"] = np.array(to_blender(compose(m.origin, m.rot_origin))).reshape(4, 4)
                done[path]["doc"]["skeleton"] = [{"name": b.name, "parent": b.parent, "rest": [round(x, 6) for x in to_blender(r)]} for b, r in zip(m.bones, rest)]
                done[path]["doc"]["sockets"] = [{"name": s.name, "bone": s.bone, "matrix": [round(x, 6) for x in to_blender(compose(s.location, s.rotation, 1.0, s.scale))]} for s in m.sockets]
                self.report["extracted"]["skeletal meshes"] += 1
            self.report["extracted"]["meshes"] += 1
            if self.keep:
                self.memo.meshes[path] = done[path]
        return done

    # -- materials ---------------------------------------------------------
    def _slots(self, o, mesh) -> list:
        n = max([s.slot for s in mesh["sections"]] + [-1]) + 1
        own: dict = {}
        for s in mesh["sections"]:
            if "origin" in mesh:                     # skinned meshes list their materials apart, sometimes too few
                m = mesh["mesh"].materials
                own.setdefault(s.slot, self.lib.resolve(mesh["ref"].pkg, m[s.slot]) if s.slot < len(m) else None)
            else:
                own.setdefault(s.slot, self.lib.resolve(mesh["ref"].pkg, s.material))
        out = []
        for i in range(n):
            m = o.materials[i] if i < len(o.materials) and o.materials[i] else own.get(i)
            out.append(m or self.lib.find("EngineMaterials.DefaultMaterial"))     # what the engine draws
        return out

    def _materials(self, scene: Scene, meshes: dict) -> dict:
        refs = {}
        for o in scene.objects:
            if o.mesh.path in meshes:
                o.slots = self._slots(o, meshes[o.mesh.path])
                for m in o.slots:
                    if m is not None:
                        refs.setdefault(m.path, (m, "surface"))
        if scene.fx:
            for sy in scene.fx.systems.values():
                for e in sy["emitters"]:
                    if e.pop("own_materials", None):
                        mesh = meshes.get(e["type"]["mesh"])
                        o = Scene("")
                        o.materials = []
                        e["materials"] = [scene.fx.material(r, "mesh") for r in self._slots(o, mesh)] if mesh else []
            refs.update(scene.fx.materials)
        infos: dict = {}
        for path, (ref, _) in refs.items():
            try:
                infos[path] = read_material(self.lib, ref)
            except (ParseError, struct.error) as ex:
                self.report["problems"].append(f"Material {path}: {ex}")
        programs = {}
        if self.shaders is not None:
            self.progress(0.2, "Reading compiled shaders")
            forward = {i.key for i in infos.values() if i.key and lit_translucent(i)}
            for kind in ("mesh", "sprite", "trail", "flare"):
                keys = {i.key for p, i in infos.items() if i.key and (refs[p][1] if refs[p][1] in ("sprite", "trail", "flare") else "mesh") == kind}
                have = self.memo.programs
                new = [k for k in keys if (kind, k, k in forward) not in have]
                if new:
                    got = self.shaders.programs(new, lambda f: (self._check(), self.progress(0.2 + 0.2 * f, "Reading compiled shaders")), forward, kind)
                    have.update({(kind, k, k in forward): got.get(k) for k in new})
                programs.update({(kind, k): have[kind, k, k in forward] for k in keys})
        out = {}
        for path, info in infos.items():
            self._check()
            kind = refs[path][1]
            out[path] = self._material(info, programs.get((kind if kind in ("sprite", "trail", "flare") else "mesh", info.key)), "sprite" if kind == "flare" else kind)
        return out

    def _material(self, info: MaterialInfo, prog, kind="surface") -> dict:
        tex = [self._texture(t) if t else None for t in info.textures]
        params = {k: self._texture(v) for k, v in info.tex_params.items()}
        doc = {
            "name": info.path.split(".")[-1], "path": info.path, "kind": kind, "base": info.base, "blend": info.blend,
            "lighting": info.lighting, "two_sided": info.two_sided, "clip": info.clip, "connected": info.connected,
            "scalars": {k: v for k, v in info.scalars.items()}, "vectors": {k: list(v) for k, v in info.vectors.items()},
            "switches": info.switches, "textures": [t for t in tex if t], "texture_params": params, "source": "parameters",
        }
        if prog is None:
            self.report["approximated"].append(f"{info.path}: no compiled shader available, rebuilt from its textures")
            return doc
        signed = {k for k, v in self.textures.items() if v["doc"].get("signed")}
        same = (kind, self.item, info.key, info.lighting, info.blend, info.moves, repr((info.scalars, info.vectors, params, tex)))
        if same in self.memo.materials:
            new, counted, notes, lost = self.memo.materials[same]
            doc.update(new)
            self.report["extracted"].update(counted)
            self.report["approximated"] += [f"{info.path}: {n}" for n in notes]
            self.report["unrecovered"] += [f"{info.path}: {n}" for n in lost]
            return doc
        counted, lost = collections.Counter({"materials recovered from compiled shaders": 1}), []
        try:
            g = translate(prog, {"scalars": info.scalars, "vectors": info.vectors, "textures": params, "compiled": tex, "emitter": kind == "mesh"},
                          info.lighting == "MLM_Unlit" or lit_translucent(info), signed,
                          info.blend in ("BLEND_Opaque", "BLEND_Masked", "BLEND_SoftMasked", "BLEND_DitheredTranslucent"), self.item)
        except (Unsupported, ParseError, struct.error) as ex:
            self.report["approximated"].append(f"{info.path}: shader not translated ({ex}), rebuilt from its textures")
            return doc
        doc.update(source="shader", nodes=g["nodes"], outputs=g["outputs"], notes=g["approx"])
        if kind == "surface" and info.blend == "BLEND_Translucent" and "behind" not in g["outputs"] and covers(g["nodes"], g["outputs"].get("alpha")):
            doc["solid"] = True
        if prog.unlit and "DiffuseColor" in info.connected:
            doc["notes"] = doc["notes"] + ["lit particle: drawn without the light that falls on it"]
        if g["unknown"]:
            doc["notes"] = doc["notes"] + ["engine constants assumed zero: " + ", ".join(g["unknown"])]
        if info.moves:
            try:
                if prog.vertex is None:
                    raise Unsupported("no compiled vertex shader")
                doc["vertex"] = displacement(prog, {"scalars": info.scalars, "vectors": info.vectors, "textures": params, "compiled": tex, "emitter": kind == "mesh"})
                counted["vertex movements recovered"] += 1
                if doc["vertex"]["unknown"]:
                    doc["notes"] = doc["notes"] + ["vertex movement: engine constants assumed zero: " + ", ".join(doc["vertex"]["unknown"])]
            except (Unsupported, ParseError, struct.error) as ex:
                lost.append(f"vertex movement ({ex})")
        self.memo.materials[same] = {k: doc[k] for k in ("source", "nodes", "outputs", "notes", "vertex", "solid") if k in doc}, counted, doc["notes"], lost
        self.report["extracted"].update(counted)
        self.report["approximated"] += [f"{info.path}: {n}" for n in doc["notes"]]
        self.report["unrecovered"] += [f"{info.path}: {n}" for n in lost]
        return doc

    # -- textures ----------------------------------------------------------
    def _texture(self, ref: Ref) -> str:
        path = ref.path
        if path in self.textures:
            return path
        doc = {"name": ref.export.name, "path": path, "class": ref.cls}
        entry = {"doc": doc, "ref": ref}
        self.textures[path] = entry
        try:
            if ref.cls in ("Texture2D", "LightMapTexture2D", "TextureFlipBook", "TerrainWeightMapTexture"):
                t = read_texture(ref.pkg, ref.export)
                w, h = t.size
                doc.update(kind="2d", format=t.fmt, srgb=bool(t.srgb), width=w, height=h, hdr=t.is_hdr, signed=t.fmt == "PF_V8U8",
                           normal=t.is_normal, address=[(t.props.get("Address" + k) or "TA_Wrap")[3:].lower() for k in "XY"],
                           nearest=t.props.get("Filter") == "TF_Nearest", mips=len(t.mips))
                entry["tex"] = t
            elif ref.cls == "TextureCube":
                doc.update(kind="cube")
            elif ref.cls in ("TextureRenderTargetCube",):
                doc.update(kind="capture")
            elif ref.cls == "TeamColorScriptedTexture_TA":
                doc.update(kind="team", team=1 if "2" in ref.export.name else 0)
            else:
                doc.update(kind="runtime")
                self.report["approximated"].append(f"{path}: {ref.cls} is drawn by the game while playing; exported black")
        except (ParseError, struct.error) as ex:
            doc.update(kind="missing", error=str(ex))
            self.report["problems"].append(f"Texture {path}: {ex}")
        return path

    def _textures(self, out: str, opt: Options) -> None:
        items = [(k, v) for k, v in self.textures.items() if v["doc"].get("kind") in ("2d", "cube", "team")]
        hashes: dict = {}
        import threading
        lock = threading.Lock()

        def work(item):
            path, e = item
            doc = e["doc"]
            have = self.memo.textures.get(path) if doc["kind"] != "team" else None
            if have:
                doc.update(have)
                self.report["extracted"]["textures"] += 1
                return
            try:
                if doc["kind"] == "2d":
                    lim = 0 if doc["class"] == "LightMapTexture2D" else opt.max_texture
                    a = load_pixels(e["tex"], self.lib.tfc, lim)
                elif doc["kind"] == "team":
                    a = self._team_texture(doc)
                else:
                    a = self._cube(e["ref"], doc)
                hdr = a.dtype != np.uint8
                doc.update(out_width=a.shape[1], out_height=a.shape[0])
                h = hashlib.sha1(a.tobytes() + str(a.shape).encode()).hexdigest()
                with lock:
                    if h in hashes:
                        doc["file"] = hashes[h]
                        self.report["extracted"]["duplicate textures reused"] += 1
                        return
                    doc["file"] = hashes[h] = f"textures/{safe_name(doc['name'])}_{h[:6]}.{'hdr' if hdr else 'png'}"
                target = os.path.join(out, doc["file"])
                if not (self.keep and os.path.exists(target)):
                    (write_hdr if hdr else write_png)(target, a)
                if self.keep:
                    self.memo.textures[path] = {k: doc[k] for k in ("file", "out_width", "out_height", "srgb") if k in doc}
                self.report["extracted"]["lightmap textures" if doc["class"] == "LightMapTexture2D" else "textures"] += 1
            except (ParseError, OSError, ValueError) as ex:
                doc.update(kind="missing", error=str(ex))
                doc.pop("file", None)
                self.report["problems"].append(f"Texture {path}: {ex}")
                self.log("warning", f"Texture {path}: {ex}")

        with ThreadPoolExecutor(8) as ex:
            for i, _ in enumerate(ex.map(work, items)):
                self._check()
                self.progress(0.45 + 0.5 * (i + 1) / max(1, len(items)), f"Texture {items[i][1]['doc']['name']}")

    def _team_texture(self, doc) -> np.ndarray:
        c = self.teams[doc["team"]]
        rows = [[c[min(i, len(c) - 1)][:3] for i in range(3)]] * 3
        doc["srgb"] = True
        a = np.clip(np.maximum(np.array(rows), 0) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
        self.report["approximated"].append(f"{doc['path']}: team colour lookup rebuilt from the default palette")
        return np.dstack([a, np.full((3, 3), 255, np.uint8)])

    def _cube(self, ref: Ref, doc) -> np.ndarray:
        p = self.lib.props(ref)
        faces = []
        for f in ("FacePosX", "FaceNegX", "FacePosY", "FaceNegY", "FacePosZ", "FaceNegZ"):
            r = p.obj(f)
            if r is None:
                raise ParseError(f"cube map face {f} is missing")
            t = read_texture(r.pkg, r.export)
            doc["srgb"] = bool(t.srgb)
            faces.append(load_pixels(t, self.lib.tfc))
        hdr = faces[0].dtype != np.uint8
        a = cube_to_equirect([f.astype(np.float32) for f in faces])
        return a if hdr else np.clip(a + 0.5, 0, 255).astype(np.uint8)

    # -- plain material summary --------------------------------------------
    def _simplify(self, materials: dict, out: str) -> None:
        """Find each material's main textures and tint for simple BSDF setups."""
        from PIL import Image
        avg: dict = {}

        def mean(name):
            f = self.textures.get(name, {}).get("doc", {}).get("file")
            key = f, self.textures[name]["doc"].get("srgb") if f else None
            if key in self.memo.means:
                return self.memo.means[key]
            if key not in avg:
                avg[key] = np.array([0.5, 0.5, 0.5, 1.0], np.float32)
                if f and f.endswith(".png"):
                    with Image.open(os.path.join(out, f)) as im:
                        a = np.asarray(shrink(im, 8, 8), np.float32) / 255
                    if key[1]:
                        a = np.dstack([a[..., :3] ** 2.2, a[..., 3]])
                    avg[key] = a.reshape(-1, 4).mean(0)
                self.memo.means[key] = avg[key]
            return avg[key]

        inputs = neutral_inputs(*self.teams)
        for m in materials.values():
            s = m["simple"] = {}
            if m["source"] == "shader":
                nodes, outs = m["nodes"], m["outputs"]
                v = evaluate(nodes, outs, inputs, lambda k, key, uv: mean(key) if k == "tex" else np.zeros(4, np.float32))
                main = "diffuse" if "diffuse" in outs else "emissive"
                s["color"] = [round(float(max(x, 0)), 4) for x in v[main]]
                s["emissive"] = [round(float(max(x, 0)), 4) for x in v["emissive"]]
                s["alpha"] = round(float(np.clip(v["alpha"][0], 0, 1)), 4)
                for slot, roots in (("base", outs[main]), ("normal", outs.get("normal", [])), ("mask", outs.get("mask", []))):
                    t = self._main_texture(nodes, roots, slot)
                    if t:
                        s[slot] = t
                if "base" in s:
                    a = mean(s["base"]["key"])[:3]
                    s["tint"] = [round(float(np.clip(c / max(x, 0.02), 0, 4)), 4) for c, x in zip(s["color"], a)]
            else:
                for key in list(m["texture_params"].values()) + m["textures"]:
                    d = self.textures[key]["doc"]
                    slot = "normal" if d.get("normal") else "base" if d.get("srgb") else None
                    if d.get("kind") == "2d" and slot and slot not in s:
                        s[slot] = {"key": key, "scale": [1, 1], "uv": 0}
                s["tint"] = [1, 1, 1]

    def _main_texture(self, nodes, roots, slot):
        seen, stack, score = set(), list(roots), collections.defaultdict(set)
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            n = nodes[i]
            if n[0] == "tex":
                score[n[1], n[3], n[4]].add(n[2])
            elif n[0] not in ("c", "in", "cube"):
                stack.extend(n[1:])
        best = None
        for (key, u, v), ch in score.items():
            d = self.textures.get(key, {}).get("doc", {})
            if d.get("kind") != "2d":
                continue
            su, sv = _uv_scale(nodes, u), _uv_scale(nodes, v)
            pts = len(ch) + (4 if bool(d.get("normal")) == (slot == "normal") else -4) + (2 if su and sv else 0)
            pts += (2 if d.get("srgb") else 0) if slot == "base" else 0
            pts += d.get("width", 0) / 8192
            if best is None or pts > best[0]:
                best = pts, {"key": key, "scale": [su or 1, sv or 1], "uv": 0, "channels": sorted(ch)}
        return best[1] if best and best[0] > 0 else None

    # -- lighting ----------------------------------------------------------
    def _lighting(self, scene: Scene, meshes: dict, out: str) -> dict:
        arrays, docs = {}, {}
        for i, o in enumerate(scene.objects):
            lm = o.lightmap
            if o.mesh.path not in meshes or lm is None:
                continue
            if isinstance(lm, LightMap1D):
                if len(lm.average) != meshes[o.mesh.path]["verts"]:
                    self.report["problems"].append(f"{o.name}: baked vertex lighting has {len(lm.average)} samples for {meshes[o.mesh.path]['verts']} vertices")
                    continue
                arrays[f"a{i}"], arrays[f"d{i}"] = lm.average, lm.directional
                docs[i] = {"kind": "vertex", "key": i, "s0": lm.average_scale, "s1": lm.directional_scale}
                self.report["extracted"]["objects with baked vertex lighting"] += 1
            elif isinstance(lm, LightMap2D):
                docs[i] = {"kind": "texture", "average": self._texture(o.lm_refs[0]), "directional": self._texture(o.lm_refs[1]),
                           "s0": lm.average_scale, "s1": lm.directional_scale, "scale": lm.coord_scale, "bias": lm.coord_bias}
                if o.lm_biases:
                    docs[i].update(bias=o.lm_biases[0], biases=o.lm_biases)
                self.report["extracted"]["objects with baked lightmap textures"] += 1
        for i, o in enumerate(scene.objects):
            if o.colors is not None and o.mesh.path in meshes and len(o.colors) == meshes[o.mesh.path]["verts"]:
                arrays[f"c{i}"] = o.colors
        np.savez(os.path.join(out, "lighting", "vertex.npz"), **arrays)
        self._vertex_arrays = set(arrays)
        return docs

    # -- movement ----------------------------------------------------------
    def _motion(self, scene: Scene, meshes: dict, out: str, opt: Options) -> tuple:
        """Moving actors and skeletal poses. Returns (movers, poses by object index)."""
        arrays, poses, movers = {}, {}, {}
        if opt.motion and scene.movers:
            used = [o.mover for o in scene.objects if o.mover and o.mesh.path in meshes] + [e["mover"] for e in scene.effects if e.get("mover")]
            movers, arrays = scene.movers.describe(dict.fromkeys(used))
        for i, o in enumerate(scene.objects):
            m = meshes.get(o.mesh.path)
            if not m or "origin" not in m or not o.pose or not opt.motion:
                continue
            key = f"s_{safe_name(o.mesh.export.name)}_{hashlib.sha1(repr((o.mesh.path, [(k, v) for k, v in o.pose.items() if k not in ('sets', 'start')])).encode()).hexdigest()[:8]}"
            try:
                p = self._pose(o, m["mesh"].bones, arrays, key)
            except (ParseError, struct.error) as ex:
                p, _ = None, self.report["problems"].append(f"Animation of {o.name}: {ex}")
            if p:
                poses[i] = p
        arrays.update(scene.arrays)
        path = os.path.join(out, "lighting", "motion.npz")
        if arrays:
            np.savez_compressed(path, **arrays)
        elif os.path.exists(path):
            os.remove(path)
        self.report["extracted"]["moving objects"] = sum(o.mover in movers for o in scene.objects) + len(poses)
        return movers, poses

    def _clip(self, o, name: str):
        for s in o.pose["sets"]:
            for r in self.lib.props(s).objs("Sequences"):
                if r and str(self.lib.props(r).get("SequenceName", r.export.name)) == name:
                    return read_sequence(self.lib, r)
        for e in o.mesh.pkg.exports:
            if e.class_name == "AnimSequence" and str(self.lib.props(Ref(o.mesh.pkg, e)).get("SequenceName")) == name:
                return read_sequence(self.lib, Ref(o.mesh.pkg, e))
        return None

    def _pose(self, o, bones, arrays: dict, key: str) -> dict | None:
        a, clips = o.pose, []
        for c in a["clips"]:
            s = self._clip(o, c["name"])
            if s is None:
                self.report["unrecovered"].append(f"animation {c['name']} of {o.mesh.export.name} was not found")
            else:
                clips.append((c, s))
        if not clips:
            return None
        length = a["length"] or clips[0][1].length / max(clips[0][0]["rate"] * clips[0][1].rate, 1e-3)
        if length <= 0:
            return None
        n = int(min(max(round(length * 30), 1), 3600))
        d = {"key": key, "fps": n / length, "length": length, "loop": bool(a["loop"]), "start": a["start"]}
        if key in arrays:
            return d
        t = np.arange(n + 1) / n * length * (a["rate"] if a["length"] else 1.0)
        out = np.zeros((n + 1, len(bones), 3, 4), np.float32)
        for k, (c, s) in enumerate(clips):
            on = (t >= c["at"] - 1e-6) if k else np.ones(len(t), bool)
            if k + 1 < len(clips):
                on &= t < clips[k + 1][0]["at"]
            if not on.any():
                continue
            u = np.maximum(t[on] - c["at"], 0) * c["rate"] * s.rate
            span = max(s.length - c["from"] - c["to"], 1e-3)
            u = c["from"] + (np.where(u > span, u % span, u) if c["loop"] else np.minimum(u, span))
            out[on] = skin_matrices(bones, pose(bones, s, u))
        arrays[key] = out
        return d

    def _objects(self, scene: Scene, meshes: dict, lighting: dict, poses: dict) -> list:
        out = []
        for i, o in enumerate(scene.objects):
            if o.mesh.path not in meshes:
                continue
            d = {"id": i, "name": o.name, "level": o.level, "category": o.category, "parent": o.parent, "mesh": o.mesh.path,
                 "matrix": o.matrix, "materials": [m.path if m else None for m in o.slots], "hidden": o.hidden, "shadow": o.cast_shadow, "channels": o.channels}
            if "origin" in meshes[o.mesh.path]:
                d["matrix"] = [round(float(x), 6) for x in (np.array(o.matrix).reshape(4, 4) @ meshes[o.mesh.path]["origin"]).ravel()]
                d["skinned"] = True
            if i in poses:
                d["pose"] = poses[i]
            for k in ("show", "state", "attach", "group", "wheel", "spinner", "bend"):
                if getattr(o, k):
                    d[k] = getattr(o, k)
            if o.mover:
                d["mover"] = o.mover
            if o.sort:
                d["sort"] = o.sort
            if o.instances:
                d["instances"] = o.instances
            if i in lighting:
                d["lightmap"] = lighting[i]
            if f"c{i}" in getattr(self, "_vertex_arrays", ()):
                d["colors"] = i
            out.append(d)
        self.report["extracted"]["objects"] = len(out)
        self.report["extracted"]["lights"] = len(scene.lights)
        return out


def studio(width: int = 512) -> np.ndarray:
    """What a single item reflects: a bright room with two long lamps. Ours, the
    game shows the arena there; importing next to an arena uses that instead."""
    h = width // 2
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(width) + 0.5) / width, indexing="ij")
    z, phi = np.sin((0.5 - v) * np.pi), (u - 0.5) * 2 * np.pi
    soft = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    light = 0.09 + 0.26 * soft(z, -0.12, 0.25) + 0.22 * np.exp(-(z / 0.16) ** 2)
    for at in (-1.15, 1.9):
        d = np.abs((phi - at + np.pi) % (2 * np.pi) - np.pi)
        light += 0.65 * (1 - soft(d, 0.55, 0.8)) * soft(z, 0.28, 0.36) * (1 - soft(z, 0.62, 0.72))
    c = np.clip(light[..., None] * np.array([0.97, 1.0, 1.05]), 0, 1)
    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.dstack([(c * 255 + 0.5).astype(np.uint8), np.full(z.shape, 255, np.uint8)])


def _files(scene_json: str) -> set:
    """Mesh and texture files an export refers to."""
    try:
        with open(scene_json, encoding="utf-8") as f:
            d = json.load(f)
        return {x for m in d["meshes"].values() for x in m["lods"]} | {t["file"] for t in d["textures"].values() if t.get("file")}
    except (OSError, ValueError, KeyError):
        return set()


def _uv_scale(nodes, i):
    n = nodes[i]
    if n[0] == "in":
        return 1.0 if n[1] == "TEXCOORD0" else None
    if n[0] == "mul":
        for a, b in ((1, 2), (2, 1)):
            if nodes[n[a]][0] == "c":
                s = _uv_scale(nodes, n[b])
                return None if s is None else s * nodes[n[a]][1]
    if n[0] == "add":
        for a, b in ((1, 2), (2, 1)):
            if nodes[n[a]][0] == "c":
                return _uv_scale(nodes, n[b])
    return None
