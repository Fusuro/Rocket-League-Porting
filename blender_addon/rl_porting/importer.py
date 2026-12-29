"""Builds an exported arena in the open Blender file."""
import json
import math
import os
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import convert, cascade, particles, post, rig, vehicle
from . import nodes as N
from .shared import blur_panorama

MODES = {
    "ORIGINAL": "Original Assets", "OPTIMIZED": "Blender Optimized", "VISUAL": "Visual Reconstruction",
}
DEFAULTS = {
    "mode": "VISUAL", "hidden": False, "lights": True, "fog": True, "post": True, "replace": True, "captures": True,
    "categories": [], "objects": [], "lod": 0, "pack": False, "exact_materials": True, "plain": False, "effects": True, "motion": True, "movement": True, "start": None, "target": "BLENDER",
}


CAPTURE_ONLY = "Reflection capture only"


SEE_THROUGH = {"BLEND_Translucent", "BLEND_Additive", "BLEND_Modulate", "BLEND_ModulateAndAdd", "BLEND_AlphaComposite"}
SKY = 500.0                                      # metres: what is further or larger belongs to the surroundings
_i = np.arange(80) + 0.5                         # 80 directions, evenly spread
_z, _a = 1 - 2 * _i / 80, math.pi * (1 + 5 ** 0.5) * _i
COMPASS = np.stack([np.cos(_a) * np.sqrt(1 - _z * _z), np.sin(_a) * np.sqrt(1 - _z * _z), _z], 1)


NEAR = 2.2e-8                                    # a camera that starts closer than this share of its range loses the sky to rounding


def horizon(doc):
    """How far a camera has to see, in metres. The largest sky is almost 4000 km away."""
    far = 1e5
    for d in doc["objects"]:
        q, m = doc["meshes"][d["mesh"]]["bounds"], np.array(d["matrix"], float).reshape(4, 4)
        far = max(far, float(np.linalg.norm(m[:3, :3] @ q[:3] + m[:3, 3]) + q[6] * np.linalg.norm(m[:3, :3], axis=0).max()))
    return 1.2 * far


class Importer:
    def __init__(self, path, options=None, log=print):
        self.path, self.dir = path, os.path.dirname(os.path.abspath(path))
        with open(path, encoding="utf-8") as f:
            self.doc = json.load(f)
        if self.doc.get("format") != 1:
            raise ValueError("This export was written by a different version of the porting tool. Extract the map again.")
        self.o = {**DEFAULTS, **(options or {})}
        self.kind = self.doc.get("kind")
        if self.o["start"] is None:          # explosions and powers begin where the user is in time
            self.o["start"] = bpy.context.scene.frame_current / rig.fps() if self.doc.get("timeline") else 0.0
        self.log = log
        self.images, self.groups, self.materials, self.meshes, self.cache = {}, {}, {}, {}, {}
        self.warnings = []

    # -- entry point -------------------------------------------------------
    def run(self):
        t0 = time.time()
        name = self.doc["map"]
        keep = vehicle.remember(name) if self.kind else None
        if self.o["replace"]:
            remove_map(name)
        for g in list(bpy.data.node_groups):       # helper groups depend on the map
            if g.name.startswith("RL ") and not g.users:
                bpy.data.node_groups.remove(g)
        self.root = self._collection(name, bpy.context.scene.collection)
        self.root["rl_map"], self.root["rl_scene"], self.root["rl_options"] = name, self.path, json.dumps(self.o)
        if self.kind:
            self.root["rl_kind"] = self.kind
        self.arena = any(not c.get("rl_kind") for c in imported_maps() if c is not self.root)
        self.control = None
        v = os.path.join(self.dir, "lighting", "vertex.npz")
        self.baked_index = {}
        self.vertex = np.load(v) if os.path.exists(v) else {}
        z = os.path.join(self.dir, "lighting", "motion.npz")
        self.motion, self.movers, self.arms = {}, {}, {}
        if self.o["motion"] and not self.o["plain"] and os.path.exists(z):
            with np.load(z) as f:
                self.motion = {k: f[k] for k in f.files}
        if self.kind and not self.o["plain"]:
            self.control = vehicle.control(self)
        n = self._objects()
        if self.o["lights"] and not (self.kind and self._lit()):
            self._lights()
        if self.o["effects"] and not self.o["plain"] and not self.o["objects"]:
            self._effects()
        if self.control:
            vehicle.finish(self, keep)
        if not self.kind:
            self._scene()
            for g in ("RL Scene", "RL Dynamic Light"):
                N.adopt(g)
        elif self._empty_file():
            self._scene()
        if self.o["target"] != "BLENDER":
            self.simple = convert.prepare(self)
            if self.o["target"] == "OCTANE":
                convert.exchange_data(self.root)
                if convert.octane_ready():
                    self.warnings += convert.to_octane(self.root)[1]
                    bpy.context.scene.render.engine = "octane"
                else:
                    self.warnings.append("The OctaneRender add-on is not active in this Blender. The materials carry everything it needs: open the file where Octane is active and press Prepare for Octane in the RL Porting tab.")
        self.log(f"{name}: {n} objects, {len(self.meshes)} meshes, {len(self.materials)} materials in {time.time() - t0:.1f} s")
        return {"objects": n, "meshes": len(self.meshes), "materials": len(self.materials), "warnings": self.warnings, "seconds": round(time.time() - t0, 1)}

    def _lit(self):
        """An arena or an earlier item already brought its lights."""
        return self.arena or any(o.type == "LIGHT" and o.get("rl_studio") for o in bpy.context.scene.objects)

    def _empty_file(self):
        """Nothing else is in the scene, so its background and image pass can be set."""
        mine = set(self.root.all_objects)
        w = bpy.context.scene.world
        return not self.arena and (w is None or bool(w.get("rl_map")) or not any(o.type == "MESH" and o not in mine for o in bpy.context.scene.objects))

    def _collection(self, name, parent):
        c = bpy.data.collections.new(name)
        parent.children.link(c)
        return c

    # -- images ------------------------------------------------------------
    def image(self, key):
        info = self.doc["textures"].get(key, {})
        if info.get("kind") == "capture":
            if self.kind:                       # reflections of the arena the item stands in
                arena = next((i for i in bpy.data.images if i.name.endswith(" capture") and i.size[0] > 8), None)
                if arena:
                    return arena, info
            return self._capture_image(key, info.get("file")), info
        f = info.get("file")
        if not f:
            return None, info
        srgb = bool(info.get("srgb")) and not f.endswith(".hdr")
        k = f, srgb
        if k not in self.images:
            path = os.path.join(self.dir, f)
            if not os.path.exists(path):
                self.warnings.append(f"Missing file {f}")
                self.images[k] = None
            else:
                img = bpy.data.images.load(path, check_existing=False)
                img.name = info["name"]
                img.colorspace_settings.name = "sRGB" if srgb else ("Linear Rec.709" if f.endswith(".hdr") else "Non-Color")
                img.alpha_mode = "CHANNEL_PACKED"
                self.images[k] = img
        return self.images[k], info

    def _capture_image(self, key, file=None):
        """Stand-in for a cube map the game captures at run time. Filled by
        :func:`render_captures` with a panorama from the same spot."""
        name = capture_name(self.doc, key)
        img = bpy.data.images.get(name)
        if img is None:
            path = os.path.join(self.dir, file) if file else capture_path(self.dir, key)
            if os.path.exists(path):
                img = bpy.data.images.load(path)
                img.name = name
            else:
                img = bpy.data.images.new(name, 8, 4)
                img.pixels = [0.0, 0.0, 0.0, 1.0] * 32
        return img

    # -- materials ---------------------------------------------------------
    def _side(self, d):
        """Which half of the pitch an object stands in: its team colour for plain materials."""
        x, y, z, ex, ey, ez = self.doc["meshes"][d["mesh"]]["bounds"][:6]
        m = (d.get("instances") or [d["matrix"]])[0]
        c = m[4] * x - m[5] * y + m[6] * z + m[7]          # stored bounds are in game space, Y mirrored
        e = abs(m[4]) * ex + abs(m[5]) * ey + abs(m[6]) * ez
        return "" if abs(c) < 0.8 * e else "|+" if c > 0 else "|-"

    def material(self, path, light, side="", posed=False):
        """One material per (game material, kind of baked lighting, team half or "posed")."""
        if path is None or path + side not in self.baked_index:
            side = ""
        key = path, light, side or ("posed" if posed else "")
        if key in self.materials:
            return self.materials[key]
        src = self.doc["materials"].get(path)
        name = src["name"] if src else "Missing material"
        m = bpy.data.materials.new(name)
        m["rl_path"] = path or ""
        m.node_tree or setattr(m, "use_nodes", True)
        t = m.node_tree
        t.nodes.clear()
        self.materials[key] = m
        if src is None:
            self.warnings.append(f"Material {path} was not exported")
            out, b = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeBsdfPrincipled")
            b.inputs["Base Color"].default_value = (1, 0, 1, 1)
            t.links.new(b.outputs[0], out.inputs[0])
            return m
        m["rl_source"] = src["source"]
        m.use_backface_culling = m.use_backface_culling_shadow = not src["two_sided"]
        if src["source"] == "shader" and self.o["mode"] != "ORIGINAL" and self.o["exact_materials"]:
            self._exact(m, src, light, posed)
        else:
            self._simple(m, src, self.baked_index[path + side] if side else None)
        N.layout(t, 280, 220)
        c = src.get("simple", {}).get("color")
        if c:
            m.diffuse_color = (*[min(1.0, x) for x in c], 1.0)
        return m

    def _exact(self, m, src, light, posed=False):
        t, s = m.node_tree, N.Sockets(m.node_tree)
        if src["path"] not in self.groups:
            self.groups[src["path"]], missing = N.material_group("RLM " + src["name"], src, self.image)
            if missing:
                m["rl_assumed_zero"] = ", ".join(missing)
        clock = N.scene_group(self.doc, self.o["start"])
        surf, scene = s.group(N.surface_group(posed)), s.group(clock)
        g = s.group(self.groups[src["path"]])
        for node in (surf, scene):
            for o in node.outputs:
                t.links.new(o, g.inputs[o.name])
        visual = self.o["mode"] == "VISUAL"
        fog = s.group(N.fog_group(self.doc)) if visual and self.o["fog"] and (self.doc["fogs"] or self.kind and "RL Fog" in bpy.data.node_groups) else None
        lit = src["lighting"] != "MLM_Unlit" and "diffuse" in src["outputs"]
        blend = src["blend"]
        translucent = blend not in ("BLEND_Opaque", "BLEND_Masked", "BLEND_SoftMasked", "BLEND_DitheredTranslucent")
        if fog and translucent and blend != "BLEND_Modulate":
            t.links.new(fog.outputs["Factor"], g.inputs["Fog Factor"])
            if blend != "BLEND_Additive":
                t.links.new(fog.outputs["Color"], g.inputs["Fog Color"])
        if visual:
            color = g.outputs["Emissive"]
            if lit:
                color = s.vmath("MULTIPLY_ADD", g.outputs["Diffuse"], self._light(s, surf, g, light), color)
            if fog and not translucent:
                color = s.vmath("ADD", s.scale(color, fog.outputs["Factor"]), fog.outputs["Color"])
            if translucent and src["lighting"] != "MLM_Unlit":
                avg, direct = self._light_values(s, surf, light)
                s.plug(avg, g.inputs["Light Average"]); s.plug(direct, g.inputs["Light Directional"])
            e = t.nodes.new("ShaderNodeEmission")
            s.plug(color, e.inputs[0])
            shader = e.outputs[0]
        else:
            shader = self._principled(s, g, src, lit)
        self._output(m, s, shader, g, src, translucent, visual)
        if src.get("vertex") and self.o["movement"]:
            k = "vertex", src["path"]
            if k not in self.groups:
                self.groups[k] = N.displacement_group("RLM " + src["name"] + " movement", src, clock)
            d = s.group(self.groups[k])
            m.displacement_method = "DISPLACEMENT"
            if hasattr(m, "max_vertex_displacement"):
                m.max_vertex_displacement = 1.0
            for out in [n for n in t.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]:
                t.links.new(d.outputs[0], out.inputs["Displacement"])

    def _light_values(self, s, surf, light):
        """Average colour and directional weights of the baked light."""
        def attr(k, kind="OBJECT"):
            a = s.nodes.new("ShaderNodeAttribute")
            a.attribute_type, a.attribute_name = kind, k
            return a.outputs["Vector"]
        if light == "vertex":
            return attr("rl_lm_average", "GEOMETRY"), attr("rl_lm_directional", "GEOMETRY")
        if not isinstance(light, tuple):
            n = s.group(N.dynamic_light_group(self.doc))
            s.plug(surf.outputs["Normal"], n.inputs["Shading Normal"])
            return n.outputs[0], (1.0, 1.0, 1.0)
        c = s.split(attr(f"UV{light[2]}", "GEOMETRY"))
        base = s.combine(c[0], s.math("SUBTRACT", 1.0, c[1]), 0.0)
        q = s.split(s.vmath("MULTIPLY_ADD", base, attr("rl_lm_scale"), attr("rl_lm_bias")))
        co = s.combine(q[0], s.math("SUBTRACT", 1.0, q[1]), 0.0)
        out = []
        for key, scale in ((light[0], "rl_s0"), (light[1], "rl_s1")):
            x = s.nodes.new("ShaderNodeTexImage")
            x.image, _ = self.image(key)
            x.extension = "EXTEND"
            s.plug(co, x.inputs[0])
            out.append(s.vmath("MULTIPLY", x.outputs[0], attr(scale)))
        return tuple(out)

    def _light(self, s, surf, g, light):
        if light is None:
            n = s.group(N.dynamic_light_group(self.doc))
        else:
            n = s.group(N.lightmap_group())
            avg, direct = self._light_values(s, surf, light)
            s.plug(avg, n.inputs["Average"]); s.plug(direct, n.inputs["Directional"])
            for k in ("Normal", "Tangent", "Binormal"):
                s.plug(surf.outputs[k], n.inputs[k])
        s.plug(g.outputs["Shading Normal"], n.inputs["Shading Normal"])
        return n.outputs[0]

    def _principled(self, s, g, src, lit):
        b = s.nodes.new("ShaderNodeBsdfPrincipled")
        if lit:
            s.plug(g.outputs["Diffuse"], b.inputs["Base Color"])
            s.plug(N.to_unreal(s, g.outputs["Shading Normal"]), b.inputs["Normal"])
            # Blinn-Phong exponent (stored / 64) to GGX roughness.
            power = s.math("MULTIPLY_ADD", g.outputs["Gloss"], 64.0, 2.0)
            s.plug(s.math("POWER", s.math("DIVIDE", 2.0, power), 0.25), b.inputs["Roughness"])
            spec = s.vmath("DOT_PRODUCT", g.outputs["Specular"], (1 / 3,) * 3)
            s.plug(s.math("MINIMUM", spec, 1.0), b.inputs["Specular IOR Level"])
        else:
            b.inputs["Base Color"].default_value = (0, 0, 0, 1)
            b.inputs["Specular IOR Level"].default_value = 0.0
        s.plug(g.outputs["Emissive"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = 1.0
        return b.outputs[0]

    def _output(self, m, s, shader, g, src, translucent, visual):
        t, blend = m.node_tree, src["blend"]

        def transparent(color):
            n = t.nodes.new("ShaderNodeBsdfTransparent")
            s.plug(color, n.inputs[0])
            return n.outputs[0]

        def mix(f, a, b):
            n = t.nodes.new("ShaderNodeMixShader")
            s.plug(f, n.inputs[0]); t.links.new(a, n.inputs[1]); t.links.new(b, n.inputs[2])
            return n.outputs[0]

        def add(a, b):
            n = t.nodes.new("ShaderNodeAddShader")
            t.links.new(a, n.inputs[0]); t.links.new(b, n.inputs[1])
            return n.outputs[0]
        alpha = g.outputs["Alpha"]
        if translucent and src.get("solid"):
            m.surface_render_method = "DITHERED"    # Eevee would draw it over the glass above it
        elif translucent:
            m.surface_render_method = "BLENDED"
            m.show_transparent_back = True          # the game draws every layer
            clear = transparent((1, 1, 1, 1))
            if blend == "BLEND_Additive":
                shader = add(shader, clear)
            elif blend in ("BLEND_Modulate", "BLEND_ModulateAndAdd"):
                shader = transparent(g.outputs["Emissive"])
            elif blend == "BLEND_AlphaComposite":
                shader = add(shader, transparent(s.math("SUBTRACT", 1.0, alpha)))
            else:
                a = s.math("MINIMUM", s.math("MAXIMUM", alpha, 0.0), 1.0)
                if "behind" in src["outputs"]:
                    shader = add(shader, transparent(g.outputs["Behind"]))
                shader = mix(a, clear, shader)
        elif blend in ("BLEND_Masked", "BLEND_SoftMasked", "BLEND_DitheredTranslucent"):
            m.surface_render_method = "DITHERED"
            shader = mix(g.outputs["Mask"], transparent((1, 1, 1, 1)), shader)
        out = t.nodes.new("ShaderNodeOutputMaterial")
        if src["two_sided"]:
            t.links.new(shader, out.inputs[0])
            return
        # Cycles has no culling switch: hide back faces in the shader there.
        out.target = "EEVEE"
        t.links.new(shader, out.inputs[0])
        cy = t.nodes.new("ShaderNodeOutputMaterial")
        cy.target = "CYCLES"
        geo = t.nodes.new("ShaderNodeNewGeometry")
        t.links.new(mix(geo.outputs["Backfacing"], shader, transparent((1, 1, 1, 1))), cy.inputs[0])

    def flat_material(self, obj, slot, path, light=None, posed=False):
        """Ground whose colours were baked for this one object (exchange formats)."""
        if not self.o["plain"] and self.o["target"] == "BLENDER":
            return None
        self._baked({"path": ""})
        files = self.baked_objects.get(f"{obj}:{slot}")
        if not files:
            return None
        src = self.doc["materials"][path]
        key = path, "flat", files["color"]["file"]
        if key in self.materials:
            return self.materials[key]
        if self.o["plain"]:
            m = bpy.data.materials.new(f"{src['name']} {obj}")
        else:                                      # the game's shader stays, with its own plain picture beside it
            m = self.material(path, light, posed=posed).copy()
            m.name = f"{src['name']} {obj}"
        self.materials[key] = m
        m["rl_path"], m["rl_flat"] = path, f"{obj}:{slot}"
        if not self.o["plain"]:
            return m
        m.node_tree or setattr(m, "use_nodes", True)
        m.node_tree.nodes.clear()
        self._simple(m, src, files, "UVFlat")
        N.layout(m.node_tree, 280, 220)
        return m

    def _simple(self, m, src, baked=None, layer="UV0"):
        """Plain Principled setup with direct image links; survives FBX and glTF export."""
        t, s = m.node_tree, N.Sockets(m.node_tree)
        b, out = t.nodes.new("ShaderNodeBsdfPrincipled"), t.nodes.new("ShaderNodeOutputMaterial")
        t.links.new(b.outputs[0], out.inputs[0])
        info = src.get("simple", {})
        b.inputs["Roughness"].default_value = 0.7

        def tex(slot):
            k = info.get(slot)
            img, d = self.image(k["key"]) if k else (None, {})
            if img is None:
                return None, d
            n = t.nodes.new("ShaderNodeTexImage")
            n.image = img
            uv = t.nodes.new("ShaderNodeUVMap")
            uv.uv_map = "UV0"
            if any(abs(x - 1) > 1e-4 for x in k["scale"]):
                mp = t.nodes.new("ShaderNodeMapping")
                sx, sy = k["scale"]
                mp.inputs["Scale"].default_value = (sx, sy, 1)
                mp.inputs["Location"].default_value = (0, 1 - sy, 0)
                t.links.new(uv.outputs[0], mp.inputs[0])
                t.links.new(mp.outputs[0], n.inputs[0])
            else:
                t.links.new(uv.outputs[0], n.inputs[0])
            return n, d
        unlit = src["lighting"] == "MLM_Unlit"
        baked = baked or (self._baked(src) if self.o["plain"] else {})

        def flat(slot):
            k = baked.get(slot)
            if not k:
                return None
            n, uv = t.nodes.new("ShaderNodeTexImage"), t.nodes.new("ShaderNodeUVMap")
            n.image, uv.uv_map = self._file(k["file"]), layer
            t.links.new(uv.outputs[0], n.inputs[0])
            return n
        base = flat("color") or tex("base")[0]
        glow = flat("emissive")
        if glow:
            t.links.new(glow.outputs[0], b.inputs["Emission Color"])
            b.inputs["Emission Strength"].default_value = baked["emissive"]["strength"]
        target = b.inputs["Emission Color" if unlit else "Base Color"]
        if unlit:
            b.inputs["Emission Strength"].default_value = baked.get("color", {}).get("strength", 1.0)
            b.inputs["Base Color"].default_value = (0, 0, 0, 1)
        if base and self.o["plain"] and layer == "UV0" and src["path"] in self.tint["materials"]:
            # Colour painted on the vertices; glTF stores exactly this product.
            x, v = t.nodes.new("ShaderNodeMix"), t.nodes.new("ShaderNodeVertexColor")
            x.data_type, x.blend_type, v.layer_name = "RGBA", "MULTIPLY", "rl_tint"
            x.inputs[0].default_value = 1.0
            t.links.new(base.outputs[0], x.inputs[6])
            t.links.new(v.outputs[0], x.inputs[7])
            t.links.new(x.outputs[2], target)
        elif base:
            tint = info.get("tint", [1, 1, 1])
            if src["source"] == "shader" and not self.o["plain"] and any(abs(x - 1) > 0.05 for x in tint):
                x = t.nodes.new("ShaderNodeMix")
                x.data_type, x.blend_type = "RGBA", "MULTIPLY"
                x.inputs[0].default_value = 1.0
                x.inputs[7].default_value = (*tint, 1)
                t.links.new(base.outputs[0], x.inputs[6])
                t.links.new(x.outputs[2], target)
            else:
                t.links.new(base.outputs[0], target)
        elif info.get("color"):
            target.default_value = (*info["color"], 1)
        nrm, d = tex("normal")
        if nrm and not unlit:
            nm = t.nodes.new("ShaderNodeNormalMap")
            nm.uv_map = "UV0"
            t.links.new(nm.outputs[0], b.inputs["Normal"])
        if nrm and not unlit and self.o["plain"]:
            nrm.image = self._opengl_normal(nrm.image)
            t.links.new(nrm.outputs[0], nm.inputs["Color"])
        elif nrm and not unlit:
            # Unreal normal maps point green down, Blender expects it up.
            sep, comb = t.nodes.new("ShaderNodeSeparateColor"), t.nodes.new("ShaderNodeCombineColor")
            t.links.new(nrm.outputs[0], sep.inputs[0])
            s.plug(sep.outputs[0], comb.inputs[0])
            s.plug(s.math("SUBTRACT", 1.0, sep.outputs[1]), comb.inputs[1])
            s.plug(sep.outputs[2], comb.inputs[2])
            t.links.new(comb.outputs[0], nm.inputs["Color"])
        blend = src["blend"]
        if blend == "BLEND_Masked" and base:
            t.links.new(base.outputs["Alpha"], b.inputs["Alpha"])
        elif base and baked.get("color", {}).get("alpha"):
            m.surface_render_method = "BLENDED"
            t.links.new(base.outputs["Alpha"], b.inputs["Alpha"])
        elif blend not in ("BLEND_Opaque", "BLEND_Masked"):
            m.surface_render_method = "BLENDED"
            b.inputs["Alpha"].default_value = min(1.0, max(0.05, info.get("alpha", 0.5)))

    def _glow_card(self, path):
        """Fog and light sheets faded by vertex alpha: a plain texture cannot show them."""
        m = self.doc["materials"].get(path)
        return bool(m and m["lighting"] == "MLM_Unlit" and m["blend"] in ("BLEND_Translucent", "BLEND_Additive")
                    and any(n[0] == "in" and n[1] == "COLOR0" and n[2] == 3 for n in m.get("nodes", ())))

    def _baked(self, src):
        if not self.baked_index and (self.o["plain"] or self.o["target"] != "BLENDER"):
            p = os.path.join(self.dir, "textures", "baked", "index.json")
            self.baked_index, self.baked_objects, self.tint, self.tint_colors = {}, {}, {"objects": {}, "materials": {}}, {}
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
                self.baked_index, self.baked_objects = d["materials"], d["objects"]
                self.tint = d.get("tint", self.tint)
                if d.get("layout"):
                    with np.load(os.path.join(os.path.dirname(p), "layout.npz")) as z:
                        self.layouts = {str(n): z[f"t{i}"] for i, n in enumerate(z["names"])}
                if self.tint["objects"]:
                    with np.load(os.path.join(os.path.dirname(p), "tint.npz")) as z:
                        self.tint_colors = {k: z[k] for k in z.files}
        return self.baked_index.get(src["path"], {})

    def _file(self, name):
        if name not in self.images:
            self.images[name] = bpy.data.images.load(os.path.join(self.dir, name))
        return self.images[name]

    def _opengl_normal(self, img):
        """Copy of a normal map with green flipped and blue rebuilt, for formats
        that can only reference image files."""
        key = "gl", img.name
        if key not in self.images:
            w, h = img.size
            a = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(a)
            a = a.reshape(-1, 4)
            a[:, 1] = 1 - a[:, 1]
            xy = a[:, :2] * 2 - 1
            a[:, 2] = np.sqrt(np.clip(1 - (xy ** 2).sum(1), 0, 1)) * 0.5 + 0.5
            a[:, 3] = 1
            new = bpy.data.images.new(img.name + "_gl", w, h, is_data=True)
            new.pixels.foreach_set(a.ravel())
            folder = os.path.join(self.dir, "textures", "opengl_normals")
            os.makedirs(folder, exist_ok=True)
            new.filepath_raw, new.file_format = os.path.join(folder, bpy.path.clean_name(img.name) + ".png"), "PNG"
            new.save()
            self.images[key] = new
        return self.images[key]

    # -- meshes ------------------------------------------------------------
    def _arrays(self, src):
        lods = src["lods"]
        f = lods[min(self.o["lod"], len(lods) - 1)]
        if f not in self.cache:
            with np.load(os.path.join(self.dir, f)) as z:
                self.cache[f] = {k: z[k] for k in z.files}
        return self.cache[f]

    def mesh(self, path, light_id, color_id, tint_id=None, part=None):
        """``part`` limits the mesh to some triangles: (name, mask)."""
        key = path, light_id, color_id, tint_id, part and part[0]
        if key in self.meshes:
            return self.meshes[key]
        src = self.doc["meshes"][path]
        a = self._arrays(src)
        me = bpy.data.meshes.new(src["name"])
        me["rl_path"] = path
        nv, tris = len(a["co"]), a["ix"]
        # Triangles that use a vertex twice are invalid in Blender.
        ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        if part:
            ok &= part[1]
        slot = np.zeros(len(tris), np.int32)
        for first, count, sl in a["sec"]:
            slot[first:first + count] = sl
        tris, slot = tris[ok], slot[ok]
        me.vertices.add(nv)
        me.vertices.foreach_set("co", a["co"].ravel())
        me.loops.add(len(tris) * 3)
        loops = tris.ravel().astype(np.int32)
        me.loops.foreach_set("vertex_index", loops)
        me.polygons.add(len(tris))
        me.polygons.foreach_set("loop_start", np.arange(0, len(loops), 3, dtype=np.int32))
        me.polygons.foreach_set("material_index", slot)
        for k in range(8):
            if f"uv{k}" not in a:
                break
            uv = a[f"uv{k}"].astype(np.float32).copy()
            uv[:, 1] = 1.0 - uv[:, 1]
            me.uv_layers.new(name=f"UV{k}", do_init=False).data.foreach_set("uv", uv[loops].ravel())
            if k == 0 and (self.o["plain"] or self.o["target"] != "BLENDER"):
                own = getattr(self, "layouts", {}).get(path)
                if own is not None and len(own) == len(ok):
                    f = own[ok].reshape(-1, 2).copy()
                else:
                    lo, hi = a["co"][:, :2].min(0), a["co"][:, :2].max(0)
                    f = ((a["co"][:, :2] - lo) / np.maximum(hi - lo, 1e-3)).astype(np.float32)[loops]
                f[:, 1] = 1 - f[:, 1]
                me.uv_layers.new(name="UVFlat", do_init=False).data.foreach_set("uv", f.ravel())

        def attribute(name, kind, values, prop):
            me.attributes.new(name, kind, "POINT").data.foreach_set(prop, np.ascontiguousarray(values, np.float32).ravel())
        if self.o["plain"]:
            # Exported files carry every colour layer, so only the visible one is made.
            v = self.tint_colors.get(tint_id)
            attribute("rl_tint", "FLOAT_COLOR", np.ones((nv, 4)) if v is None or len(v) != nv else v / 255.0, "color")
        else:
            attribute("rl_tangent", "FLOAT_COLOR", a["ta"], "color")
        col = self.vertex[f"c{color_id}"] if color_id is not None else a.get("col")
        if not self.o["plain"]:
            attribute("rl_color", "FLOAT_COLOR", np.ones((nv, 4)) if col is None or len(col) != nv else col / 255.0, "color")
        if light_id is not None and self.o["lod"] == 0:
            lm = light_id[0]
            for n, k, scale in (("rl_lm_average", "a", light_id[1]), ("rl_lm_directional", "d", light_id[2])):
                v = (self.vertex[f"{k}{lm}"][:, :3] / 255.0) ** 2.2 * np.array(scale[:3])
                attribute(n, "FLOAT_VECTOR", v, "vector")
        for _ in range(max(1, int(slot.max(initial=0)) + 1)):
            me.materials.append(None)
        me.update(calc_edges=True)
        me.validate(clean_customdata=False)
        if len(me.loops) == len(loops):
            me.normals_split_custom_set_from_vertices(a["no"].tolist())
        self.meshes[key] = me
        return me

    # -- objects -----------------------------------------------------------
    def _sky(self):
        """Where Eevee has to see the far see-through layers of an arena to draw them in the game's order.

        The game sorts them by a priority, Eevee by the distance of the object's origin. Their origins
        go out along the direction they are seen in, further for a lower priority. The surfaces stay."""
        found = []
        if self.kind or self.o["plain"] or self.o["mode"] != "VISUAL":
            return {}
        for d in self.doc["objects"]:
            glass = [m for p in d["materials"] if (m := self.doc["materials"].get(p)) and m["blend"] in SEE_THROUGH and not m.get("solid")]
            if not glass or d.get("skinned") or d.get("instances"):
                continue
            q, m = self.doc["meshes"][d["mesh"]]["bounds"], np.array(d["matrix"], float).reshape(4, 4)
            at = m[:3, :3] @ (q[0], q[1], q[2]) + m[:3, 3]
            size = q[6] * np.linalg.norm(m[:3, :3], axis=0).max()
            far = float(np.linalg.norm(at))
            if max(far, size) > SKY:
                found.append((d.get("sort") or 0, far, d["id"]))
        ranks = {k: i for i, k in enumerate(sorted({f[0] for f in found}, reverse=True))}
        step = min(2.6, 1e4 ** (1 / max(len(ranks), 1)))
        top = max((f[1] for f in found), default=1.0) or 1.0
        return {i: 2000.0 * step ** (ranks[k] + 0.5 * far / top) for k, far, i in found}

    def _layers(self, d, mw, reach, light_id):
        """The pieces of a far layer, each with its origin where Eevee sorts it right: (mesh, matrix, offset)."""
        a = self._arrays(self.doc["meshes"][d["mesh"]])
        m = np.array(mw)
        way = np.einsum("ij,nj->ni", m[:3, :3], a["co"][a["ix"]].mean(1)) + m[:3, 3]
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
        mean = way.mean(0)
        if np.linalg.norm(mean) > 1e-3 and (way @ (mean / np.linalg.norm(mean))).min() > 0.93:
            cell = np.zeros(len(way), int)
        else:                                    # it surrounds the arena
            cell = (way @ COMPASS.T).argmax(1)
        for k in np.unique(cell):
            out = way[cell == k].mean(0)
            to = out / np.linalg.norm(out) * reach
            new = mw.copy()
            new.translation = to
            off = mw.to_3x3().inverted() @ (mw.translation - new.translation)
            me = self.mesh(d["mesh"], light_id, d.get("colors"), part=(f"{d['id']} {k}", cell == k))
            me.transform(Matrix.Translation(off))
            yield me, new, off

    def _objects(self):
        folders, count = {}, 0
        levels = {}
        sky = self._sky()
        cats, only_ids = set(self.o["categories"]), set(self.o["objects"])
        for d in self.doc["objects"]:
            if cats and d["category"] not in cats:
                continue
            if only_ids and d["id"] not in only_ids:
                continue
            if d["hidden"] and not self.o["hidden"] and not only_ids:
                continue
            if self.o["plain"] and self.kind in ("car", "ball", "power") and d.get("state", "idle") != "idle":
                continue                                # flames and the like: these files show the item at rest
            if self.o["plain"] and (d["category"] == CAPTURE_ONLY or all(self._glow_card(p) for p in d["materials"])):
                continue
            lm = d.get("lightmap") if self.o["mode"] == "VISUAL" else None
            light = light_id = None
            if lm and lm["kind"] == "vertex" and self.o["lod"] == 0:
                light, light_id = "vertex", (lm["key"], tuple(lm["s0"]), tuple(lm["s1"]))
            elif lm and lm["kind"] == "texture":
                light = lm["average"], lm["directional"], self.doc["meshes"][d["mesh"]]["lightmap_uv"]
            if self.o["plain"]:
                self._baked({"path": ""})
                me = self.mesh(d["mesh"], None, None, self.tint["objects"].get(str(d["id"])))
            else:
                me = self.mesh(d["mesh"], light_id, d.get("colors"))
            lv = d["level"]
            if lv not in levels:
                levels[lv] = self._collection(lv, self.root) if len(self.doc["levels"]) > 1 else self.root
            only = d["category"] == CAPTURE_ONLY
            cat = "Hidden in game" if d["hidden"] else d["category"]
            if (lv, cat) not in folders:
                c = folders[lv, cat] = self._collection(cat, levels[lv])
                if d["hidden"] or only:
                    c.hide_render = c.hide_viewport = True
            side = self._side(d) if self.o["plain"] else ""
            places = [(me, Matrix([m[i:i + 4] for i in range(0, 16, 4)]), None) for m in d.get("instances") or [d["matrix"]]]
            if d["id"] in sky and abs(places[0][1].to_3x3().determinant()) > 1e-9:
                places = list(self._layers(d, places[0][1], sky[d["id"]], light_id))
            for k, (me, mw, off) in enumerate(places):
                ob = bpy.data.objects.new(d["name"], me)
                folders[lv, cat].objects.link(ob)
                ob.matrix_world = mw
                if self.motion or d.get("skinned"):
                    self._move(ob, d, mw, folders[lv, cat])
                if self.control:
                    vehicle.attach(self, ob, d, mw)
                ob["rl_mirror"] = 1.0 if mw.to_3x3().determinant() < 0 else 0.0
                ob["rl_id"], ob["rl_mesh"] = d["id"], d["mesh"]
                q = self.doc["meshes"][d["mesh"]]["bounds"]          # game space
                ob["rl_bounds"], ob["rl_radius"] = [q[0], -q[1], q[2]], q[6] * max(mw.to_scale())
                if off:
                    ob["rl_place"], ob["rl_bounds"] = off, Vector(ob["rl_bounds"]) + off
                if isinstance(light, tuple):
                    ob["rl_s0"], ob["rl_s1"] = lm["s0"][:3], lm["s1"][:3]
                    ob["rl_lm_scale"], ob["rl_lm_bias"] = [*lm["scale"], 0.0], [*(lm["biases"][k] if "biases" in lm else lm["bias"]), 0.0]
                ob.visible_shadow = d["shadow"]
                for i, slot in enumerate(ob.material_slots):
                    slot.link = "OBJECT"
                    p = d["materials"][i] if i < len(d["materials"]) else None
                    slot.material = self.flat_material(d["id"], i, p, light, self._bent(d)) or self.material(p, light, side, self._bent(d))
                count += 1
        return count

    def _bent(self, d):
        return bool(d.get("skinned") and d.get("pose", {}).get("key") in self.motion and self.o["mode"] != "ORIGINAL" and self.o["exact_materials"] and not self.o["plain"])

    def _carry(self, ob, name, matrix):
        """Attach an object to the empty of the level actor that moves it."""
        d = self.doc.get("movers", {}).get(name)
        if d is None or (d["type"] != "spin" and d["key"] not in self.motion):
            return
        if name not in self.movers:
            if "movement" not in self.cache:
                self.cache["movement"] = self._collection("Movement", self.root)
            self.movers[name] = rig.mover(name, d, self.motion, self.cache["movement"], self.o["start"])
            if self.control:
                self.movers[name][0].parent = self.control
        e, inverse = self.movers[name]
        ob.parent, ob.matrix_parent_inverse = e, inverse
        ob.matrix_basis = matrix

    def _move(self, ob, d, matrix, folder):
        body = ob
        if d.get("skinned") and d.get("pose", {}).get("key") in self.motion:
            src, p = self.doc["meshes"][d["mesh"]], d["pose"]
            key = d["mesh"], p["key"], p["start"]
            if d["mesh"] not in self.arms:
                self.arms[d["mesh"]] = rig.armature(src, src["name"] + " rig")
            arm = self.arms[d["mesh"]].copy()
            folder.objects.link(arm)
            arm.matrix_world = matrix
            if key in self.arms:
                arm.animation_data_create().action = self.arms[key][0]
                arm.animation_data.action_slot = self.arms[key][1]
                for b in arm.pose.bones:
                    b.rotation_mode = "QUATERNION"
            else:
                self.arms[key] = rig.pose_action(arm, src, self.motion[p["key"]], p, self.o["start"]), arm.animation_data.action_slot
            if self._bent(d):
                rig.lean(ob.data, self._arrays(src))
            rig.weights(ob, self._arrays(src), src)
            ob.parent = arm
            ob.matrix_basis = Matrix.Identity(4)
            m = ob.modifiers.new("Armature", "ARMATURE")
            m.object = arm
            if self._bent(d):
                rig.bend(ob)
            ob = arm
        if d.get("mover"):
            self._carry(ob, d["mover"], matrix)
        if d.get("show") and self.doc.get("timeline"):
            rig.show_between(body, *(x + self.o["start"] for x in d["show"]))

    def _effects(self):
        """Particle systems, baked by the same code the desktop preview uses."""
        if not self.doc.get("effects"):
            return
        root = self._collection("Effects", self.root)
        line = self.doc.get("timeline")
        for emitters, frames, places in cascade.ambient(self.doc):
            name = places[0][0]["name"]
            made = [f for b in emitters if len(b["f"]) and (f := particles.build(self, b, f"{name} {b['name']}", root, frames, not line, self.o["start"]))]
            for i, (e, m) in enumerate(places):
                for f in made:
                    ob = f(Matrix(m.tolist()), 0 if line else (i * 97) % frames)
                    if e.get("mover") and self.motion:
                        self._carry(ob, e["mover"], Matrix(m.tolist()))
                    if self.control:
                        vehicle.attach(self, ob, e, Matrix(m.tolist()))

    # -- lights ------------------------------------------------------------
    def _lights(self):
        lights = [k for k in self.doc["lights"] if k["enabled"] and (k["baked"] or k["channels"].get("Static") or k["channels"].get("Dynamic"))]
        if not lights:
            return
        c = self._collection("Lights", self.root)
        for k in lights:
            d = bpy.data.lights.new(k["name"], k["type"])
            d.color = k["color"]
            d.use_shadow = k["shadows"]
            if k["type"] == "SUN":
                # Blender divides by pi, Unreal does not.
                d.energy = math.pi * k["brightness"]
                d.angle = math.radians(k["source_angle"])
            else:
                # Unreal fades to zero at the radius, Blender follows the inverse square:
                # give both the same light summed over the lit volume.
                r = k["radius"] / 100.0
                x = (np.arange(256) + 0.5) / 256
                share = float(((1 - x * x) ** k["falloff"] * x * x).mean())
                d.energy = 4 * math.pi ** 2 * r * r * share * k["brightness"]
                d.use_custom_distance, d.cutoff_distance = True, r
                d.shadow_soft_size = r / 8          # a wide source tames the inverse-square peak
            if k["type"] == "SPOT":
                d.spot_size = min(math.radians(2 * k["outer"]), math.pi)
                d.spot_blend = 1.0 - min(1.0, k["inner"] / max(k["outer"], 1e-3))
            ob = bpy.data.objects.new(k["name"], d)
            m = k["matrix"]
            fwd = Vector((m[0], m[4], m[8]))
            q = (fwd.normalized() if fwd.length > 1e-6 else Vector((0, 0, -1))).to_track_quat("-Z", "Y")
            ob.matrix_world = Matrix.Translation((m[3], m[7], m[11])) @ q.to_matrix().to_4x4()
            c.objects.link(ob)
            if k.get("studio"):
                ob["rl_studio"] = True
        # Their light is already in the lightmaps when those are used.
        if self.o["mode"] == "VISUAL":
            c.hide_render = c.hide_viewport = True

    # -- scene -------------------------------------------------------------
    def _scene(self):
        sc = bpy.context.scene
        w = bpy.data.worlds.new(f"{self.doc['map']} world")
        w["rl_map"] = "items" if self.kind else self.doc["map"]
        sc.world = w
        w.node_tree or setattr(w, "use_nodes", True)
        t = w.node_tree
        t.nodes.clear()
        s = N.Sockets(t)
        bg, out = t.nodes.new("ShaderNodeBackground"), t.nodes.new("ShaderNodeOutputWorld")
        t.links.new(bg.outputs[0], out.inputs[0])
        bg.inputs[0].default_value = (0, 0, 0, 1)
        if self.kind:                            # neutral grey, as in the app
            bg.inputs[0].default_value = (0.018, 0.021, 0.027, 1) if self.o["mode"] == "VISUAL" else (0.25, 0.27, 0.3, 1)
        elif self.o["mode"] != "VISUAL":
            # The colour the arena's own light baking used for its surroundings.
            env = self.doc["world"].get("lightmass", {})
            c = [(x / 255.0) ** 2.2 for x in env.get("EnvironmentColor", [0, 0, 0])[:3]]
            bg.inputs[0].default_value = (*c, 1)
            bg.inputs[1].default_value = env.get("EnvironmentIntensity", 1.0)
        N.layout(t)
        sc.cycles.transparent_max_bounces = max(sc.cycles.transparent_max_bounces, 64)
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.look = "None"
        if self.o["post"] and self.o["mode"] != "ORIGINAL":
            self.warnings += post.setup(sc, self.doc)


def remove_map(name):
    """Remove an earlier import of the same arena, with the data only it used."""
    for c in [c for c in bpy.data.collections if c.get("rl_map") == name]:
        objs = list(c.all_objects)
        subs = list(c.children_recursive)
        bpy.data.batch_remove([*objs, *subs, c])
    for w in [w for w in bpy.data.worlds if w.get("rl_map") == name]:
        bpy.data.worlds.remove(w)
    for ob in [o for o in bpy.data.objects if o.get("rl_baked") == name]:
        bpy.data.objects.remove(ob)
    for blocks, mark in ((bpy.data.meshes, "rl_path"), (bpy.data.materials, "rl_path"), (bpy.data.armatures, "rl_path"), (bpy.data.actions, "rl_path")):
        dead = [b for b in blocks if b.users == 0 and mark in b]
        if dead:
            bpy.data.batch_remove(dead)
    for _ in range(2):
        dead = [g for g in bpy.data.node_groups if g.users == 0 and g.name.startswith(("RLM ", "RL "))]
        if dead:
            bpy.data.batch_remove(dead)


def imported_maps():
    return [c for c in bpy.data.collections if "rl_map" in c]


def capture_name(doc, key):
    return f"{doc['map']} {key.split('.')[-1]} capture"


def capture_path(directory, key):
    return os.path.join(directory, "lighting", f"capture_{key.split('.')[-1]}.png")


def render_captures(doc, directory, width=512, samples=4):
    """Render the panoramas the game would capture for its reflections, from
    each capture actor's position, with the same range and blur."""
    todo = [(c, bpy.data.images.get(capture_name(doc, c["target"]))) for c in doc["captures"] if c.get("target")]
    todo = [(c, i) for c, i in todo if i is not None]
    if not todo:
        return []
    sc = bpy.context.scene
    keys = ("engine", "resolution_x", "resolution_y", "resolution_percentage", "filepath", "use_compositing")
    keep = {k: getattr(sc.render, k) for k in keys}
    fmt = sc.render.image_settings.file_format
    cam_data = bpy.data.cameras.new("RL capture")
    cam = bpy.data.objects.new("RL capture", cam_data)
    sc.collection.objects.link(cam)
    old, old_samples = sc.camera, sc.cycles.samples
    shown = [c for c in bpy.data.collections if c.name.startswith(CAPTURE_ONLY)]
    done = []
    try:
        for c in shown:
            c.hide_render = False
        sc.render.engine = "CYCLES"
        cam_data.type = "PANO"
        for owner in (cam_data, getattr(cam_data, "cycles", None)):
            if owner is not None and hasattr(owner, "panorama_type"):
                owner.panorama_type = "EQUIRECTANGULAR"
        cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
        cam_data.clip_end = horizon(doc)
        sc.camera, sc.cycles.samples = cam, samples
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, width // 2, 100
        sc.render.use_compositing = False
        sc.render.image_settings.file_format = "HDR"
        for c, image in todo:
            cam.location, cam_data.clip_start = c["location"], max(c["near"] / 100, cam_data.clip_end * NEAR)
            raw = capture_path(directory, c["target"])[:-4] + ".hdr"
            sc.render.filepath = raw
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(raw)
            a = np.empty(len(img.pixels), np.float32)
            img.pixels.foreach_get(a)
            bpy.data.images.remove(img)
            # The game's target is 8 bits per channel: nothing above white survives.
            a = np.clip(np.nan_to_num(a.reshape(width // 2, width, -1)[..., :3]), 0, 1)
            if c["blur"]:
                pixels = c["blur"] * c["size"] / 1280 / 2     # kernel is given for a 1280 pixel wide view
                a = np.clip(blur_panorama(a, pixels / c["size"] * math.pi / 2), 0, 1)
            v = np.ones((width // 2, width, 4), np.float32)
            v[..., :3] = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - 0.055)
            path = capture_path(directory, c["target"])
            tmp = bpy.data.images.new("RL tmp", width, width // 2)
            tmp.pixels.foreach_set(v.ravel())
            tmp.filepath_raw, tmp.file_format = path, "PNG"
            tmp.save()
            bpy.data.images.remove(tmp)
            os.remove(raw)
            image.source = "FILE"
            image.filepath = path
            image.colorspace_settings.name = "sRGB"
            image.reload()
            done.append(path)
    finally:
        for k, v in keep.items():
            setattr(sc.render, k, v)
        sc.render.image_settings.file_format = fmt
        sc.camera, sc.cycles.samples = old, old_samples
        for c in shown:
            c.hide_render = True
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cam_data)
    return done
