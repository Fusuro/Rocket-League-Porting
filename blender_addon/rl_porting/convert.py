"""Simple versions of the game's materials for renderers that cannot run its shaders.

Every material is described by the pictures the desktop app baked from its shader: colour,
glow, transparency and normal map. Octane gets nodes of its own next to the Blender ones;
Cinema 4D gets the same description as a file for its import script."""
import json
import os

import bpy
import numpy as np

MARK = "rl_simple"


def describe(imp, path, src, own=None) -> dict:
    """``own``: pictures made for one object, on the UV set UVFlat. Files are relative to the folder of the export."""
    b, info = own or imp.baked_index.get(path, {}), src.get("simple", {})
    tex = imp.doc["textures"]

    def stored(slot):
        k = info.get(slot)
        f = k and tex.get(k["key"], {}).get("file")
        return {"file": f, "strength": 1.0, "alpha": False, "scale": list(k["scale"])} if f else None
    color = b.get("color") or stored("base")
    unlit = src["lighting"] == "MLM_Unlit"
    normal = None if unlit else stored("normal")
    if normal:                                  # green up and blue rebuilt, as other programs expect
        img = imp.image(info["normal"]["key"])[0]
        normal["file"] = os.path.relpath(bpy.path.abspath(imp._opengl_normal(img).filepath_raw), imp.dir) if img else normal["file"]
    return {"color": color, "glow": b.get("emissive"), "normal": normal, "unlit": unlit, "two_sided": bool(src["two_sided"]), "uv": "UVFlat" if own else "UV0",
            "blend": src["blend"][6:].lower(), "tint": list(info.get("color") or (0.5, 0.5, 0.5)), "opacity": 1.0 if color or src["blend"] in ("BLEND_Opaque", "BLEND_Masked") else info.get("alpha", 0.5)}


def worn(ob) -> set:
    """Materials on the object or on its mesh."""
    return {m for m in (*ob.data.materials, *(s.material for s in ob.material_slots)) if m} if ob.type == "MESH" else set()


def looks(imp, b) -> dict:
    """Factor and picture cell of every particle for the plain picture of its material."""
    if imp.o["target"] == "BLENDER":
        return {}
    if not hasattr(imp, "fx_table"):
        p, imp.fx_table = os.path.join(imp.dir, "textures", "baked", "fx.npz"), {}
        if os.path.exists(p):
            with np.load(p) as z:
                imp.fx_table = {str(n): z[f"t{i}"] for i, n in enumerate(z["names"])}
    mats, n = [k for k in b["spec"].get("materials") or [] if k], len(b["f"])
    t = imp.fx_table.get(mats[0]) if mats else None
    if t is None or not len(t):
        return {"tint": np.asarray(b["col"], np.float32), "cell": np.tile(np.float32([0, 0, 1]), (n, 1))}
    rows = np.column_stack([b["col"], b["dyn"]]).astype(np.float32)
    span = np.maximum(np.abs(t[:, :8]).max(0), 1e-3)
    kinds, back = np.unique(np.round(rows / span * 64).astype(np.int32), axis=0, return_inverse=True)
    a, near = t[:, :8] / span, np.empty(len(kinds), int)
    for i in range(0, len(kinds), 500):
        near[i:i + 500] = ((kinds[i:i + 500, None] / 64 - a[None]) ** 2).sum(-1).argmin(1)
    near = near[back.ravel()]
    return {"tint": t[near, 8:12], "cell": t[near, 12:15]}


def prepare(imp) -> dict:
    """Store the description on every material of an import; returns them by material name."""
    imp._baked({"path": ""})
    moving = {m.name for ob in imp.root.all_objects if "rl_effect" in ob or "rl_particle" in ob for m in worn(ob)}
    out = {}
    for m in {m for ob in imp.root.all_objects for m in worn(ob)}:
        src = imp.doc["materials"].get(m.get("rl_path"))
        if src:
            d = describe(imp, m["rl_path"], src, imp.baked_objects.get(m.get("rl_flat")))
            d["particle"] = m.name in moving
            out[m.name] = d
            m[MARK] = json.dumps({**d, "folder": imp.dir})
    return out


# -- Octane --------------------------------------------------------------------------
def octane_ready() -> bool:
    return hasattr(bpy.types, "OctaneUniversalMaterial")


def _new(t, *names):
    for n in names:
        try:
            return t.nodes.new(n)
        except RuntimeError:
            continue
    raise RuntimeError(f"this version of Octane has no {names[0]} node")


def _pin(node, *names):
    """A socket by name; names changed their capitals between versions."""
    low = {s.name.lower(): s for s in node.inputs}
    return next((low[n.lower()] for n in names if n.lower() in low), None)


def _set(node, value, *names):
    s = _pin(node, *names)
    if s is not None and hasattr(s, "default_value"):
        try:
            s.default_value = value
        except (TypeError, ValueError):
            try:
                s.default_value = (*value, 1.0) if len(value) == 3 else value[:3]
            except TypeError:
                pass


def _link(t, a, node, *names):
    s = _pin(node, *names)
    if s is None:
        return False
    t.links.new(a.outputs[0] if hasattr(a, "outputs") else a, s)
    return True


def octane(m) -> None:
    """Build Octane nodes in ``m`` from its description. The Blender nodes stay as they are."""
    d, t = json.loads(m[MARK]), m.node_tree
    for n in [n for n in t.nodes if n.get("rl_octane")]:
        t.nodes.remove(n)
    x0 = max((n.location.x for n in t.nodes), default=0) + 700
    made = []

    def new(x, y, *names):
        n = _new(t, *names)
        n["rl_octane"] = 1
        n.location = (x0 + x, y)
        made.append(n)
        return n

    def picture(k, y, grey=False, data=False):
        path = os.path.join(d["folder"], k["file"])
        img = bpy.data.images.load(path, check_existing=True)
        if data:
            img.colorspace_settings.name = "Non-Color"
        n = new(0, y, *(("OctaneAlphaImage", "ShaderNodeOctAlphaImageTex") if grey else ("OctaneRGBImage", "ShaderNodeOctImageTex")))
        n.image = img
        if not data and d.get("uv") == "UVFlat":            # the second UV set of the mesh
            try:
                where = new(-300, y, "OctaneMeshUVProjection")
                _set(where, 2, "UV set")
                _link(t, where, n, "Projection")
            except RuntimeError as ex:
                print(f"RL Porting: {m.name}: {ex}. Choose the UV set UVFlat for its pictures by hand")
        _set(n, 1.0 if data or grey else 2.2, "Legacy gamma", "Gamma")
        return n

    def times(a, b, y):
        n = new(300, y, "OctaneMultiplyTexture", "ShaderNodeOctMultiplyTex")
        _link(t, a, n, "Texture 1", "Texture1")
        _link(t, b, n, "Texture 2", "Texture2")
        return n

    def attribute(name, y, grey):
        n = new(0, y, "OctaneGreyscaleVertexAttribute" if grey else "OctaneColorVertexAttribute", "ShaderNodeOctVertexGreyscaleAttributeTex" if grey else "ShaderNodeOctVertexColorAttributeTex")
        _set(n, name, "Name")
        return n
    mat = new(650, 0, "OctaneUniversalMaterial")
    out = new(950, 0, "ShaderNodeOutputMaterial")
    try:
        out.target = "octane"
    except TypeError:                               # the name of the target is up to the add-on
        pass
    t.links.new(mat.outputs[0], out.inputs[0])
    _set(mat, 0.0, "Metallic")
    _set(mat, 0.5, "Roughness")
    color = picture(d["color"], 300) if d["color"] else None
    if color and d["particle"]:
        color = times(color, attribute("fx_tint", 450, False), 380)
    glow = color if d["unlit"] else picture(d["glow"], -400) if d["glow"] else None
    if d["unlit"]:
        _set(mat, (0.0, 0.0, 0.0), "Albedo")
        _set(mat, 0.0, "Specular")
    elif color:
        _link(t, color, mat, "Albedo")
    else:
        _set(mat, tuple(d["tint"]), "Albedo")
    if glow:
        e = new(350, -400, "OctaneTextureEmission", "ShaderNodeOctTextureEmission")
        _link(t, glow, e, "Texture")
        _set(e, float((d["color"] if d["unlit"] else d["glow"])["strength"]), "Power")
        _set(e, True, "Surface brightness")
        _set(e, True, "Double sided")
        _link(t, e, mat, "Emission")
    if d["color"] and (d["color"]["alpha"] or d["blend"] == "masked"):
        a = picture(d["color"], 0, True)
        if d["particle"]:
            a = times(a, attribute("fx_alpha", 100, True), 60)
        _link(t, a, mat, "Opacity")
    else:
        _set(mat, float(d["opacity"]), "Opacity")
    if d["normal"]:
        _link(t, picture(d["normal"], -700, data=True), mat, "Normal")
    for n in made:
        n.select = False


def to_octane(collection=None) -> tuple:
    """(materials converted, problems)."""
    names = {m.name for ob in collection.all_objects for m in worn(ob)} if collection else None
    done, bad = 0, []
    for m in bpy.data.materials:
        if MARK in m and (names is None or m.name in names):
            try:
                octane(m)
                done += 1
            except (RuntimeError, AttributeError, KeyError, OSError) as ex:
                bad.append(f"{m.name}: {ex}")
    return done, bad


# -- mesh data other programs understand ------------------------------------------------
def _plain_tree(drop=()):
    name = "RL Exchange" + (" (files)" if drop else "")
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    t = bpy.data.node_groups.new(name, "GeometryNodeTree")
    t.is_modifier = True
    for way in ("INPUT", "OUTPUT"):
        t.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
    from .particles import G
    g = G(t)
    geo = g.node("GeometryNodeRealizeInstances", (t.nodes.new("NodeGroupInput").outputs[0],)).outputs[0]
    if drop:                                       # files keep only the layers of the first frame, so it must never be empty
        dot = g.node("GeometryNodeMeshCircle", fill_type="NGON")
        dot.inputs["Vertices"].default_value, dot.inputs["Radius"].default_value = 3, 0.0
        both = g.node("GeometryNodeJoinGeometry")
        g.l.new(dot.outputs[0], both.inputs[0])
        g.l.new(geo, both.inputs[0])
        geo = both.outputs[0]
    uv, cell = g.xyz(g.attr("UV0")), g.xyz(g.attr("fx_cell"))          # the particle's part of the picture
    u = g.math("MULTIPLY_ADD", uv[0], cell[2], cell[0])
    v = g.math("SUBTRACT", g.math("SUBTRACT", 1.0, cell[1]), g.math("MULTIPLY", g.math("SUBTRACT", 1.0, uv[1]), cell[2]))
    geo = g.store(geo, "UVMap", g.join(u, v, 0.0), "FLOAT2", "CORNER")
    c = g.attr("fx_tint", "FLOAT_COLOR")
    geo = g.store(geo, "Col", c, "FLOAT_COLOR", "CORNER")
    geo = g.store(geo, "fx_alpha", g.node("FunctionNodeSeparateColor", (c,)).outputs[3], "FLOAT")
    for n in drop:                                 # layers only the game's shaders read
        r = g.node("GeometryNodeRemoveAttribute", {"Geometry": geo})
        r.inputs["Name"].default_value = n
        geo = r.outputs[0]
    g.l.new(geo, t.nodes.new("NodeGroupOutput").inputs[0])
    return t


LAYERS = ("rl_tangent", "rl_color", "fx_color", "fx_dyn", "fx_tint", "fx_alpha", "fx_cell", "fx_frame", "fx_cam", "fx_rot", "fx_face", "fx_u", "fx_a1", "fx_a2", "fx_corner", "fx_rect", "fx_size", "fx_turn", "UV0", "UV1")


def exchange_data(root, everything=False, lean=False) -> list:
    """Texture coordinates and particle colours as ordinary mesh layers. Returns the objects."""
    obs = [ob for ob in root.all_objects if ob.type == "MESH" and "rl_particle" not in ob and (everything or "rl_effect" in ob)]
    for ob in obs:
        if "Exchange" not in ob.modifiers and "rl_effect" in ob:
            ob.modifiers.new("Exchange", "NODES").node_group = _plain_tree(LAYERS if lean else ())
    return obs


class RLP_OT_octane(bpy.types.Operator):
    """Give every imported material Octane nodes. Needs the OctaneRender add-on"""
    bl_idname = "rlp.octane"
    bl_label = "Prepare for Octane"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return octane_ready()

    def execute(self, context):
        n, bad = to_octane()
        for b in bad:
            print("RL Porting:", b)
        self.report({"WARNING"} if bad else {"INFO"}, f"{n} materials have Octane nodes" + (f", {len(bad)} failed (see the console)" if bad else ""))
        return {"FINISHED"}


CLASSES = (RLP_OT_octane,)
