"""Baked particle systems as Blender objects.

Every emitter becomes one mesh that stores all its frames; geometry nodes keep
the current one, turn the sprites to the camera and bring in particle meshes.
Nothing has to be simulated in Blender, and both Eevee and Cycles render it."""
import bpy
import numpy as np

from . import cascade, convert

VIEWER = "RL Viewer"


def viewer():
    """Empty that follows the 3D view while the add-on runs, see :func:`follow`.

    Its size tells the sprites whom to face: 1 the scene's camera, which needs no add-on, 2 this empty."""
    ob = bpy.data.objects.get(VIEWER)
    if ob is None:
        ob = bpy.data.objects.new(VIEWER, None)
        ob.empty_display_size = 0.01
        cam = bpy.context.scene.camera
        if cam:
            ob.matrix_world = cam.matrix_world
        else:
            ob.location = (0, -60, 20)
            ob.rotation_euler = (1.3, 0, 0)
    if ob.name not in bpy.context.scene.collection.all_objects:
        bpy.context.scene.collection.objects.link(ob)
    ob.hide_viewport = False
    ob.hide_select = ob.hide_render = True
    return ob


def _look():
    """View matrix of the largest 3D view that is not looking through the camera."""
    best = None
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type != "VIEW_3D":
                continue
            r = a.spaces.active.region_3d
            if r and (best is None or a.width * a.height > best[0]):
                best = a.width * a.height, r
    if best is None or best[1].view_perspective == "CAMERA":
        return None
    return best[1].view_matrix.inverted()


def follow():
    """Timer: sprites turn to the 3D view the user is working in."""
    ob = bpy.data.objects.get(VIEWER)
    if ob is None or bpy.app.background:
        return 1.0
    try:
        m = _look()
        if m is None:
            if ob.scale[0] > 1.5:
                ob.scale = (1.0, 1.0, 1.0)
            return 0.1
        loc, rot = m.to_translation(), m.to_euler()
        if ob.scale[0] < 1.5 or (ob.location - loc).length > 1e-3 or max(abs(a - b) for a, b in zip(ob.rotation_euler, rot)) > 1e-3:
            ob.location, ob.rotation_euler, ob.scale = loc, rot, (2.0, 2.0, 2.0)
    except (AttributeError, ReferenceError, RuntimeError):      # Blender is busy, for example rendering
        return 0.5
    return 0.04


@bpy.app.handlers.persistent
def release(*_):
    """Before saving: without the add-on the sprites have to face the camera."""
    ob = bpy.data.objects.get(VIEWER)
    if ob:
        ob.scale = (1.0, 1.0, 1.0)


def start():
    if not bpy.app.timers.is_registered(follow):
        bpy.app.timers.register(follow, first_interval=0.5, persistent=True)
    if release not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(release)


def stop():
    release()
    if bpy.app.timers.is_registered(follow):
        bpy.app.timers.unregister(follow)
    if release in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(release)


class G:
    """Short notation for geometry nodes."""

    def __init__(self, tree):
        self.t, self.l = tree, tree.links

    def node(self, kind, inputs=(), **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs.items() if isinstance(inputs, dict) else enumerate(inputs)):
            if v is None:
                continue
            s = n.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.l.new(v, s)
            else:
                s.default_value = v
        return n

    def attr(self, name, kind="FLOAT_VECTOR"):
        n = self.node("GeometryNodeInputNamedAttribute", data_type=kind)
        n.inputs["Name"].default_value = name
        return next(o for o in n.outputs if o.enabled and o.name == "Attribute")

    def store(self, geo, name, value, kind="FLOAT_VECTOR", domain="POINT"):
        n = self.node("GeometryNodeStoreNamedAttribute", data_type=kind, domain=domain)
        self.l.new(geo, n.inputs["Geometry"])
        n.inputs["Name"].default_value = name
        s = next(i for i in n.inputs if i.enabled and i.name == "Value")
        if isinstance(value, bpy.types.NodeSocket):
            self.l.new(value, s)
        else:
            s.default_value = value
        return n.outputs["Geometry"]

    def math(self, op, *a):
        return self.node("ShaderNodeMath", a, operation=op).outputs[0]

    def v(self, op, *a):
        n = self.node("ShaderNodeVectorMath", a, operation=op)
        return n.outputs[1 if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else 0]

    def scale(self, a, f):
        return self.node("ShaderNodeVectorMath", {0: a, "Scale": f}, operation="SCALE").outputs[0]

    def xyz(self, a):
        return self.node("ShaderNodeSeparateXYZ", (a,)).outputs

    def join(self, x, y, z):
        return self.node("ShaderNodeCombineXYZ", (x, y, z)).outputs[0]

    def pick(self, cond, no, yes, kind="VECTOR"):
        n = self.node("GeometryNodeSwitch", input_type=kind)
        for s, x in zip([i for i in n.inputs if i.enabled], (cond, no, yes)):
            if isinstance(x, bpy.types.NodeSocket):
                self.l.new(x, s)
            elif x is not None:
                s.default_value = x
        return next(o for o in n.outputs if o.enabled)

    def equal(self, a, b):
        return self.node("ShaderNodeMath", (a, b, 0.25), operation="COMPARE").outputs[0]


def _tree(name, extra):
    t = bpy.data.node_groups.new(name, "GeometryNodeTree")
    t.is_modifier = True
    t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for n, kind, default in [("Frames", "Int", 1), ("Loop", "Bool", True), ("Start (seconds)", "Float", 0.0), ("Speed", "Float", 1.0), ("Offset", "Int", 0), *extra]:
        s = t.interface.new_socket(n, in_out="INPUT", socket_type=f"NodeSocket{kind}")
        if default is not None:
            s.default_value = default
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    return t, G(t), t.nodes.new("NodeGroupInput").outputs, t.nodes.new("NodeGroupOutput").inputs


def _current(g, i):
    """The geometry of the frame being shown."""
    t = g.math("MULTIPLY", g.math("SUBTRACT", g.node("GeometryNodeInputSceneTime").outputs["Seconds"], i["Start (seconds)"]), i["Speed"])
    f = g.math("FLOOR", g.math("ADD", g.math("MULTIPLY", t, float(cascade.RATE)), 1e-3))
    f = g.pick(i["Loop"], f, g.math("FLOORED_MODULO", g.math("ADD", f, i["Offset"]), i["Frames"]), "FLOAT")
    n = g.node("GeometryNodeSeparateGeometry", domain="POINT")
    g.l.new(i["Geometry"], n.inputs[0])
    g.l.new(g.equal(g.attr("fx_frame", "INT"), f), n.inputs[1])
    return n.outputs[0]


def _view(g):
    """(right, up, eye position) of the camera, or of the 3D view while working."""
    cam = g.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    g.l.new(g.node("GeometryNodeInputActiveCamera").outputs[0], cam.inputs["Object"])
    me = g.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    me.inputs["Object"].default_value = viewer()
    own = g.math("GREATER_THAN", g.xyz(me.outputs["Scale"])[0], 1.5)
    live = g.math("MULTIPLY", g.node("GeometryNodeIsViewport").outputs[0], own)
    loc = g.pick(live, cam.outputs["Location"], me.outputs["Location"])
    rot = g.pick(live, cam.outputs["Rotation"], me.outputs["Rotation"], "ROTATION")
    axis = lambda v: g.node("FunctionNodeRotateVector", {0: v, 1: rot}).outputs[0]
    return axis((1.0, 0.0, 0.0)), axis((0.0, 1.0, 0.0)), loc


def _towards(g, eye):
    return g.v("NORMALIZE", g.v("SUBTRACT", eye, g.node("GeometryNodeInputPosition").outputs[0]))


def _tangent(g, geo, direction):
    x = g.xyz(direction)
    c = g.node("FunctionNodeCombineColor", (x[0], x[1], x[2], 1.0)).outputs[0]
    return g.store(geo, "rl_tangent", c, "FLOAT_COLOR")


def sprite_tree():
    name = "RL FX Sprites"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    t, g, i, o = _tree(name, [("Material", "Material", None)])
    geo = _current(g, i)
    right, up, eye = _view(g)
    to, face, a1, a2, rot = _towards(g, eye), g.attr("fx_face", "INT"), g.attr("fx_a1"), g.attr("fx_a2"), g.attr("fx_rot", "FLOAT")
    fixed, turn = g.equal(face, 2.0), g.math("MAXIMUM", g.equal(face, 1.0), g.equal(face, 3.0))
    r0, u0 = g.pick(fixed, right, a1), g.pick(fixed, up, a2)
    s, c = g.math("SINE", rot), g.math("COSINE", rot)
    U = g.v("SUBTRACT", g.scale(r0, c), g.scale(u0, s))
    V = g.v("ADD", g.scale(u0, c), g.scale(r0, s))
    U = g.pick(turn, U, g.v("NORMALIZE", g.v("CROSS_PRODUCT", a1, to)))
    V = g.pick(turn, V, a1)
    geo = g.store(geo, "fx_u", U)
    rotation = g.node("FunctionNodeAxesToRotation", primary_axis="Z", secondary_axis="X")
    g.l.new(g.v("CROSS_PRODUCT", U, V), rotation.inputs[0]); g.l.new(U, rotation.inputs[1])
    geo = g.store(geo, "fx_turn", rotation.outputs[0], "QUATERNION")
    move = g.node("GeometryNodeSetPosition")
    g.l.new(geo, move.inputs["Geometry"]); g.l.new(g.scale(to, g.attr("fx_cam", "FLOAT")), move.inputs["Offset"])
    quad = g.node("GeometryNodeMeshGrid", (1.0, 1.0, 2, 2)).outputs[0]
    p = g.xyz(g.node("GeometryNodeInputPosition").outputs[0])
    quad = g.store(quad, "fx_corner", g.join(g.math("ADD", p[0], 0.5), g.math("SUBTRACT", 0.5, p[1]), 0.0))
    inst = g.node("GeometryNodeInstanceOnPoints")
    g.l.new(move.outputs[0], inst.inputs["Points"]); g.l.new(quad, inst.inputs["Instance"])
    g.l.new(g.attr("fx_turn", "QUATERNION"), inst.inputs["Rotation"]); g.l.new(g.attr("fx_size"), inst.inputs["Scale"])
    geo = g.node("GeometryNodeRealizeInstances", (inst.outputs[0],)).outputs[0]
    q, k = g.xyz(g.attr("fx_corner")), g.node("FunctionNodeSeparateColor", (g.attr("fx_rect", "FLOAT_COLOR"),)).outputs
    u = g.math("MULTIPLY_ADD", q[0], k[2], k[0])
    v = g.math("SUBTRACT", 1.0, g.math("MULTIPLY_ADD", q[1], k[3], k[1]))
    geo = g.store(geo, "UV0", g.join(u, v, 0.0))
    geo = g.store(geo, "UV1", g.join(u, v, 0.0))
    geo = g.store(geo, "rl_color", (1.0, 1.0, 1.0, 1.0), "FLOAT_COLOR")
    geo = _tangent(g, geo, g.attr("fx_u"))
    m = g.node("GeometryNodeSetMaterial")
    g.l.new(geo, m.inputs["Geometry"]); g.l.new(i["Material"], m.inputs["Material"]); g.l.new(m.outputs[0], o[0])
    return t


def mesh_tree(places=False):
    """``places``: also keep every particle's matrix, for materials that ask for it."""
    name = "RL FX Meshes" + (" (moving)" if places else "")
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    t, g, i, o = _tree(name, [("Mesh", "Object", None)])
    geo = _current(g, i)
    _, _, eye = _view(g)
    to = _towards(g, eye)
    look = g.node("FunctionNodeAxesToRotation", primary_axis="X", secondary_axis="Y")
    g.l.new(to, look.inputs[0]); g.l.new(g.v("CROSS_PRODUCT", (0.0, 0.0, 1.0), to), look.inputs[1])
    keep = g.node("FunctionNodeAxesToRotation", primary_axis="X", secondary_axis="Z")
    g.l.new(g.attr("fx_a1"), keep.inputs[0]); g.l.new(to, keep.inputs[1])
    own, face = g.attr("fx_turn", "QUATERNION"), g.attr("fx_face", "INT")
    aim = g.node("FunctionNodeRotateRotation", rotation_space="GLOBAL")
    g.l.new(own, aim.inputs[0]); g.l.new(g.pick(g.equal(face, 2), look.outputs[0], keep.outputs[0], "ROTATION"), aim.inputs[1])
    geo = g.store(geo, "fx_turn", g.pick(g.math("GREATER_THAN", face, 0.5), own, aim.outputs[0], "ROTATION"), "QUATERNION")
    move = g.node("GeometryNodeSetPosition")
    g.l.new(geo, move.inputs["Geometry"]); g.l.new(g.scale(to, g.attr("fx_cam", "FLOAT")), move.inputs["Offset"])
    src = g.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    g.l.new(i["Mesh"], src.inputs["Object"])
    inst = g.node("GeometryNodeInstanceOnPoints")
    part = src.outputs["Geometry"]
    if places:
        part = g.store(part, "fx_local", g.node("GeometryNodeInputPosition").outputs[0])
    g.l.new(move.outputs[0], inst.inputs["Points"]); g.l.new(part, inst.inputs["Instance"])
    g.l.new(g.attr("fx_turn", "QUATERNION"), inst.inputs["Rotation"]); g.l.new(g.attr("fx_size"), inst.inputs["Scale"])
    geo = inst.outputs[0]
    if places:
        m = g.node("GeometryNodeInstanceTransform").outputs[0]
        for n, e in (("x", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)), ("z", (0.0, 0.0, 1.0))):
            geo = g.store(geo, f"fx_{n}", g.node("FunctionNodeTransformDirection", {0: e, 1: m}).outputs[0], domain="INSTANCE")
        geo = g.store(geo, "fx_org", g.node("FunctionNodeTransformPoint", {0: (0.0, 0.0, 0.0), 1: m}).outputs[0], domain="INSTANCE")
    geo = g.node("GeometryNodeRealizeInstances", (geo,)).outputs[0]
    tan = g.node("FunctionNodeRotateVector", {0: g.attr("rl_tangent"), 1: g.attr("fx_turn", "QUATERNION")}).outputs[0]
    g.l.new(_tangent(g, geo, tan), o[0])
    return t


def trail_tree():
    name = "RL FX Trails"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    t, g, i, o = _tree(name, [("Material", "Material", None), ("World Up", "Bool", False)])
    geo = _current(g, i)
    _, _, eye = _view(g)
    tan, info = g.attr("fx_a1"), g.xyz(g.attr("fx_a2"))          # signed half width, sheet angle
    to = g.pick(i["World Up"], _towards(g, eye), (0.0, 0.0, 1.0))
    side = g.v("NORMALIZE", g.v("CROSS_PRODUCT", tan, to))
    n = g.v("CROSS_PRODUCT", side, tan)
    side = g.v("ADD", g.scale(side, g.math("COSINE", info[1])), g.scale(n, g.math("SINE", info[1])))
    move = g.node("GeometryNodeSetPosition")
    g.l.new(geo, move.inputs["Geometry"]); g.l.new(g.scale(side, info[0]), move.inputs["Offset"])
    geo = _tangent(g, move.outputs[0], tan)
    geo = g.store(geo, "rl_color", (1.0, 1.0, 1.0, 1.0), "FLOAT_COLOR")
    m = g.node("GeometryNodeSetMaterial")
    g.l.new(geo, m.inputs["Geometry"]); g.l.new(i["Material"], m.inputs["Material"]); g.l.new(m.outputs[0], o[0])
    return t


def quaternions(m):
    """(n,3,3) column-vector rotations to w, x, y, z."""
    m = np.asarray(m, float)
    t = np.stack([m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                  m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2], m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]], 1)
    k = t.argmax(1)
    s = np.sqrt(np.maximum(t[np.arange(len(m)), k] + 1, 1e-12)) * 2
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    d, e, f = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    q = np.empty((len(m), 4))
    for i, row in enumerate(((s * s / 4, a, b, c), (a, s * s / 4, d, e), (b, d, s * s / 4, f), (c, e, f, s * s / 4))):
        w = k == i
        q[w] = np.stack(row, 1)[w] / s[w, None]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _attribute(me, name, kind, values, prop, dtype=np.float32):
    me.attributes.new(name, kind, "POINT").data.foreach_set(prop, np.ascontiguousarray(values, dtype).ravel())


def _points(name, b):
    n = len(b["f"])
    me = bpy.data.meshes.new(name)
    me["rl_path"] = "fx"
    if b["kind"] == "trail":
        sheets = max(int(b["spec"]["type"].get("sheets", 1)), 1)
        rep = lambda a: np.tile(np.repeat(a, 2, 0), (sheets,) + (1,) * (a.ndim - 1))
        side = np.tile([1.0, -1.0], n * sheets)
        seg = np.flatnonzero((b["f"][1:] == b["f"][:-1]) & (b["strip"][1:] == b["strip"][:-1]))
        quads = np.concatenate([np.stack([seg * 2, seg * 2 + 2, seg * 2 + 3, seg * 2 + 1], 1) + s * 2 * n for s in range(sheets)]).astype(np.int32)
        me.vertices.add(2 * n * sheets)
        me.vertices.foreach_set("co", rep(b["pos"]).ravel())
        me.loops.add(quads.size)
        me.loops.foreach_set("vertex_index", quads.ravel())
        me.polygons.add(len(quads))
        me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
        _attribute(me, "fx_frame", "INT", rep(b["f"]), "value", np.int32)
        _attribute(me, "fx_a1", "FLOAT_VECTOR", rep(b["tan"]), "vector")
        angle = np.repeat(np.arange(sheets) * np.pi / sheets, 2 * n)
        _attribute(me, "fx_a2", "FLOAT_VECTOR", np.stack([rep(b["width"]) * 0.5 * side, angle, 0 * side], 1), "vector")
        across = (side < 0).astype(float)
        for k, u in enumerate((rep(b["u"])[:, 0], rep(b["u"])[:, 1])):
            _attribute(me, f"UV{k}", "FLOAT_VECTOR", np.stack([u, 1 - across, 0 * u], 1), "vector")
        _attribute(me, "fx_color", "FLOAT_COLOR", rep(b["col"]), "color")
        _attribute(me, "fx_dyn", "FLOAT_COLOR", rep(b["dyn"]), "color")
        if b.get("tint") is not None:
            _attribute(me, "fx_tint", "FLOAT_COLOR", rep(b["tint"]), "color")
            _attribute(me, "fx_cell", "FLOAT_VECTOR", rep(b["cell"]), "vector")
        me.update(calc_edges=True)
        return me
    me.vertices.add(n)
    me.vertices.foreach_set("co", b["pos"].ravel())
    _attribute(me, "fx_frame", "INT", b["f"], "value", np.int32)
    _attribute(me, "fx_color", "FLOAT_COLOR", b["col"], "color")
    _attribute(me, "fx_dyn", "FLOAT_COLOR", b["dyn"], "color")
    if b.get("tint") is not None:                  # what the two do to the plain picture of the material
        _attribute(me, "fx_tint", "FLOAT_COLOR", b["tint"], "color")
        _attribute(me, "fx_cell", "FLOAT_VECTOR", b["cell"], "vector")
    _attribute(me, "fx_cam", "FLOAT", b["cam"], "value")
    if b["kind"] == "sprite":
        _attribute(me, "fx_size", "FLOAT_VECTOR", np.column_stack([b["size"], np.ones(n)]), "vector")
        _attribute(me, "fx_rot", "FLOAT", b["rot"], "value")
        _attribute(me, "fx_rect", "FLOAT_COLOR", b["rect"], "color")
        _attribute(me, "fx_face", "INT", b["face"], "value", np.int32)
        _attribute(me, "fx_a1", "FLOAT_VECTOR", b["a1"], "vector")
        _attribute(me, "fx_a2", "FLOAT_VECTOR", b["a2"], "vector")
    else:
        _attribute(me, "fx_size", "FLOAT_VECTOR", b["scale"], "vector")
        _attribute(me, "fx_turn", "QUATERNION", quaternions(b["axes"]), "value")
        _attribute(me, "fx_face", "INT", b["face"], "value", np.int32)
        _attribute(me, "fx_a1", "FLOAT_VECTOR", b["a1"], "vector")
    me.update()
    return me


def set_inputs(mod, **values):
    ids = {s.name: s.identifier for s in mod.node_group.interface.items_tree if s.item_type == "SOCKET" and s.in_out == "INPUT"}
    new = getattr(getattr(mod, "properties", None), "inputs", None)          # since Blender 5.2
    for k, v in values.items():
        if new is not None:
            getattr(new, ids[k]).value = v
        elif v is not None:
            mod[ids[k]] = v


def build(imp, b, name, collection, frames, loop, start=0.0):
    """Mesh data and modifier setup for one baked emitter.
    ``imp`` is the running importer. Returns a function that adds an object."""
    b = {**b, **convert.looks(imp, b)}
    me = _points(name, b)
    mats = [imp.material(k, None) for k in b["spec"].get("materials") or [] if k]
    kind = b["kind"]
    used = [imp.doc["materials"].get(k) or {} for k in b["spec"].get("materials") or []]
    places = any(m.get("vertex") or any(n[0] == "in" and n[1][:3] in ("LTW", "WTL") for n in m.get("nodes", ())) for m in used)
    template = None
    if kind == "mesh":
        template = _template(imp, b, mats)
        if template is None:
            return None

    def add(matrix, offset=0):
        ob = bpy.data.objects.new(name, me)
        collection.objects.link(ob)
        ob.matrix_world = matrix
        ob["rl_effect"] = name
        ob.visible_shadow = kind == "mesh"
        mod = ob.modifiers.new("Effect", "NODES")
        mod.node_group = mesh_tree(places) if kind == "mesh" else sprite_tree() if kind == "sprite" else trail_tree()
        common = {"Frames": int(frames), "Loop": bool(loop), "Start (seconds)": float(start), "Offset": int(offset)}
        if kind == "mesh":
            set_inputs(mod, **common, Mesh=template)
        else:
            set_inputs(mod, **common, Material=mats[0] if mats else None)
            if kind == "trail":
                set_inputs(mod, **{"World Up": b["spec"]["type"].get("up") in ("world", "side")})
        for m in mats:                 # lets the material tab show what the effect uses
            if m.name not in me.materials:
                me.materials.append(m)
        return ob
    return add


def _template(imp, b, mats):
    """Hidden object with the particle's mesh and materials."""
    path = b["spec"]["type"]["mesh"]
    if path not in imp.doc["meshes"]:
        return None
    key = "fx", path, tuple(b["spec"].get("materials") or [])
    if key not in imp.cache:
        mark = "|".join(map(str, (path, *key[2])))
        for ob in imp.root.all_objects:          # made by an earlier run
            if ob.get("rl_particle") == mark:
                imp.cache[key] = ob
                return ob
        me = imp.mesh(path, None, None).copy()
        me["rl_path"] = path
        for i in range(len(me.materials)):
            me.materials[i] = mats[min(i, len(mats) - 1)] if mats else None
        ob = bpy.data.objects.new(me.name + " particle", me)
        if "fx parts" not in imp.cache:
            c = imp.cache["fx parts"] = imp._collection("Particle meshes", imp.root)
            c.hide_render = c.hide_viewport = True
        ob["rl_particle"] = mark
        imp.cache["fx parts"].objects.link(ob)
        imp.cache[key] = ob
    return imp.cache[key]
