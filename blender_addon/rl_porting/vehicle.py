"""Vehicles, boosts, goal explosions and powers after the import: control rig, paths, boost along a movement."""
import json
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import cascade, particles, rig
from .motion import wheel_bones

WHEELS = {"FL": "Front Left", "FR": "Front Right", "BL": "Back Left", "BR": "Back Right"}
FLIP = np.array([1.0, -1.0, 1.0])
BODY, HANDLE, PATH = "Body Control", "Car", "RL Path"
A, D = math.radians, "DISTANCE"
# name: (default, lowest, highest, unit, description)
CAR = {
    "Steering": (0.0, A(-45), A(45), "ANGLE", "Angle of the front wheels"),
    **{f"Suspension {t}": (0.0, -0.1, 0.1, D, f"Height of the {t.lower()} wheel against the body") for t in WHEELS.values()},
    "Body Height": (0.0, -0.2, 0.3, D, "Lifts or lowers the body on its suspension"),
    "Body Pitch": (0.0, A(-20), A(20), "ANGLE", "Nose down or up"),
    "Body Lean": (0.0, A(-20), A(20), "ANGLE", "Tilt to one side"),
    "Wheel Spin": (0.0, -1e4, 1e4, "ANGLE", "Extra turn of all wheels"),
}
# How far flaps and wings are open. Below zero they simply follow the switch of the same name.
FLAPS = {"boost": ("Boost Flaps", "Boosting"), "supersonic": ("Supersonic Flaps", "Supersonic")}
SWITCH = {"boost": ("b", "Boosting"), "drive": ("d", "Driving"), "supersonic": ("s", "Supersonic")}
MOVE = {
    "Distance": (0.0, -1e6, 1e6, D, "Metres driven: moves along the path and turns the wheels"),
    "Speed": (23.0, 0.1, 200.0, "NONE", "Metres per second used by Update. 14.1 is the game's normal top speed, 23 the top speed with boost"),
    "Start Frame": (1.0, -1e5, 1e6, "NONE", "Frame in which the drive along the path begins"),
}


def prop(ob, name, value, low=None, high=None, unit="NONE", about=""):
    ob[name] = value
    ui = {"description": about, "default": value}
    if not isinstance(value, bool):
        ui.update(min=low, max=high, soft_min=low, soft_max=high)
        if unit != "NONE":
            ui["subtype"] = unit
    ob.id_properties_ui(name).update(**ui)


def driver(owner, path, index, expression, root, **names):
    f = owner.driver_add(path, index) if index is not None else owner.driver_add(path)
    d = f.driver
    d.type = "SCRIPTED"
    for var, key in names.items():
        v = d.variables.new()
        v.name, v.type = var, "SINGLE_PROP"
        v.targets[0].id, v.targets[0].data_path = root, f'["{key}"]'
    d.expression = expression
    return f


# -- building --------------------------------------------------------------------
def control(imp):
    """The object that moves the whole item: a rig for vehicles, an empty for the rest."""
    doc, name = imp.doc, imp.doc["map"]
    body = next((d for d in doc["objects"] if doc.get("car") and d.get("skinned") and d["category"] == "Body" and not d.get("attach")), None)
    if body:
        ob = _rig(imp, doc["meshes"][body["mesh"]], np.array(body["matrix"], float).reshape(4, 4), name)
    else:
        ob = bpy.data.objects.new(name, None)
        ob.empty_display_type, ob.empty_display_size = ("SINGLE_ARROW", 1.0) if imp.kind != "boost" else ("ARROWS", 0.4)
        imp.root.objects.link(ob)
    ob["rl_item"], ob["rl_kind"] = name, imp.kind
    if imp.kind in ("car", "boost", "ball"):
        prop(ob, "Boosting", imp.kind == "boost", about="Boost button held. Can be animated")
        prop(ob, "Driving", False, about="Shows what the boost looks like at normal speed while it is not used")
        prop(ob, "Supersonic", False, about="Faster than 22 m/s: trails, unfolded wings and whatever else the vehicle shows at that speed")
        prop(ob, "Boost Baked", False, about="Set by Update: the boost follows the real movement instead of a straight line")
        for k, v in MOVE.items():
            prop(ob, k, *v)
        prop(ob, "Path Length", 1.0, 0.0, 1e6, D, "Length of the path when it was last updated")
        c = ob.constraints.new("FOLLOW_PATH")
        c.name, c.use_fixed_location, c.use_curve_follow, c.forward_axis, c.up_axis = PATH, True, True, "FORWARD_X", "UP_Z"
        driver(ob, f'constraints["{PATH}"].offset_factor', None, "min(max(d / max(l, 0.001), 0.0), 1.0)", ob, d="Distance", l="Path Length")
    return ob


def _aim(direction):
    """Rotation whose Y axis points along ``direction``."""
    return np.array(Vector(direction).to_track_quat("Y", "Z").to_matrix())


def _rig(imp, src, place, name):
    car, skeleton = imp.doc["car"], src["skeleton"]
    arm = bpy.data.armatures.new(name + " rig")
    arm["rl_path"], arm.display_type = src["path"], "STICK"
    ob = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(ob)
    layer = bpy.context.view_layer
    before = layer.objects.active
    if before and before.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    layer.objects.active = ob
    rest = [place @ np.array(b["rest"], float).reshape(4, 4) for b in skeleton]
    index = {b["name"]: i for i, b in enumerate(skeleton)}
    looks = {k["bone"]: k["target"] for k in car.get("lookat", []) if k["bone"] in index and k["target"] in index}
    wheels = wheel_bones(skeleton, car)
    center = np.mean([w["center"] for w in car["wheels"].values()], 0) if car["wheels"] else np.zeros(3)
    bpy.ops.object.mode_set(mode="EDIT")
    made = []
    for i, b in enumerate(skeleton):
        m = rest[i].copy()
        m[:3, :3] /= np.linalg.norm(m[:3, :3], axis=0)
        if b["name"] in looks:                       # points at its partner, so tracking adds no twist
            to = rest[index[looks[b["name"]]]][:3, 3] - m[:3, 3]
            if np.linalg.norm(to) > 1e-4:
                m[:3, :3] = _aim(to)
            else:
                looks.pop(b["name"])
        e = arm.edit_bones.new(b["name"])
        e.length = 0.06
        e.matrix = Matrix(m)
        if b["parent"] >= 0:
            e.parent = made[b["parent"]]
        made.append(e)
    helpers = {}
    for t in set(looks.values()):                    # partners look at each other: aim at still copies
        e = helpers[t] = arm.edit_bones.new(t + " target")
        e.length, e.matrix, e.parent = 0.03, made[index[t]].matrix.copy(), made[index[t]].parent
        e.use_deform = False
    chassis = next((i for i, b in enumerate(skeleton) if b["name"].lower() == "chassis_jnt"), None)
    if chassis is not None:
        e = arm.edit_bones.new(BODY)
        e.length = 0.2
        e.matrix = Matrix.Translation(center)
        e.parent, e.use_deform = made[chassis].parent, False
        made[chassis].parent = e
    e = arm.edit_bones.new(HANDLE)
    e.length, e.use_deform = 0.3, False
    e.matrix = Matrix.Identity(4)
    for b in arm.edit_bones:
        if b.parent is None and b.name != HANDLE:
            b.parent = e
    helpers = {k: v.name for k, v in helpers.items()}
    bpy.ops.object.mode_set(mode="OBJECT")
    layer.objects.active = before
    bpy.context.scene.collection.objects.unlink(ob)
    imp.root.objects.link(ob)
    game = arm.collections.new("Game bones")
    for b in arm.bones:
        if b.name != HANDLE:
            game.assign(b)
    game.is_visible = False
    arm.collections.new("Control").assign(arm.bones[HANDLE])
    ob.pose.bones[HANDLE].custom_shape = _outline(imp, car)
    ob.pose.bones[HANDLE].use_custom_shape_bone_size = False
    for k, v in CAR.items():
        prop(ob, k, *v)
    for s, (k, switch) in FLAPS.items():
        if any(s in m["state"] for m in car.get("moves", ())):
            prop(ob, k, -1.0, -1.0, 1.0, "NONE", f"How far the parts that move while {switch.lower()} are open, 0 to 1. At -1 they follow the {switch} switch")
    prop(ob, "Supersonic", False, about="Faster than 22 m/s")
    _parts(imp, ob, skeleton, car, rest)
    _drive(ob, skeleton, car, wheels, chassis is not None, looks, helpers)
    return ob


def _parts(imp, ob, skeleton, car, rest):
    """Flaps, wings and body animations: actions that constraints play as far as a setting says."""
    index = {b["name"]: i for i, b in enumerate(skeleton)}
    place = rest[0] @ np.linalg.inv(np.array(skeleton[0]["rest"], float).reshape(4, 4))
    keep = ob.animation_data.action if ob.animation_data else None
    for m in car.get("moves", ()):
        if m["key"] not in imp.motion:
            continue
        a, act = imp.motion[m["key"]], bpy.data.actions.new(f"{ob.name} {m['state']}")
        act["rl_path"], act.use_fake_user = "motion", False
        t, names = np.arange(len(a)), [b for b in m["bones"] if b in index]
        ob.animation_data_create().action = act
        for j, b in enumerate(m["bones"]):
            if b not in index:
                continue
            own = np.tile(np.eye(4), (len(a), 1, 1))
            own[:, :3] = a[:, j]
            r = np.array(ob.data.bones[b].matrix_local)
            basis = np.linalg.inv(r) @ place @ own @ np.linalg.inv(place) @ r
            path = f'pose.bones["{bpy.utils.escape_identifier(b)}"].'
            ob.pose.bones[b].rotation_mode = "QUATERNION"
            rig.curves(act, ob, path + "location", t, basis[:, :3, 3], b)
            rig.curves(act, ob, path + "rotation_quaternion", t, rig.steady(rig.quaternions(basis[:, :3, :3])), b)
        slot = ob.animation_data.action_slot
        last = max(len(a) - 1, 1)
        amount, names_ = [], {}
        for s in m["state"].replace("&", "|").split("|"):
            if s in FLAPS:
                v = s[0]
                amount.append(f"({v}f if {v}f >= 0 else {v})")
                names_.update({f"{v}f": FLAPS[s][0], v: FLAPS[s][1]})
        x = "1" if not amount else f"{'min' if '&' in m['state'] else 'max'}({', '.join(amount)})" if len(amount) > 1 else amount[0]
        when = f"{x} * {m['start']}"
        if m["loop"]:
            when = f"({when}) if {x} < 1 else {m['start']} + fmod(frame * {m['fps'] / rig.fps():.6f}, {m['loop']})"
        for b in names:
            c = ob.pose.bones[b].constraints.new("ACTION")
            c.name = f"RL {m['state']}"
            c.action, c.use_eval_time, c.mix_mode = act, True, "AFTER_SPLIT"
            c.action_slot = slot
            c.frame_start, c.frame_end = 0, last
            driver(ob, f'pose.bones["{bpy.utils.escape_identifier(b)}"].constraints["{c.name}"].eval_time', None, f"({when}) / {last}", ob, **names_)
    if ob.animation_data:
        ob.animation_data.action = keep


def _outline(imp, car):
    """Arrow on the ground around the vehicle: something to click on."""
    c = [w["center"] for w in car["wheels"].values()] or [[0.6, 0.4, 0], [-0.6, -0.4, 0]]
    x0, x1 = min(p[0] for p in c) - 0.35, max(p[0] for p in c) + 0.35
    y = max(abs(p[1]) for p in c) + 0.2
    pts = [(x0, -y, 0), (x1, -y, 0), (x1 + 0.35, 0, 0), (x1, y, 0), (x0, y, 0)]
    me = bpy.data.meshes.new("Vehicle handle")
    me["rl_path"] = "handle"
    me.from_pydata(pts, [(i, (i + 1) % 5) for i in range(5)], [])
    ob = bpy.data.objects.new("Vehicle handle", me)
    c = imp._collection("Rig shapes", imp.root)
    c.objects.link(ob)
    c.hide_render = c.hide_viewport = True
    return ob


def _drive(ob, skeleton, car, wheels, chassis, looks, helpers):
    pose, bones = ob.pose.bones, ob.data.bones
    turn = lambda b: np.array(bones[b].matrix_local.to_3x3())

    def shift(b, expression, **names):               # along the world's Z, in the bone's own axes
        for i, f in enumerate(turn(b).T @ (0, 0, 1)):
            if abs(f) > 1e-4:
                driver(ob, f'pose.bones["{b}"].location', i, f"{f:.6f} * ({expression})", ob, **names)

    def spin(b, axis, expression, **names):
        p = pose[b]
        p.rotation_mode = "AXIS_ANGLE"
        p.rotation_axis_angle = (0.0, *(turn(b).T @ axis))
        driver(ob, f'pose.bones["{b}"].rotation_axis_angle', 0, expression, ob, **names)
    if chassis:
        p = f'pose.bones["{BODY}"].'
        pose[BODY].rotation_mode = "ZYX"
        driver(ob, p + "location", 2, "h", ob, h="Body Height")
        driver(ob, p + "rotation_euler", 0, "a", ob, a="Body Lean")
        driver(ob, p + "rotation_euler", 1, "a", ob, a="Body Pitch")
    for w, (up, pivot, disc) in wheels.items():
        shift(skeleton[disc if up is None else up]["name"], "s", s=f"Suspension {WHEELS[w]}")
        if pivot is not None:
            spin(skeleton[pivot]["name"], (0, 0, 1), f"a * {car.get('steer_scale', 1.0):.5f}", a="Steering")
        spin(skeleton[disc]["name"], (0, 1, 0), f"a + d / {max(car['wheels'][w]['radius'], 0.02):.5f}", a="Wheel Spin", d="Distance")
    for b, t in looks.items():
        c = pose[b].constraints.new("DAMPED_TRACK")
        c.target, c.subtarget, c.track_axis = ob, helpers[t], "TRACK_Y"


def attach(imp, ob, d, matrix):
    """Hang an imported object or effect on the item's control."""
    root, top = imp.control, ob
    while top.parent:
        if top.parent == root:
            return
        top = top.parent
    if d.get("state", "idle") != "idle":
        k = " and not k" if d.get("speed") else ""
        used = [s for s in SWITCH if s in d["state"]]
        names = {SWITCH[s][0]: SWITCH[s][1] for s in used}
        test = (" and " if "&" in d["state"] else " or ").join(names)
        if d["state"] == "drive":
            test, names["b"] = "d and not b", "Boosting"
        test = f"not (({test}){k})"
        if k:
            names["k"] = "Boost Baked"
        if "Boosting" in root:
            for path in ("hide_viewport", "hide_render"):
                driver(ob, path, None, test, root, **names)
        else:
            ob.hide_viewport = ob.hide_render = True          # stand-in cars of a power are parked
    body = root.type == "ARMATURE" and d.get("category") == "Body" and d.get("skinned") and not d.get("attach")
    top.parent = root
    if body:
        src = imp.doc["meshes"][d["mesh"]]
        rig.weights(ob, imp._arrays(src), src)
        m = ob.modifiers.new("Vehicle rig", "ARMATURE")
        m.object = root
    elif root.type == "ARMATURE" and d.get("attach") in root.data.bones:
        b = root.data.bones[d["attach"]]
        top.parent_type, top.parent_bone = "BONE", b.name
        top.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()


# -- imports of the same item ----------------------------------------------------
def roots(name=None):
    return [o for o in bpy.data.objects if "rl_item" in o and (name is None or o["rl_item"] == name)]


def remember(name):
    """Place, animation and settings of an item that is about to be replaced."""
    ob = next(iter(roots(name)), None)
    if ob is None:
        return None
    c, ad = ob.constraints.get(PATH), ob.animation_data
    act = ad.action if ad else None
    if act:
        act.use_fake_user = True
    return {"matrix": ob.matrix_basis.copy(), "parent": ob.parent, "inverse": ob.matrix_parent_inverse.copy(), "action": act, "path": c.target if c else None,
            "props": {k: ob[k] for k in (*CAR, *MOVE, "Boosting", "Driving", "Supersonic", "Boost Flaps", "Supersonic Flaps", "Path Length") if k in ob}, "baked": bool(ob.get("Boost Baked"))}


def finish(imp, keep):
    """Settings from before a repeated import, or a first path for a boost."""
    ob = imp.control
    if keep:
        ob.parent, ob.matrix_parent_inverse, ob.matrix_basis = keep["parent"], keep["inverse"], keep["matrix"]
        for k, v in keep["props"].items():
            if k in ob:
                ob[k] = v
        if keep["action"]:
            ad = ob.animation_data_create()
            ad.action = keep["action"]
            keep["action"].use_fake_user = False
            if ad.action_slot is None and len(keep["action"].slots):
                ad.action_slot = keep["action"].slots[0]
        c = ob.constraints.get(PATH)
        if c:
            c.target = keep["path"]
        if keep["baked"] and imp.o["effects"]:
            bake(ob, imp)
        return
    if imp.kind == "boost" and imp.o["effects"]:
        ob["Start Frame"] = float(bpy.context.scene.frame_start)
        new_path(ob)
        update(ob, imp)


# -- paths -------------------------------------------------------------------------
def new_path(root):
    """A curve that starts where the item stands."""
    name = root["rl_item"] + " path"
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.use_path, cu.resolution_u, cu.twist_mode = "3D", True, 24, "Z_UP"
    s = cu.splines.new("BEZIER")
    pts = [(0, 0, 0), (18, 7, 0), (36, -7, 0), (54, 0, 0)] if root["rl_kind"] == "car" else [(0, 0, 1), (15, 8, 2.5), (32, -5, 5), (48, 3, 2)]
    s.bezier_points.add(len(pts) - 1)
    for p, co in zip(s.bezier_points, pts):
        p.co, p.handle_left_type, p.handle_right_type = co, "AUTO", "AUTO"
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)          # outside the item, so a repeated import keeps it
    ob["rl_path_of"] = root["rl_item"]
    ob.show_in_front = True
    ob.matrix_world = root.matrix_basis.copy() if root.parent is None else root.matrix_world.copy()
    root.location, root.rotation_euler = (0, 0, 0), (0, 0, 0)
    root.constraints[PATH].target = ob
    return ob


def path_length(ob):
    """World length of the first spline, which is the one that is followed."""
    s = ob.data.splines[0]
    if s.type == "BEZIER":
        n = s.calc_length()
    else:
        dg = bpy.context.evaluated_depsgraph_get()
        e = ob.evaluated_get(dg)
        me = e.to_mesh()
        v = np.array([p.co for p in me.vertices]) if me else np.zeros((1, 3))
        n = float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum())
        e.to_mesh_clear()
    return max(n * sum(ob.matrix_world.to_scale()) / 3, 0.01)


def key(root, name, frames, values, constant=False):
    """Replace the animation of one setting."""
    ad = root.animation_data_create()
    act = ad.action or rig.action(root, root.name + " movement")
    fc = act.fcurve_ensure_for_datablock(root, f'["{name}"]')
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(frames))
    fc.keyframe_points.foreach_set("co", np.column_stack([frames, values]).astype(float).ravel())
    kind = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["CONSTANT" if constant else "LINEAR"].value
    fc.keyframe_points.foreach_set("interpolation", np.full(len(frames), kind, np.int32))
    fc.update()


def update(root, imp=None):
    """Drive along the path at the chosen speed and lay the boost along the movement."""
    c, k = root.constraints.get(PATH), rig.fps()
    if c and c.target:
        n, a = path_length(c.target), float(root["Start Frame"])
        b = a + n / max(root["Speed"], 0.1) * k
        root["Path Length"] = n
        key(root, "Distance", [a, b], [0.0, n])
        if root["Boosting"] or root.get("rl_auto_boost"):
            root["rl_auto_boost"] = True
            key(root, "Boosting", [a - 1, a, math.ceil(b)], [0, 1, 0], True)
            if "Boost Flaps" in root:                    # the game opens them in a quarter of a second and closes them in half of one
                key(root, "Boost Flaps", [a, a + 0.25 * k, max(b, a + 0.25 * k + 1), max(b, a + 0.25 * k + 1) + 0.5 * k], [0, 1, 1, 0])
    return bake(root, imp)


# -- boost along a movement ----------------------------------------------------------
def sample(root, bones, first, last):
    """World matrices of the root's bones (or of the root) and its boost switches at every frame."""
    sc = bpy.data.scenes.new("RL sampling")
    r = bpy.context.scene.render
    sc.render.fps, sc.render.fps_base = r.fps, r.fps_base
    todo, seen = [root], set()
    while todo:                                      # what the movement depends on
        o = todo.pop()
        if o is None or o in seen:
            continue
        seen.add(o)
        sc.collection.objects.link(o)
        todo += [o.parent, *(getattr(c, "target", None) for c in o.constraints)]
    out, on = {b: [] for b in bones}, []
    layer = sc.view_layers[0]
    try:
        for f in range(first, last + 1):
            sc.frame_set(f)
            e = root.evaluated_get(layer.depsgraph)
            w = e.matrix_world.copy()
            for b in bones:
                out[b].append(np.array(w @ e.pose.bones[b].matrix @ root.data.bones[b].matrix_local.inverted() if b else w))
            on.append((bool(e["Boosting"]), bool(e["Driving"]), bool(e.get("Supersonic"))))
    finally:
        bpy.data.scenes.remove(sc)
    return {b: np.array(m) for b, m in out.items()}, np.array(on)


def _between(m, t):
    """Matrix at a fractional sample."""
    i = min(max(int(t), 0), len(m) - 1)
    j, f = min(i + 1, len(m) - 1), min(max(t - i, 0.0), 1.0)
    if i == j or f < 1e-4:
        return m[i]
    x = m[i] + (m[j] - m[i]) * f
    size = np.linalg.norm(m[i][:3, :3], axis=0)
    q, r = np.linalg.qr(x[:3, :3])                   # keep it a rotation
    x[:3, :3] = q * np.sign(np.diag(r)) * size
    return x


def resume(root):
    """An importer for work on an item that is already in the file."""
    from .importer import Importer, imported_maps
    c = next((c for c in imported_maps() if c["rl_map"] == root["rl_item"]), None)
    path = os.path.normpath(bpy.path.abspath(c["rl_scene"])) if c else ""
    if not os.path.isfile(path):
        raise ValueError("The exported files of this item are no longer there")
    imp = Importer(path, json.loads(c["rl_options"]))
    imp.root, imp.control, imp.arena = c, root, True
    imp.baked_index, imp.vertex, imp.motion, imp.movers, imp.arms = {}, {}, {}, {}, {}
    for ob in c.all_objects:
        for s in ob.material_slots if ob.type == "MESH" else ():
            if s.material and s.material.get("rl_path"):
                imp.materials[s.material["rl_path"], None, ""] = s.material
    return imp


def unbake(root):
    name = root["rl_item"]
    dead = [o for o in bpy.data.objects if o.get("rl_baked") == name]
    data = {o.data for o in dead}
    bpy.data.batch_remove(dead)
    bpy.data.batch_remove([d for d in data if d.users == 0])
    for c in [c for c in bpy.data.collections if c.get("rl_baked") == name]:
        bpy.data.collections.remove(c)
    root["Boost Baked"] = False
    root.update_tag()


def bake(root, imp=None):
    """Simulate the boost along the item's real movement. Returns a message for the user."""
    imp = imp or resume(root)
    unbake(root)
    effects = [e for e in imp.doc["effects"] if e.get("speed")]
    if not effects:
        return "This item has no boost trail"
    sc, k = bpy.context.scene, rig.fps()
    first, last = sc.frame_start, max(sc.frame_end, sc.frame_start + 1)
    bones = {e.get("attach") if root.type == "ARMATURE" and e.get("attach") in root.data.bones else "" for e in effects}
    moves, on = sample(root, bones, first, last)
    if not on.any():
        return "Switch on or animate Boosting (or Driving) first"
    S = np.diag([0.01, -0.01, 0.01, 1.0])
    back = np.linalg.inv(S)
    length, folder, made = (last - first) / k, None, 0
    for n, e in enumerate(effects):
        flags = {"boost": on[:, 0], "drive": on[:, 1] & ~on[:, 0], "supersonic": on[:, 2]}
        flags = [v for s, v in flags.items() if s in e["state"]]
        active = np.all(flags, 0) if "&" in e["state"] else np.any(flags, 0)
        if not active.any():
            continue
        m = moves[e.get("attach") if e.get("attach") in bones else ""]
        base = np.array(e["matrix"], float)
        path = lambda t: base @ (back @ _between(m, t * k) @ S).T
        baked = cascade.simulate(imp.doc["systems"][e["system"]], length, path, e.get("params"), n + 1, stop=lambda t: bool(active[min(max(int(t * k + 1e-3), 0), len(active) - 1)]))
        for b in baked:
            if not len(b["f"]):
                continue
            if folder is None:
                folder = imp._collection("Boost along the movement", imp.root)
                folder["rl_baked"] = root["rl_item"]
            add = particles.build(imp, b, f"{e['name']} {b['name']}", folder, int(length * cascade.RATE), False, first / k)
            if add:
                add(Matrix.Identity(4))["rl_baked"] = root["rl_item"]
                made += 1
    root["Boost Baked"] = True
    root.update_tag()
    return f"Boost laid along {length:.1f} s of movement ({made} parts)"


def wheels_from_movement(root):
    """Turn the wheels by how far the vehicle was animated to move."""
    sc = bpy.context.scene
    key(root, "Distance", [sc.frame_start], [0.0])
    m = sample(root, {""}, sc.frame_start, sc.frame_end)[0][""]
    step = np.einsum("ij,ij->i", np.diff(m[:, :3, 3], axis=0), m[:-1, :3, 0])
    key(root, "Distance", np.arange(sc.frame_start, sc.frame_end + 1), np.concatenate([[0.0], np.cumsum(step)]))


# -- interface --------------------------------------------------------------------
def of(ob):
    """The item an object belongs to."""
    while ob is not None and "rl_item" not in ob:
        name = ob.get("rl_path_of") or ob.get("rl_baked")
        if name:
            return next(iter(roots(name)), None)
        ob = ob.parent
    return ob


class _Item:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return of(context.object) is not None

    def execute(self, context):
        try:
            self.report({"INFO"}, self.run(of(context.object)) or "Done")
        except (OSError, ValueError, KeyError) as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        return {"FINISHED"}


class RLP_OT_new_path(_Item, bpy.types.Operator):
    """Add a curve that this vehicle or boost follows"""
    bl_idname, bl_label = "rlp.new_path", "New Path"

    def run(self, root):
        root["Start Frame"] = float(bpy.context.scene.frame_start)
        new_path(root)
        if root["rl_kind"] == "car" and root.animation_data is None:
            root["Boosting"] = True
        return update(root)


class RLP_OT_update_boost(_Item, bpy.types.Operator):
    """Drive along the path at the chosen speed and lay the boost along the movement between the scene's first and last frame"""
    bl_idname, bl_label = "rlp.update_boost", "Update Boost"

    def run(self, root):
        return update(root)


class RLP_OT_loop_boost(_Item, bpy.types.Operator):
    """Go back to the boost that loops in a straight line behind the item"""
    bl_idname, bl_label = "rlp.loop_boost", "Use Looping Boost"

    def run(self, root):
        unbake(root)


class RLP_OT_wheels(_Item, bpy.types.Operator):
    """Turn the wheels to match how the vehicle was animated by hand"""
    bl_idname, bl_label = "rlp.wheels", "Turn Wheels from Movement"

    def run(self, root):
        c = root.constraints.get(PATH)
        if c and c.target:
            raise ValueError("On a path the wheels already turn by themselves")
        wheels_from_movement(root)
        return "Wheels follow the movement"


class RLP_OT_restart(_Item, bpy.types.Operator):
    """Let this explosion or power begin at the current frame"""
    bl_idname, bl_label = "rlp.restart", "Start at Current Frame"

    @classmethod
    def poll(cls, context):
        ob = of(context.object)
        return ob is not None and ob["rl_kind"] in ("explosion", "power")

    def run(self, root):
        from . import run_import
        imp = resume(root)
        run_import(imp.path, {**imp.o, "start": None})


class RLP_PT_item(bpy.types.Panel):
    bl_label = "Selected Item"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "RL Porting"

    @classmethod
    def poll(cls, context):
        return of(context.object) is not None

    def draw(self, context):
        root, col = of(context.object), self.layout.column()
        kind = root["rl_kind"]
        col.label(text=root["rl_item"], icon={"car": "AUTO", "boost": "FORCE_WIND"}.get(kind, "PARTICLES"))
        show = lambda c, k, **o: c.prop(root, f'["{k}"]', **o)
        if kind == "car":
            c = col.column(align=True)
            for k in CAR:
                show(c, k, slider=k != "Wheel Spin")
        if kind in ("explosion", "power"):
            col.operator("rlp.restart", icon="TIME")
            return
        r = col.row(align=True)
        show(r, "Boosting", toggle=True)
        show(r, "Driving", toggle=True)
        if kind == "car":
            show(r, "Supersonic", toggle=True)
            for k, _ in FLAPS.values():
                if k in root:
                    show(col, k, slider=True)
        box = col.box().column()
        con = root.constraints.get(PATH)
        if con:
            box.prop(con, "target", text="Path")
        show(box, "Speed")
        show(box, "Start Frame")
        show(box, "Distance")
        r = box.row(align=True)
        r.operator("rlp.new_path", icon="CURVE_BEZCURVE")
        r.operator("rlp.update_boost", icon="FILE_REFRESH")
        if root.get("Boost Baked"):
            box.operator("rlp.loop_boost", icon="LOOP_BACK")
        if kind == "car":
            box.operator("rlp.wheels", icon="DRIVER_DISTANCE")


CLASSES = (RLP_OT_new_path, RLP_OT_update_boost, RLP_OT_loop_boost, RLP_OT_wheels, RLP_OT_restart, RLP_PT_item)
