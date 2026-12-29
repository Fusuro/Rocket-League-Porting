"""Armatures, skinned meshes and keyframed movement."""
import math

import bpy
import numpy as np
from mathutils import Matrix

from .particles import G, quaternions


def action(owner, name):
    a = bpy.data.actions.new(name)
    a["rl_path"] = "motion"
    owner.animation_data_create().action = a
    return a


def curves(act, owner, path, frames, values, group="", interpolation="LINEAR", loop=False, extrapolate=False):
    """One F-curve per column of ``values``."""
    values = np.atleast_2d(np.asarray(values, float).T).T
    for i in range(values.shape[1]):
        fc = act.fcurve_ensure_for_datablock(owner, path, index=i, group_name=group) if group else act.fcurve_ensure_for_datablock(owner, path, index=i)
        n = len(frames)
        if np.ptp(values[:, i]) < 1e-7 and not extrapolate:
            fr, va, n = frames[:1], values[:1, i], 1
        else:
            fr, va = frames, values[:, i]
        fc.keyframe_points.add(n)
        fc.keyframe_points.foreach_set("co", np.column_stack([fr, va]).ravel())
        kind = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items[interpolation].value
        fc.keyframe_points.foreach_set("interpolation", np.full(n, kind, np.int32))
        fc.update()
        if extrapolate:
            fc.extrapolation = "LINEAR"
        elif loop and n > 1:
            fc.modifiers.new("CYCLES")


def fps():
    r = bpy.context.scene.render
    return r.fps / r.fps_base


def steady(q):
    """Quaternions without sign jumps."""
    s = np.sign((q[1:] * q[:-1]).sum(1))
    s[s == 0] = 1
    q = q.copy()
    q[1:] *= np.cumprod(s)[:, None]
    return q


def mover(name, d, arrays, collection, start=0.0):
    """Empty that moves like a level actor. Children use the inverse of its rest place."""
    e = bpy.data.objects.new(name.split(".")[-1] + " movement", None)
    e.empty_display_size = 0.5
    collection.objects.link(e)
    rest = np.array(d["rest"], float).reshape(4, 4)
    a, k = action(e, e.name), fps()
    if d["type"] == "spin":
        e.rotation_mode = "XYZ"
        e.location = rest[:3, 3]
        eu = np.array(d["euler"])
        curves(a, e, "rotation_euler", np.array([start * k, (start + 10) * k]), np.stack([eu, eu + 10 * np.array(d["rate"])]), extrapolate=True)
    else:
        m = arrays[d["key"]].reshape(-1, 3, 4)
        e.rotation_mode = "QUATERNION"
        t = (start + d.get("start", 0.0) + np.arange(len(m)) / max(len(m) - 1, 1) * d["length"]) * k
        curves(a, e, "location", t, m[:, :, 3], loop=d.get("loop"))
        size = np.maximum(np.linalg.norm(m[:, :, :3], axis=1), 1e-6)
        size[np.linalg.det(m[:, :, :3]) < 0, 0] *= -1.0
        curves(a, e, "rotation_quaternion", t, steady(quaternions(m[:, :, :3] / size[:, None])), loop=d.get("loop"))
        if np.ptp(size, axis=0).max() > 1e-4 or abs(size - 1.0).max() > 1e-4:
            curves(a, e, "scale", t, size, loop=d.get("loop"))
    return e, Matrix(np.linalg.inv(rest))


def armature(src, name):
    """Armature data with the game's skeleton. ``src`` is the mesh entry of the export."""
    arm = bpy.data.armatures.new(name)
    arm["rl_path"] = src["path"]
    ob = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(ob)
    active = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    rest = [np.array(b["rest"]).reshape(4, 4) for b in src["skeleton"]]
    made = []
    for b, r in zip(src["skeleton"], rest):
        kids = [np.linalg.norm(rest[i][:3, 3] - r[:3, 3]) for i, c in enumerate(src["skeleton"]) if c["parent"] == len(made)]
        eb = arm.edit_bones.new(b["name"])
        eb.length = min(max(min((x for x in kids if x > 1e-3), default=0.08), 0.02), 0.5)
        eb.matrix = Matrix(r)
        if b["parent"] >= 0:
            eb.parent = made[b["parent"]]
        made.append(eb)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.objects.active = active
    bpy.context.scene.collection.objects.unlink(ob)
    return ob


def weights(ob, a, src):
    """Vertex groups from the exported skin weights."""
    names = [b["name"] for b in src["skeleton"]]
    if ob.vertex_groups:
        return
    copies = range(0, len(ob.data.vertices), len(a["we"]))
    groups = {}
    for k in range(4):
        for v in np.flatnonzero(a["we"][:, k] > 0):
            groups.setdefault((int(a["bo"][v, k]), round(float(a["we"][v, k]), 4)), []).append(int(v))
    vg = [ob.vertex_groups.new(name=n) for n in names]
    for (b, w), v in groups.items():
        vg[b].add([i + c for c in copies for i in v], w, "ADD")


LEAN = 0.1


def lean(me, a):
    """Give a mesh two loose copies of its vertices, moved along the normal and along the tangent.

    Bones move the copies too, so the way from a vertex to its copies is the normal and the tangent
    as the game bends them. Blender would derive other normals from the bent surface."""
    n = len(a["co"])
    if len(me.vertices) == n:
        me.vertices.add(2 * n)
        me.vertices.foreach_set("co", np.concatenate([a["co"], a["co"] + LEAN * a["no"], a["co"] + LEAN * a["ta"][:, :3]]).astype(np.float32).ravel())
        me.update()


def bend(ob):
    """Read the copies made by ``lean`` after the armature has moved them, then drop them."""
    t = bpy.data.node_groups.get("RL Bent Normals")
    if t is None:
        t = bpy.data.node_groups.new("RL Bent Normals", "GeometryNodeTree")
        t.is_modifier = True
        t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        g, first = G(t), t.nodes.new("NodeGroupInput").outputs[0]
        n = g.math("DIVIDE", g.node("GeometryNodeAttributeDomainSize", (first,)).outputs["Point Count"], 3.0)
        here, at = g.node("GeometryNodeInputPosition").outputs[0], g.node("GeometryNodeInputIndex").outputs[0]

        def way(k):
            s = g.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
            g.l.new(first, s.inputs["Geometry"])
            g.l.new(here, next(i for i in s.inputs if i.enabled and i.name == "Value"))
            g.l.new(g.math("ADD", at, g.math("MULTIPLY", n, float(k))), s.inputs["Index"])
            return g.v("NORMALIZE", g.v("SUBTRACT", next(o for o in s.outputs if o.enabled), here))
        geo = g.store(first, "rl_normal", way(1))
        x = g.xyz(way(2))
        side = g.node("FunctionNodeSeparateColor", (g.attr("rl_tangent", "FLOAT_COLOR"),)).outputs["Alpha"]
        geo = g.store(geo, "rl_tangent", g.node("FunctionNodeCombineColor", (x[0], x[1], x[2], side)).outputs[0], "FLOAT_COLOR")
        cut = g.node("GeometryNodeDeleteGeometry", (geo, g.math("GREATER_THAN", at, g.math("SUBTRACT", n, 0.5))), domain="POINT")
        t.links.new(cut.outputs[0], t.nodes.new("NodeGroupOutput").inputs[0])
    ob.modifiers.new("Bent normals", "NODES").node_group = t


def pose_action(arm, src, skin, pose, start=0.0):
    """Keyframes from skinning matrices (frames, bones, 3, 4)."""
    rest = np.array([np.array(b["rest"]).reshape(4, 4) for b in src["skeleton"]])
    n, nb = skin.shape[:2]
    full = np.tile(np.eye(4), (n, nb, 1, 1))
    full[:, :, :3] = skin
    world = full @ rest[None]
    a, t = action(arm, arm.name), (start + pose["start"] + np.arange(n) / pose["fps"]) * fps()
    for i, b in enumerate(src["skeleton"]):
        p = b["parent"]
        local = world[:, i] if p < 0 else np.linalg.inv(world[:, p]) @ world[:, i]
        at_rest = rest[i] if p < 0 else np.linalg.inv(rest[p]) @ rest[i]
        basis = np.linalg.inv(at_rest) @ local
        if np.abs(basis - np.eye(4)).max() < 1e-5:
            continue
        pb = arm.pose.bones[b["name"]]
        pb.rotation_mode = "QUATERNION"
        path = f'pose.bones["{bpy.utils.escape_identifier(b["name"])}"].'
        curves(a, arm, path + "location", t, basis[:, :3, 3], b["name"], loop=pose["loop"])
        curves(a, arm, path + "rotation_quaternion", t, steady(quaternions(basis[:, :3, :3])), b["name"], loop=pose["loop"])
    return a


def show_between(ob, start, end):
    """Keep an object hidden outside a time span (seconds)."""
    a = ob.animation_data.action if ob.animation_data and ob.animation_data.action else action(ob, ob.name + " visibility")
    k = fps()
    t = np.array([-1.0, max(math.floor(start * k), 0), math.ceil(end * k)])
    for path in ("hide_render", "hide_viewport"):
        curves(a, ob, path, t, np.array([1.0, 0.0, 1.0]), interpolation="CONSTANT", extrapolate=False)
