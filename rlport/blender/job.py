"""Runs inside Blender: imports an arena and writes the requested files.

    blender -b --factory-startup -P job.py -- job.json"""
import json
import math
import os
import shutil
import sys
import traceback

import bpy

job_path = sys.argv[sys.argv.index("--") + 1]
with open(job_path, encoding="utf-8") as f:
    job = json.load(f)
sys.path.insert(0, job["addon_dir"])
import rl_porting  # noqa: E402
from rl_porting import importer  # noqa: E402


def say(fraction, text):
    print(f"@RLP {fraction:.3f} {text}", flush=True)


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def camera(doc):
    from mathutils import Vector
    kind = doc.get("kind")
    eye, target, angle = (33, -46, 9), (-6, 10, 5), 90
    if kind == "car":
        eye, target, angle = (3.0, -2.4, 1.3), (0, 0, 0.32), 32
    elif kind == "ball":
        eye, target, angle = (4.4, -6.0, 3.0), (0, 0, 0.9), 32
    elif kind == "boost":
        eye, target, angle = (28, -52, 24), (24, 0, 2), 50
    elif kind:
        ob = [o for o in bpy.data.collections[doc["map"]].all_objects if o.type == "MESH" and "rl_effect" not in o and not o.hide_render]
        r = max([(o.matrix_world @ Vector(c)).length for o in ob for c in o.bound_box] or [16.0]) if kind == "power" else 18.0
        eye, target, angle = (0.4 * r, -2.4 * r, 0.7 * r), (0, 0, 0.3 * r), 45
    d = bpy.data.cameras.new("Item camera" if kind else "Arena camera")
    d.angle, d.clip_end, d.clip_start = math.radians(angle), rl_porting.importer.horizon(doc), 0.02 if kind else 0.1
    o = bpy.data.objects.new(d.name, d)
    bpy.context.scene.collection.objects.link(o)
    o.location = eye
    o.rotation_euler = (Vector(target) - o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = o


def export(kind, path):
    if kind == "glb":
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_yup=True, use_renderable=False, export_lights=True, export_extras=True)
    elif kind == "gltf":
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLTF_SEPARATE", export_texture_dir="textures", export_lights=True, export_extras=True)
    elif kind == "fbx":
        bpy.ops.export_scene.fbx(filepath=path, path_mode="COPY", embed_textures=True, use_tspace=False, object_types={"MESH", "LIGHT", "EMPTY"}, mesh_smooth_type="OFF")
    elif kind == "obj":
        bpy.ops.wm.obj_export(filepath=path, path_mode="COPY", export_materials=True, forward_axis="NEGATIVE_Z", up_axis="Y")


def direct():
    """Drop the vertex colour factor in front of base colours."""
    for m in bpy.data.materials:
        t = m.node_tree
        for n in [n for n in t.nodes if n.type == "MIX" and n.inputs[6].is_linked] if t else []:
            for k in list(n.outputs[2].links):
                t.links.new(n.inputs[6].links[0].from_socket, k.to_socket)


def one_uv(root, keep=False):
    """A first UV layer with the coordinates every face really uses: Cinema 4D and OBJ read no other."""
    import numpy as np
    done = set()
    for o in root.all_objects:
        if o.type != "MESH" or "rl_effect" in o or o.data.name in done or not o.data.uv_layers:
            continue
        me = o.data
        done.add(me.name)
        layer = ["UVFlat" if s.material and "rl_flat" in s.material else "UV0" for s in o.material_slots] or ["UV0"]
        old = {}
        slot, size = np.zeros(len(me.polygons), np.int32), np.zeros(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index", slot)
        me.polygons.foreach_get("loop_total", size)
        slot = np.repeat(np.minimum(slot, len(layer) - 1), size)
        uv = np.zeros((len(me.loops), 2), np.float32)
        for name in set(layer) & set(me.uv_layers.keys()):
            a = np.zeros(len(me.loops) * 2, np.float32)
            me.uv_layers[name].data.foreach_get("uv", a)
            pick = np.isin(slot, [i for i, n in enumerate(layer) if n == name])
            uv[pick] = a.reshape(-1, 2)[pick]
        while me.uv_layers:
            k = me.uv_layers[0]
            old[k.name] = np.zeros(len(me.loops) * 2, np.float32)
            k.data.foreach_get("uv", old[k.name])
            me.uv_layers.remove(k)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())
        for name, a in old.items() if keep else ():
            if name != "UVFlat":
                me.uv_layers.new(name=name).data.foreach_set("uv", a)
    for m in bpy.data.materials:
        t = m.node_tree
        for n in list(t.nodes) if t and "rl_simple" not in m and m.get("rl_path") else ():
            if n.type == "UVMAP" and keep:
                n.uv_map = "UVMap"
            elif n.type == "NORMAL_MAP" and "rl_flat" in m:          # it needs the other coordinates
                t.nodes.remove(n)


def always_there(root, first, last):
    """Objects shown for a time shrink to nothing instead of being hidden: hidden ones are left out of an Alembic file."""
    sc, seen = bpy.context.scene, {}
    curves = lambda o: [c for lay in o.animation_data.action.layers for st in lay.strips for bag in st.channelbags for c in bag.fcurves if c.data_path.startswith("hide_")] if o.animation_data and o.animation_data.action else []
    obs = [o for o in root.all_objects if curves(o)]
    for f in range(first, last + 1) if obs else ():
        sc.frame_set(f)
        for o in obs:
            seen.setdefault(o, []).append(not o.hide_viewport)
    for o, on in seen.items():
        for c in curves(o):
            c.mute = True
        o.hide_viewport = o.hide_render = False
        for i, v in enumerate(on):
            if not i or v != on[i - 1]:
                o.delta_scale = (1.0,) * 3 if v else (1e-5,) * 3
                o.keyframe_insert("delta_scale", frame=first + i)
        for lay in o.animation_data.action.layers:
            for bag in (b for st in lay.strips for b in st.channelbags):
                for k in (k for c in bag.fcurves if c.data_path == "delta_scale" for k in c.keyframe_points):
                    k.interpolation = "CONSTANT"


def cinema4d(script):
    """Still parts as FBX, everything that moves as Alembic, and a script that puts both together."""
    folder = os.path.dirname(script)
    base = os.path.join(folder, os.path.splitext(os.path.basename(script))[0])
    with open(job["scene"], encoding="utf-8") as f:
        doc = json.load(f)
    kind, looks, files, notes = doc.get("kind"), {}, {}, []
    moving = kind in ("boost", "explosion", "power")         # all of it is in the animated file
    quiet = {**job["options"], "captures": False, "post": False, "target": "C4D"}
    if not moving:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        imp = importer.Importer(job["scene"], {**quiet, "mode": "ORIGINAL", "plain": True})
        notes += imp.run()["warnings"]
        looks.update(imp.simple)
        one_uv(imp.root)
        direct()
        export("fbx", base + ".fbx")
        files["model"] = os.path.basename(base) + ".fbx"
    if doc.get("effects") or moving:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        imp = importer.Importer(job["scene"], {**quiet, "mode": "VISUAL", "start": 0.0})
        notes += imp.run()["warnings"]
        camera(doc)
        obs = importer.convert.exchange_data(imp.root, moving, True)
        one_uv(imp.root)
        sc = bpy.context.scene
        length = doc.get("timeline") or 4.0
        first, last = sc.frame_start, sc.frame_start + math.ceil(length * sc.render.fps)
        always_there(imp.root, first, last)
        sc.frame_set(first)      # drivers decide what is shown
        for o in sc.objects:
            o.select_set(False)
        obs = [o for o in obs if o.visible_get()]
        for o in obs:
            o.select_set(True)
        if obs:
            looks.update(imp.simple)
            bpy.ops.wm.alembic_export(filepath=base + ".abc", start=first, end=last, selected=True, flatten=True, uvs=True, normals=False, vcolors=True, face_sets=True,
                                      global_scale=100.0, export_hair=False, export_particles=False, evaluation_mode="RENDER", as_background_job=False)
            files.update(animation=os.path.basename(base) + ".abc", fps=sc.render.fps, frames=last - first)
    textures = os.path.join(folder, "textures")
    os.makedirs(textures, exist_ok=True)
    names = {}
    for d in looks.values():
        d.pop("folder", None)
        if d.pop("uv", "UV0") != "UV0":
            d["normal"] = None                      # its coordinates did not fit in the one UV set
        for slot in ("color", "glow", "normal"):
            if d[slot]:
                src = os.path.normpath(os.path.join(os.path.dirname(job["scene"]), d[slot]["file"]))
                if src not in names:
                    stem, ext = os.path.splitext(os.path.basename(src))
                    names[src] = stem + (f"_{len(names)}" if stem + ext in names.values() else "") + ext
                    shutil.copyfile(src, os.path.join(textures, names[src]))
                d[slot] = {**d[slot], "file": names[src]}
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"name": os.path.basename(base), **files, "materials": looks}, f, indent=1)
    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cinema4d.py"), script)
    return notes


def main():
    outs, total = job["outputs"], len(job["outputs"]) + 1
    native = [o for o in outs if o["kind"] in ("blend", "png")]
    cinema = [o for o in outs if o["kind"] == "c4d"]
    other = [o for o in outs if o not in native and o not in cinema]
    done, warnings = 0, []
    clear()
    if native:
        say(0.05, "Building the scene in Blender")
        r = rl_porting.run_import(job["scene"], job["options"])
        warnings += r["warnings"]
        with open(job["scene"], encoding="utf-8") as f:
            doc = json.load(f)
        bpy.context.view_layer.update()
        camera(doc)
        if doc.get("timeline"):
            sc = bpy.context.scene
            sc.frame_end = sc.frame_start + math.ceil(doc["timeline"] * sc.render.fps)
        sc = bpy.context.scene
        sc.render.engine = "BLENDER_EEVEE"
        sc.render.resolution_x, sc.render.resolution_y = job.get("size", [1920, 1080])
        sc.eevee.taa_render_samples = 64
        for p in sc.render.bl_rna.properties:       # Blender would write the full path of the file into pictures
            if p.identifier.startswith("use_stamp") and not p.is_readonly:
                setattr(sc.render, p.identifier, False)
        done += 1
        for o in native:
            say(done / total, f"Writing {os.path.basename(o['path'])}")
            if o["kind"] == "blend":
                for img in bpy.data.images:
                    if job["options"].get("pack") and img.source == "FILE" and img.has_data:
                        img.pack()
                for c in bpy.data.collections:
                    if "rl_scene" in c:          # keeps "update" working when the folder moves
                        try:
                            c["rl_scene"] = bpy.path.relpath(c["rl_scene"], start=os.path.dirname(o["path"]))
                        except ValueError:       # another drive
                            pass
                bpy.ops.wm.save_as_mainfile(filepath=o["path"], compress=True, relative_remap=True)
            else:
                if doc.get("kind") in ("boost", "explosion", "power"):
                    sc.frame_set({"boost": 40, "explosion": 24}.get(doc["kind"], int(sc.frame_end * 0.5)))
                sc.render.image_settings.file_format = "PNG"
                sc.render.filepath = o["path"]
                bpy.ops.render.render(write_still=True)
            done += 1
    if other:
        # These formats only understand plain image textures.
        say(done / total, "Preparing plain materials for exchange formats")
        if native:
            bpy.ops.wm.read_factory_settings(use_empty=True)
        opt = {**job["options"], "mode": "ORIGINAL", "captures": False, "post": False, "plain": True}
        warnings += rl_porting.run_import(job["scene"], opt)["warnings"]
        # FBX and OBJ need the image linked directly, so they go last.
        simple = False
        for o in sorted(other, key=lambda o: o["kind"] in ("fbx", "obj")):
            if o["kind"] in ("fbx", "obj") and not simple:
                direct()
                one_uv(bpy.context.scene.collection, True)
                simple = True
            say(done / total, f"Writing {os.path.basename(o['path'])}")
            export(o["kind"], o["path"])
            done += 1
    for o in cinema:
        say(done / total, "Preparing Cinema 4D files")
        warnings += cinema4d(o["path"])
    print("@RLPDONE " + json.dumps({"warnings": warnings}), flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.exit(3)
