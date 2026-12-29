"""Rocket League Porting: imports arenas exported by the desktop app."""
import json
import os

import bpy

from . import convert, importer, link, particles, vehicle

bl_info = {"name": "Rocket League Porting", "author": "Rocket League Porting", "version": (0, 3, 0), "blender": (5, 0, 0),
           "location": "3D View > Sidebar > RL Porting", "category": "Import-Export",
           "description": "Import arenas, vehicles, boosts, goal explosions and Rumble powers exported by the Rocket League Porting"}

MODES = [
    ("VISUAL", "Visual Reconstruction", "Game shaders, baked lighting, fog and final image pass. Closest to the game; not relightable"),
    ("OPTIMIZED", "Blender Optimized", "Game materials on Principled BSDF with the arena's lights converted to Blender lights"),
    ("ORIGINAL", "Original Assets", "Untouched meshes with plain texture setups, ready for FBX or glTF export"),
]


def run_import(path, options=None):
    """Import an export; also used by the live link and the command line."""
    imp = importer.Importer(path, options)
    result = imp.run()
    if imp.o["captures"] and imp.o["mode"] != "ORIGINAL":
        result["captures"] = importer.render_captures(imp.doc, imp.dir)
    rep = imp.doc.get("report", {})
    wm = bpy.context.window_manager
    if hasattr(wm, "rl_porting"):
        wm.rl_porting.status = (f"{imp.doc['map']}: {result['objects']} objects in {result['seconds']} s. "
                                f"{len(rep.get('approximated', []))} approximations, {len(rep.get('unrecovered', []))} kinds not recovered")
    for w in result["warnings"]:
        print("RL Porting:", w)
    far, cam = importer.horizon(imp.doc), bpy.context.scene.camera
    if cam and cam.type == "CAMERA" and not imp.doc.get("kind"):       # the sky must not be cut off
        cam.data.clip_end = max(cam.data.clip_end, far)
        cam.data.clip_start = max(cam.data.clip_start, far * importer.NEAR)
    for win in wm.windows:       # show the result as the game does
        for a in win.screen.areas:
            if a.type == "VIEW_3D":
                sp = a.spaces.active
                sp.clip_end = max(sp.clip_end, far)
                sp.clip_start = max(sp.clip_start, far * importer.NEAR)
                sp.shading.type = "RENDERED" if imp.o["mode"] == "VISUAL" else "MATERIAL"
                if hasattr(sp.shading, "use_compositor"):
                    sp.shading.use_compositor = "ALWAYS"
    return result


def prefs():
    return bpy.context.preferences.addons[__package__].preferences


KINDS = ("Vehicles", "Balls", "Boosts", "Goal Explosions", "Rumble Powers")


def maps_in(folder):
    folder = bpy.path.abspath(folder)
    if not os.path.isdir(folder):
        return []
    here = lambda *p: os.path.isfile(os.path.join(folder, *p, "scene.json"))
    names = sorted(os.listdir(folder))
    items = [f"{k}/{d}" for k in names if k in KINDS and os.path.isdir(os.path.join(folder, k)) for d in sorted(os.listdir(os.path.join(folder, k))) if here(k, d)]
    return [d for d in names if here(d)] + items


_items = []


def _map_items(self, context):
    global _items
    _items = [(m, m, "") for m in maps_in(prefs().folder)] or [("", "Nothing exported in this folder", "")]
    return _items


def _listen_changed(self, context):
    link.start(self.port) if self.listen else link.stop()


class Prefs(bpy.types.AddonPreferences):
    bl_idname = __package__
    folder: bpy.props.StringProperty(name="Exports folder", subtype="DIR_PATH", description="Folder where the desktop app writes its exports")
    listen: bpy.props.BoolProperty(name="Accept imports from the desktop app", default=True, update=_listen_changed)
    port: bpy.props.IntProperty(name="Port", default=link.PORT, min=1024, max=65535, update=_listen_changed)

    def draw(self, context):
        self.layout.prop(self, "folder")
        row = self.layout.row()
        row.prop(self, "listen")
        row.prop(self, "port")


class Settings(bpy.types.PropertyGroup):
    map: bpy.props.EnumProperty(name="Import", items=_map_items)
    mode: bpy.props.EnumProperty(name="Mode", items=MODES)
    hidden: bpy.props.BoolProperty(name="Hidden objects", description="Also import objects the game keeps hidden, such as collision surfaces")
    lights: bpy.props.BoolProperty(name="Lights", default=True)
    fog: bpy.props.BoolProperty(name="Fog", default=True)
    post: bpy.props.BoolProperty(name="Game colour grading", default=True, description="Bloom, tone curve and colour grading in the compositor")
    captures: bpy.props.BoolProperty(name="Render reflections", default=True, description="Render the reflection panorama the game captures at run time (a few seconds)")
    replace: bpy.props.BoolProperty(name="Replace earlier import", default=True)
    limit: bpy.props.BoolProperty(name="Only selected categories")
    categories: bpy.props.EnumProperty(name="Categories", options={"ENUM_FLAG"}, items=[(c, c, "", 1 << i) for i, c in enumerate((
        "Field", "Goals", "Boost Pads", "Stadium", "Crowd", "Signs and Adverts", "Foliage", "Props", "Background", "Skybox", "Lights and Glows"))])
    status: bpy.props.StringProperty()

    def options(self):
        o = {k: getattr(self, k) for k in ("mode", "hidden", "lights", "fog", "post", "captures", "replace")}
        o["categories"] = sorted(self.categories) if self.limit else []
        return o


class RLP_OT_import(bpy.types.Operator):
    """Import the selected arena, vehicle, boost, explosion or power"""
    bl_idname = "rlp.import_map"
    bl_label = "Import"
    bl_options = {"UNDO"}

    def execute(self, context):
        s = context.window_manager.rl_porting
        if not s.map:
            self.report({"ERROR"}, "Choose the exports folder first, then what to import")
            return {"CANCELLED"}
        try:
            r = run_import(os.path.join(bpy.path.abspath(prefs().folder), s.map, "scene.json"), s.options())
        except (OSError, ValueError, KeyError) as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.report({"WARNING"} if r["warnings"] else {"INFO"}, s.status)
        return {"FINISHED"}


class RLP_OT_update(bpy.types.Operator):
    """Import again from the same export with the same options, replacing the objects"""
    bl_idname = "rlp.update_map"
    bl_label = "Reimport"
    bl_options = {"UNDO"}
    name: bpy.props.StringProperty()

    def execute(self, context):
        c = next((c for c in importer.imported_maps() if c["rl_map"] == self.name), None)
        scene = os.path.normpath(bpy.path.abspath(c["rl_scene"])) if c else ""
        if not os.path.isfile(scene):
            self.report({"ERROR"}, "The exported files are no longer there")
            return {"CANCELLED"}
        run_import(scene, json.loads(c["rl_options"]))
        return {"FINISHED"}


class RLP_OT_remove(bpy.types.Operator):
    """Remove this arena from the file"""
    bl_idname = "rlp.remove_map"
    bl_label = "Remove"
    bl_options = {"UNDO"}
    name: bpy.props.StringProperty()

    def execute(self, context):
        importer.remove_map(self.name)
        for ob in [o for o in bpy.data.objects if o.get("rl_path_of") == self.name]:
            bpy.data.objects.remove(ob)
        return {"FINISHED"}


class RLP_PT_panel(bpy.types.Panel):
    bl_label = "Rocket League Porting"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "RL Porting"

    def draw(self, context):
        s, p, col = context.window_manager.rl_porting, prefs(), self.layout.column()
        col.prop(p, "folder", text="Exports")
        col.prop(s, "map")
        col.prop(s, "mode")
        c = col.column(align=True)
        for k in ("hidden", "lights", "fog", "post", "captures", "replace", "limit"):
            r = c.row()
            r.enabled = not (k in ("fog",) and s.mode != "VISUAL") and not (k in ("post", "captures") and s.mode == "ORIGINAL")
            r.prop(s, k)
        if s.limit:
            col.column(align=True).prop(s, "categories")
        col.operator("rlp.import_map", icon="IMPORT")
        for m in importer.imported_maps():
            r = col.row(align=True)
            r.label(text=m["rl_map"], icon="OUTLINER_COLLECTION")
            r.operator("rlp.update_map", text="", icon="FILE_REFRESH").name = m["rl_map"]
            r.operator("rlp.remove_map", text="", icon="X").name = m["rl_map"]
        if any(convert.MARK in m for m in bpy.data.materials):
            col.operator("rlp.octane", icon="MATERIAL")
        col.separator()
        col.label(text="Link Status: " + ("Linked" if link.running() else link.last_error or "off"), icon="LINKED" if link.running() else "UNLINKED")
        if s.status:
            for part in s.status.split(". "):
                col.label(text=part)


CLASSES = (Prefs, Settings, RLP_OT_import, RLP_OT_update, RLP_OT_remove, RLP_PT_panel, *vehicle.CLASSES, *convert.CLASSES)


def _late_start():
    try:
        p = prefs()
    except KeyError:
        return None
    if p.listen:
        link.start(p.port)
    return None


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.rl_porting = bpy.props.PointerProperty(type=Settings)
    if not bpy.app.background:
        bpy.app.timers.register(_late_start, first_interval=0.5)
        particles.start()


def unregister():
    link.stop()
    if not bpy.app.background:
        particles.stop()
    del bpy.types.WindowManager.rl_porting
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
