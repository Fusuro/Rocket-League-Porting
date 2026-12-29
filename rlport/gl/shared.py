"""The scene maths file of the Blender add-on, loaded without Blender."""
import importlib.util
import os

from .. import paths

def addon(name):
    """A module of the add-on that does not need Blender."""
    s = importlib.util.spec_from_file_location("rlport_" + name, os.path.join(paths.ADDON_DIR, "rl_porting", name + ".py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_mod, cascade, motion = addon("shared"), addon("cascade"), addon("motion")
settings, curve, fog, dynamic_lights, sun_direction, blur_panorama = (
    _mod.settings, _mod.curve, _mod.fog, _mod.dynamic_lights, _mod.sun_direction, _mod.blur_panorama)
