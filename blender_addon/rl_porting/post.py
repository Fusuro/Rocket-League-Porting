"""The game's final image pass (bloom, tone curve, colour grading) as a compositor group."""
import bpy

from .shared import curve, settings

NAME = "RL Post Process"


def setup(scene, doc):
    from .nodes import Sockets, layout
    c = settings(doc)
    for g in [g for g in bpy.data.node_groups if g.get("rl_post")]:
        bpy.data.node_groups.remove(g)
    t = bpy.data.node_groups.new(NAME, "CompositorNodeTree")
    t["rl_post"] = 1
    t.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    s = Sockets(t)
    layer, out = t.nodes.new("CompositorNodeRLayers"), t.nodes.new("NodeGroupOutput")
    color = layer.outputs["Image"]
    if c["bloom"] > 0:
        luma = s.vmath("DOT_PRODUCT", color, (0.3, 0.59, 0.11))
        bright = s.scale(color, s.math("DIVIDE", s.math("MAXIMUM", s.math("SUBTRACT", luma, c["threshold"]), 0.0), s.math("MAXIMUM", luma, 1e-4)))
        total = None
        height = scene.render.resolution_y * scene.render.resolution_percentage / 100
        for w, size in zip(c["weights"], c["sizes"]):
            if w <= 0:
                continue
            blur = t.nodes.new("CompositorNodeBlur")
            t.links.new(bright, blur.inputs["Image"])
            px = c["kernel"] * size * height / 720.0
            blur.inputs["Size"].default_value = (px, px)
            part = s.scale(blur.outputs[0], w)
            total = part if total is None else s.vmath("ADD", total, part)
        if total is not None:
            tint = tuple((x / 255.0) ** 2.2 * c["bloom"] for x in c["tint"][:3])
            fade = s.math("MINIMUM", s.math("MULTIPLY", s.math("POWER", 2.0, s.math("MULTIPLY", luma, -3.0)), c["screen"]), 1.0)
            color = s.vmath("ADD", color, s.scale(s.vmath("MULTIPLY", total, tint), fade))
    color = s.vmath("MAXIMUM", color, (0.0,) * 3)
    gamma = 1 / 2.2
    if c["type"] == "Tonemapper_Off":
        g = s.vmath("POWER", color, (gamma,) * 3)
    else:
        x, y, z, scale = curve(c["scale"], c["range"])
        film = s.scale(s.vmath("DIVIDE", color, s.vmath("ADD", color, (x,) * 3)), y)
        if c["type"] == "Tonemapper_Customizable":
            low = s.vmath("POWER", s.scale(color, scale), (gamma,) * 3)
            p = s.split(color)
            step = s.combine(*(s.math("GREATER_THAN", q, z) for q in p))
            part = s.vmath("ADD", s.vmath("MULTIPLY", film, step), s.vmath("MULTIPLY", low, s.vmath("SUBTRACT", (1.0,) * 3, step)))
            toe = c["toe"]
            g = s.vmath("ADD", s.scale(part, 1 - toe), s.scale(film, toe))
        else:
            g = film
    one, zero = (1.0,) * 3, (0.0,) * 3
    g = s.vmath("MINIMUM", s.vmath("MAXIMUM", g, zero), one)
    # Colour grading, done by the game in a 16x16x16 lookup table.
    if any(c["shadows"]):
        g = s.vmath("MAXIMUM", s.vmath("SUBTRACT", g, tuple(c["shadows"])), zero)
    if any(abs(k - 1) > 1e-5 for k in c["highlights"]):
        g = s.vmath("MULTIPLY", g, tuple(1 / max(k, 1e-3) for k in c["highlights"]))
    if any(abs(k - 1) > 1e-5 for k in c["midtones"]):
        g = s.vmath("POWER", g, tuple(c["midtones"]))
    if c["desaturation"]:
        l = s.vmath("DOT_PRODUCT", g, (0.3, 0.59, 0.11))
        g = s.vmath("ADD", s.scale(g, 1 - c["desaturation"]), s.scale(s.combine(l, l, l), c["desaturation"]))
    if any(abs(k - 1) > 1e-5 for k in c["colorize"]):
        g = s.vmath("MULTIPLY", g, tuple(c["colorize"]))
    g = s.vmath("MINIMUM", s.vmath("MAXIMUM", g, zero), one)
    # Undo the display curve Blender applies afterwards (view transform 'Standard').
    p = s.split(g)
    lin = []
    for q in p:
        hi = s.math("POWER", s.math("DIVIDE", s.math("ADD", q, 0.055), 1.055), 2.4)
        f = s.math("GREATER_THAN", q, 0.04045)
        lin.append(s.math("ADD", s.math("MULTIPLY", hi, f), s.math("MULTIPLY", s.math("DIVIDE", q, 12.92), s.math("SUBTRACT", 1.0, f))))
    s.plug(s.combine(*lin), out.inputs[0])
    layout(t)
    scene.compositing_node_group = t
    scene.render.use_compositing = True
    if hasattr(scene.render, "compositor_device"):
        scene.render.compositor_device = "GPU"
    return []
