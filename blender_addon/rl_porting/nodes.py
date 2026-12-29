"""Turns exported shader graphs into Blender nodes.

Graphs are lists of scalar operations. Triples that go through the same
operations are merged into vector nodes, so the result stays readable.
All graph values are in Unreal space (left-handed, centimetres)."""
import bpy

from . import shared

GAME = (100.0, -100.0, 100.0)
VIEW = ("CAMERA", "CAMFWD", "RELPOS")
COMMUTATIVE = {"add", "mul", "min", "max"}
MATH = {
    "add": "ADD", "mul": "MULTIPLY", "div": "DIVIDE", "min": "MINIMUM", "max": "MAXIMUM", "pow": "POWER", "sqrt": "SQRT",
    "abs": "ABSOLUTE", "frac": "FRACT", "floor": "FLOOR", "ceil": "CEIL", "trunc": "TRUNC", "round": "ROUND", "sin": "SINE",
    "cos": "COSINE", "atan": "ARCTANGENT", "fmod": "MODULO", "lt": "LESS_THAN",
}
VECTOR = {
    "add": "ADD", "mul": "MULTIPLY", "div": "DIVIDE", "min": "MINIMUM", "max": "MAXIMUM", "abs": "ABSOLUTE", "pow": "POWER",
    "frac": "FRACTION", "floor": "FLOOR", "ceil": "CEIL", "sin": "SINE", "cos": "COSINE", "fmod": "MODULO",
}
# graph input -> (group input name, kind)
VECTOR_INPUTS = {
    "TEXCOORD5": "World Position", "TEXCOORD6": "Camera Vector", "TEXCOORD7": "Sky Vector", "COLOR0": "Vertex Color",
    "TEXCOORD4": "Fog Color", "TEAM0_A": "Team 0 Color", "TEAM1_A": "Team 1 Color", "TEAM0_B": "Team 0 Accent",
    "TEAM1_B": "Team 1 Accent", "TEXCOORD2": "Light Average", "TEXCOORD3": "Light Directional", "TEXCOORD0": "UV0", "TEXCOORD1": "UV2", "OBJECTPOS": "Object Position", "SCENE": None,
}


class Sockets:
    """Tiny helper around a node tree: values are python numbers/tuples or sockets."""

    def __init__(self, tree):
        self.tree, self.nodes, self.links = tree, tree.nodes, tree.links

    def plug(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        elif isinstance(value, (tuple, list)):
            n = len(socket.default_value)
            socket.default_value = (tuple(value) + (1.0,))[:n]
        elif hasattr(socket.default_value, "__len__"):
            socket.default_value = (value,) * 3 + ((1.0,) if len(socket.default_value) == 4 else ())
        else:
            socket.default_value = value

    def math(self, op, *args):
        n = self.nodes.new("ShaderNodeMath")
        n.operation = op
        for v, s in zip(args, n.inputs):
            self.plug(v, s)
        return n.outputs[0]

    def vmath(self, op, *args):
        n = self.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        for v, s in zip(args, n.inputs):
            self.plug(v, s)
        return n.outputs[1 if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else 0]

    def scale(self, v, f):
        n = self.nodes.new("ShaderNodeVectorMath")
        n.operation = "SCALE"
        self.plug(v, n.inputs[0])
        self.plug(f, n.inputs["Scale"])
        return n.outputs[0]

    def combine(self, x, y, z):
        n = self.nodes.new("ShaderNodeCombineXYZ")
        for v, s in zip((x, y, z), n.inputs):
            self.plug(v, s)
        return n.outputs[0]

    def split(self, v):
        n = self.nodes.new("ShaderNodeSeparateXYZ")
        self.plug(v, n.inputs[0])
        return n.outputs

    def mix(self, f, a, b):
        """a + (b - a) * f for vectors."""
        n = self.nodes.new("ShaderNodeMix")
        n.data_type, n.clamp_factor = "VECTOR", False
        self.plug(f, n.inputs[0]); self.plug(a, n.inputs[4]); self.plug(b, n.inputs[5])
        return n.outputs[1]

    def mixf(self, f, a, b):
        n = self.nodes.new("ShaderNodeMix")
        n.data_type, n.clamp_factor = "FLOAT", False
        self.plug(f, n.inputs[0]); self.plug(a, n.inputs[2]); self.plug(b, n.inputs[3])
        return n.outputs[0]

    def attribute(self, name):
        n = self.nodes.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs

    def transform(self, v, kind, source, target):
        n = self.nodes.new("ShaderNodeVectorTransform")
        n.vector_type, n.convert_from, n.convert_to = kind, source, target
        self.plug(v, n.inputs[0])
        return n.outputs[0]

    def group(self, tree, **values):
        n = self.nodes.new("ShaderNodeGroup")
        n.node_tree = tree
        n.width = 220
        for k, v in values.items():
            self.plug(v, n.inputs[k])
        return n


class Reads:
    """Stands in for a texture node whose result is put together from several reads."""

    def __init__(self, outputs):
        self.outputs = outputs


class GraphBuilder(Sockets):
    def __init__(self, tree, nodes, inputs, image, kind="surface"):
        """``inputs`` is the group-input node; ``image(key)`` -> (datablock, info)."""
        super().__init__(tree)
        self.kind, self.vectors = kind, {}
        self.g, self.inp, self.image = nodes, inputs, image
        self.s, self.v, self.lane, self.comp, self.tex = {}, {}, {}, {}, {}
        self.missing = set()

    # -- inputs ------------------------------------------------------------
    def _component(self, socket, c):
        k = socket.node.name, socket.identifier
        if k not in self.comp:
            self.comp[k] = self.split(socket)
        return self.comp[k][c]

    def _input(self, name, c):
        i = self.inp.outputs
        if name == "TEXCOORD0":
            return self._component(i["UV0" if c < 2 else "UV1"], c % 2)
        if name == "TEXCOORD1":
            return self._component(i["UV2" if c < 2 else "UV3"], c % 2)
        if name in ("TEXCOORD10", "TEXCOORD11"):
            if c == 3:
                return i["Binormal Sign"] if name == "TEXCOORD11" else 0.0
            return self._component(i[("Tangent", "Binormal", "Normal")[c]], 0 if name == "TEXCOORD10" else 2)
        if name == "TEXCOORD4" and c == 3:
            return i["Fog Factor"]
        if name == "COLOR0" and c == 3:
            return i["Vertex Alpha"]
        if name in ("PCOLOR", "PDYN"):              # carried by the particle geometry
            if name not in self.comp:
                a = self.nodes.new("ShaderNodeAttribute")
                a.attribute_name = "fx_color" if name == "PCOLOR" else "fx_dyn"
                self.comp[name] = [*self.split(a.outputs["Color"]), a.outputs["Alpha"]]
            return self.comp[name][c]
        if name[:3] in ("LTW", "WTL") and c < 3 and name[3:] in ("0", "1", "2"):
            return self._component(self._axis(name), c)
        if name == "OBJECTBOUNDS":
            return self._component(self._bounds(), c) if c < 3 else self._radius()
        if name in VIEW:
            return self._component(self._view(name), c)
        if name == "TIME":
            return i["Time"]
        if name == "DEPTH":
            return i["Depth"]
        if name == "SCENE":
            return 1e6
        if name == "SV_ISFRONTFACE0":
            return i["Front Face"]
        if VECTOR_INPUTS.get(name):
            return self._component(i[VECTOR_INPUTS[name]], c) if c < 3 else 1.0
        self.missing.add(name)
        return 0.0

    def _axis(self, name):
        """An axis of the object in game space (LTW), or of the world seen from the object (WTL)."""
        if name not in self.vectors:
            k, out = int(name[3]), name[0] == "L"
            sign = -1.0 if k == 1 else 1.0
            if self.kind == "mesh":                # one matrix per particle, stored by the geometry nodes
                a = [self.transform(self.attribute(f"fx_{x}")["Vector"], "VECTOR", "OBJECT", "WORLD") for x in "xyz"]
                if out:
                    v = a[k]
                else:
                    c = [self.vmath("CROSS_PRODUCT", a[(j + 1) % 3], a[(j + 2) % 3]) for j in range(3)]
                    det = self.vmath("DOT_PRODUCT", a[0], c[0])
                    v = self.scale(self.combine(*(self.split(x)[k] for x in c)), self.math("DIVIDE", 1.0, det))
            else:
                e = tuple(float(j == k) for j in range(3))
                v = self.transform(e, "VECTOR", "OBJECT" if out else "WORLD", "WORLD" if out else "OBJECT") if self.kind == "surface" else e
            self.vectors[name] = self.vmath("MULTIPLY", v, (sign, -sign, sign)) if not isinstance(v, tuple) else self.combine(*(x * s for x, s in zip(v, (sign, -sign, sign))))
        return self.vectors[name]

    def _view(self, name):
        """Camera position and direction, or the shaded point seen from the camera, in game space."""
        if name not in self.vectors:
            if name == "RELPOS":
                v = self.vmath("SUBTRACT", self.inp.outputs["World Position"], self._view("CAMERA"))
            elif name == "CAMERA":
                v = self.vmath("MULTIPLY", self.transform((0.0, 0.0, 0.0), "POINT", "CAMERA", "WORLD"), GAME)
            else:
                v = self.vmath("MULTIPLY", self.transform((0.0, 0.0, 1.0), "VECTOR", "CAMERA", "WORLD"), (1.0, -1.0, 1.0))
            self.vectors[name] = v
        return self.vectors[name]

    def _bounds(self):
        """Centre of the object's bounds in game space."""
        if "OBJECTBOUNDS" not in self.vectors:
            a = self.nodes.new("ShaderNodeAttribute")
            a.attribute_type, a.attribute_name = "OBJECT", "rl_bounds"
            self.vectors["OBJECTBOUNDS"] = self.vmath("MULTIPLY", self.transform(a.outputs["Vector"], "POINT", "OBJECT", "WORLD"), GAME)
        return self.vectors["OBJECTBOUNDS"]

    def _radius(self):
        a = self.nodes.new("ShaderNodeAttribute")
        a.attribute_type, a.attribute_name = "OBJECT", "rl_radius"
        return self.math("MULTIPLY", a.outputs["Fac"], 100.0)

    def _whole(self, name):
        """A three-component input as one socket, if there is one."""
        if name == "OBJECTBOUNDS":
            return self._bounds()
        if name in VIEW:
            return self._view(name)
        if name[:3] in ("LTW", "WTL") and name[3:] in ("0", "1", "2"):
            return self._axis(name)
        n = VECTOR_INPUTS.get(name)
        return self.inp.outputs[n] if n and name not in ("TEXCOORD0", "TEXCOORD1") else None

    # -- textures ----------------------------------------------------------
    def _texture(self, kind, key, coords):
        k = kind, key, coords
        if k in self.tex:
            return self.tex[k]
        img, info = self.image(key)
        if img is None:
            self.tex[k] = None
            return None
        if kind == "cube":
            n = self.nodes.new("ShaderNodeTexEnvironment")
            d = self.vec(coords[:3])
            d = tuple(a * b for a, b in zip(d, (1, -1, 1))) if isinstance(d, tuple) else self.vmath("MULTIPLY", d, (1, -1, 1))
            self.plug(d, n.inputs[0])
        else:
            n = self.nodes.new("ShaderNodeTexImage")
            mode = info.get("address") or ["wrap", "wrap"]
            uv = [self.scalar(coords[0]), self._flip(coords[1])]
            if mode[0] == mode[1]:
                n.extension = {"clamp": "EXTEND", "mirror": "MIRROR"}.get(mode[0], "REPEAT")
            else:
                for ax in (0, 1):
                    e = 0.5 / max(1, info.get("out_width" if ax == 0 else "out_height", 256))
                    if mode[ax] == "mirror":
                        uv[ax] = self.math("PINGPONG", uv[ax], 1.0)
                    if mode[ax] != "wrap":
                        uv[ax] = self.math("MINIMUM", self.math("MAXIMUM", uv[ax], e), 1 - e)
            if info.get("nearest"):
                n.interpolation = "Closest"
            at = self.combine(uv[0], uv[1], 0.0)
            if any(self._unbounded(c) for c in coords[:2]):
                # Cycles reads outside of the image, and crashes, when a coordinate is not finite or huge.
                at = self.vmath("MINIMUM", self.vmath("MAXIMUM", at, (-1e4,) * 3), (1e4,) * 3)
            if info.get("mips", 2) <= 1 and not info.get("nearest"):
                r = self.tex[k] = self._unmipped(n, img, at)
                return r
            self.plug(at, n.inputs[0])
        n.image = img
        n.label = info.get("name", "")
        self.tex[k] = n
        return n

    def _unbounded(self, i):
        """Whether a division or power goes into this value."""
        todo, seen = [i], set()
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            op, *args = self.g[i]
            if op in ("div", "pow", "exp2", "log2"):
                return True
            if op not in ("c", "in", "tex", "cube"):
                todo += args
        return False

    def _unmipped(self, first, img, at):
        """Bilinear reads of the full image. Tables without smaller versions would be
        smeared by the ones Eevee makes: only unfiltered reads leave those alone."""
        w, h = img.size
        p = self.vmath("MULTIPLY_ADD", at, (w, h, 0.0), (-0.5, -0.5, 0.0))
        f, base = self.split(self.vmath("FRACTION", p)), self.vmath("FLOOR", p)
        reads = []
        for y in (0.5, 1.5):
            for x in (0.5, 1.5):
                n = first if not reads else self.nodes.new("ShaderNodeTexImage")
                n.image, n.interpolation, n.extension, n.label = img, "Closest", first.extension, img.name
                self.plug(self.vmath("DIVIDE", self.vmath("ADD", base, (x, y, 0.0)), (w, h, 1.0)), n.inputs[0])
                reads.append(n.outputs)
        out = {}
        for name, mix in (("Color", self.mix), ("Alpha", self.mixf)):
            a, b, c, d = (r[name] for r in reads)
            out[name] = mix(f[1], mix(f[0], a, b), mix(f[0], c, d))
        return Reads(out)

    def _flip(self, i):
        """Unreal's V runs downwards, Blender's upwards."""
        v = self.scalar(i)
        return 1.0 - v if isinstance(v, float) else self.math("SUBTRACT", 1.0, v)

    # -- scalars -----------------------------------------------------------
    def scalar(self, i):
        if i in self.s:
            return self.s[i]
        if i in self.lane:
            sock, c = self.lane[i]
            r = self._component(sock, c)
        else:
            r = self._scalar(self.g[i])
        self.s[i] = r
        return r

    def _scalar(self, n):
        op = n[0]
        if op == "c":
            return float(n[1])
        if op == "in":
            return self._input(n[1], n[2])
        if op in ("tex", "cube"):
            t = self._texture(op, n[1], tuple(n[3:]))
            if t is None:
                return 0.0 if n[2] < 3 else 1.0
            return t.outputs["Alpha"] if n[2] == 3 and op == "tex" else self._component(t.outputs["Color"], n[2]) if n[2] < 3 else 1.0
        a = [self.scalar(j) for j in n[1:]]
        if op == "ge":
            return self.math("SUBTRACT", 1.0, self.math("LESS_THAN", *a))
        if op in ("eq", "ne"):
            r = self.math("COMPARE", a[0], a[1], 1e-6)
            return r if op == "eq" else self.math("SUBTRACT", 1.0, r)
        if op == "sel":
            return self.mixf(a[0], a[2], a[1])
        if op == "exp2":
            return self.math("POWER", 2.0, a[0])
        if op == "log2":
            return self.math("LOGARITHM", a[0], 2.0)
        return self.math(MATH[op], *a)

    # -- vectors -----------------------------------------------------------
    def vec(self, ids):
        ids = tuple(ids)
        if ids in self.v:
            return self.v[ids]
        r = self._vec(ids)
        self.v[ids] = r
        if isinstance(r, bpy.types.NodeSocket) and len(set(ids)) > 1:
            for c, i in enumerate(ids):
                if self.g[i][0] not in ("c", "in", "tex", "cube"):
                    self.lane.setdefault(i, (r, c))
        return r

    def _vec(self, ids):
        n = [self.g[i] for i in ids]
        ops = {x[0] for x in n}
        if ops == {"c"}:
            return tuple(float(x[1]) for x in n)
        if len(set(ids)) == 1:
            s = self.scalar(ids[0])
            return s if not isinstance(s, float) else (s,) * 3
        if len(ops) == 1:
            op = n[0][0]
            if op == "in" and len({x[1] for x in n}) == 1 and [x[2] for x in n] == [0, 1, 2]:
                whole = self._whole(n[0][1])
                if whole is not None:
                    return whole
            if op in ("tex", "cube") and len({(x[1], *x[3:]) for x in n}) == 1 and [x[2] for x in n] == [0, 1, 2]:
                t = self._texture(op, n[0][1], tuple(n[0][3:]))
                return t.outputs["Color"] if t else (0.0, 0.0, 0.0)
            if op in VECTOR or op in ("sqrt", "exp2"):
                args = self._align(op, n)
                a = [self.vec(x) for x in args]
                if op == "sqrt":
                    return self.vmath("POWER", a[0], (0.5,) * 3)
                if op == "exp2":
                    return self.vmath("POWER", (2.0,) * 3, a[0])
                if op == "mul" and len(set(args[1])) == 1:
                    return self.scale(a[0], self.scalar(args[1][0]))
                if op == "mul" and len(set(args[0])) == 1:
                    return self.scale(a[1], self.scalar(args[0][0]))
                return self.vmath(VECTOR[op], *a)
            if op == "sel" and len({x[1] for x in n}) == 1:
                return self.mix(self.scalar(n[0][1]), self.vec([x[3] for x in n]), self.vec([x[2] for x in n]))
        return self.combine(*(self.scalar(i) for i in ids))

    def _align(self, op, n):
        """Order the operands of commutative operations so lanes match."""
        rows = [list(x[1:]) for x in n]
        if op in COMMUTATIVE:
            for r in rows[1:]:
                keep = self._alike(rows[0][0], r[0]) + self._alike(rows[0][1], r[1])
                swap = self._alike(rows[0][0], r[1]) + self._alike(rows[0][1], r[0])
                if swap > keep:
                    r.reverse()
        return [tuple(r[k] for r in rows) for k in range(len(rows[0]))]

    def _alike(self, a, b):
        if a == b:
            return 3
        x, y = self.g[a], self.g[b]
        if x[0] != y[0]:
            return 0
        if x[0] in ("tex", "cube", "in"):
            return 3 if x[1] == y[1] and x[3:] == y[3:] else 1
        return 2


class VertexBuilder(GraphBuilder):
    """The movement a material's vertex shader gives its vertices, as a displacement."""

    def __init__(self, tree, nodes, time, kind):
        super().__init__(tree, nodes, None, None, kind)
        self.time = time

    def _make(self, name):
        s, kind, game = self, self.kind, lambda v: self.vmath("MULTIPLY", v, GAME)
        here = lambda: s.nodes.new("ShaderNodeNewGeometry").outputs
        def shift():                             # far layers have their origin somewhere else
            a = s.nodes.new("ShaderNodeAttribute")
            a.attribute_type, a.attribute_name = "OBJECT", "rl_place"
            return a.outputs["Vector"]
        place = lambda: s.transform(shift(), "POINT", "OBJECT", "WORLD") if kind == "surface" else s.nodes.new("ShaderNodeObjectInfo").outputs["Location"]
        if name == "POSITION0":
            if kind == "mesh":
                return game(s.attribute("fx_local")["Vector"])
            p = here()["Position"]
            p = p if kind == "trail" else s.transform(p, "POINT", "WORLD", "OBJECT")
            return game(s.vmath("SUBTRACT", p, shift()) if kind == "surface" else p)
        if name == "OBJECTPOS":
            return game(place())
        if name == "LTW3":
            return game(s.transform(s.attribute("fx_org")["Vector"], "POINT", "OBJECT", "WORLD") if kind == "mesh" else place())
        if name == "CAMERA":
            return game(s.transform((0.0, 0.0, 0.0), "POINT", "CAMERA", "WORLD"))
        if name in ("CAMRIGHT", "CAMUP"):
            return s.vmath("MULTIPLY", s.transform((1.0, 0.0, 0.0) if name == "CAMRIGHT" else (0.0, 1.0, 0.0), "VECTOR", "CAMERA", "WORLD"), (1.0, -1.0, 1.0))
        if name == "NORMAL0" and kind == "trail":
            return game(s.vmath("SUBTRACT", here()["Position"], s.transform(s.attribute("rl_tangent")["Vector"], "VECTOR", "OBJECT", "WORLD")))
        if name in ("NORMAL0", "TANGENT0"):
            v = s.attribute("rl_tangent")["Vector"] if name == "TANGENT0" else s.transform(here()["Normal"], "NORMAL", "WORLD", "OBJECT")
            return s.vmath("MULTIPLY_ADD", v, (0.5, -0.5, 0.5), (0.5, 0.5, 0.5))
        return None

    def _whole(self, name):
        if name[:3] in ("LTW", "WTL") and name[3:] in ("0", "1", "2"):
            return self._axis(name)
        if name == "OBJECTBOUNDS":
            return self._bounds()
        if name not in self.vectors:
            self.vectors[name] = self._make(name)
        return self.vectors[name]

    def _input(self, name, c):
        if name == "TIME":
            return self.time
        if name == "OBJECTBOUNDS":
            return self._component(self._bounds(), c) if c < 3 else self._radius()
        v = self._whole(name)
        if v is not None:
            if c < 3:
                return self._component(v, c)
            if name == "NORMAL0" and self.kind != "trail":
                return self.math("MULTIPLY_ADD", self.attribute("rl_tangent")["Alpha"], 0.5, 0.5)
            return 1.0
        rgba = {"PCOLOR": "fx_color", "PDYN": "fx_dyn", "COLOR1": "rl_color"}
        if self.kind == "trail":
            rgba = {"TEXCOORD1": "fx_color", "TEXCOORD2": "fx_dyn"}
        if name in rgba:
            if name not in self.comp:
                a = self.attribute(rgba[name])
                self.comp[name] = [*self.split(a["Color"]), a["Alpha"]]
            return self.comp[name][(2, 1, 0, 3)[c] if name == "COLOR1" else c]
        if name.startswith("TEXCOORD") and name[8:] in ("0", "1", "2", "3"):
            k = int(name[8:])
            if self.kind == "trail":
                if k:
                    return 0.0
                k, c = c // 2, c % 2
            if c < 2:
                u = self.comp.get(f"UV{k}") or self.comp.setdefault(f"UV{k}", self.split(self.attribute(f"UV{k}")["Vector"]))
                return self.math("SUBTRACT", 1.0, u[1]) if c else u[0]
        return 0.0


def displacement_group(name, mat, scene):
    """Node group that moves the vertices like the game does. Output: world-space offset."""
    v = mat["vertex"]
    t, _, o = new_tree(name, [], [("Displacement", "Vector")])
    s = Sockets(t)
    kind = "trail" if "BeamTrail" in v["factory"] else mat.get("kind", "surface")
    b = VertexBuilder(t, v["nodes"], s.group(scene).outputs["Time"], kind)
    p = b.vmath("MULTIPLY", b.vec(v["position"]), (0.01, -0.01, 0.01))
    b.plug(b.vmath("SUBTRACT", p, t.nodes.new("ShaderNodeNewGeometry").outputs["Position"]), o.inputs[0])
    layout(t)
    return t


# --------------------------------------------------------------------------
def shared_name(doc, base):
    """Items use the arena's helper group when one is in the file, else their own."""
    if not doc.get("kind") or base in bpy.data.node_groups:
        return base
    return base + " (items)"


def adopt(base):
    """Give the items that are already in the file the light and time of a new arena."""
    own, arena = bpy.data.node_groups.get(base + " (items)"), bpy.data.node_groups.get(base)
    if own and arena:
        own.user_remap(arena)
        bpy.data.node_groups.remove(own)


def new_tree(name, inputs, outputs):
    t = bpy.data.node_groups.new(name, "ShaderNodeTree")
    for n, kind, default in inputs:
        s = t.interface.new_socket(n, in_out="INPUT", socket_type=f"NodeSocket{kind}")
        if default is not None:
            s.default_value = default
    for n, kind in outputs:
        t.interface.new_socket(n, in_out="OUTPUT", socket_type=f"NodeSocket{kind}")
    i, o = t.nodes.new("NodeGroupInput"), t.nodes.new("NodeGroupOutput")
    return t, i, o


def to_unreal(s, v):
    return s.vmath("MULTIPLY", v, (1.0, -1.0, 1.0))


SURFACE_INPUTS = [
    ("UV0", "Vector", None), ("UV1", "Vector", None), ("UV2", "Vector", None), ("UV3", "Vector", None),
    ("Normal", "Vector", (0, 0, 1)), ("Tangent", "Vector", (1, 0, 0)), ("Binormal", "Vector", (0, 1, 0)), ("Binormal Sign", "Float", 1.0),
    ("Vertex Color", "Vector", (1, 1, 1)), ("Vertex Alpha", "Float", 1.0), ("World Position", "Vector", None),
    ("Camera Vector", "Vector", (0, 0, 1)), ("Sky Vector", "Vector", (0, 0, 1)), ("Object Position", "Vector", None),
    ("Depth", "Float", 1000.0), ("Front Face", "Float", 1.0), ("Fog Color", "Vector", None), ("Fog Factor", "Float", 1.0),
    ("Time", "Float", 0.0), ("Team 0 Color", "Vector", None), ("Team 1 Color", "Vector", None),
    ("Team 0 Accent", "Vector", None), ("Team 1 Accent", "Vector", None),
    ("Light Average", "Vector", None), ("Light Directional", "Vector", (1, 1, 1)),
]


def surface_group(posed=False):
    """Interpolated vertex data in the form the game's pixel shaders expect.

    ``posed`` meshes carry the normals their bones give them, see rig.bend."""
    name = "RL Posed Surface" if posed else "RL Surface"
    t = bpy.data.node_groups.get(name)
    if t:
        return t
    outs = [(n, k) for n, k, _ in SURFACE_INPUTS if n not in ("Fog Color", "Fog Factor", "Time") and not n.startswith(("Team", "Light"))]
    t, _, o = new_tree(name, [], outs)
    s = Sockets(t)
    for k in range(4):
        uv = t.nodes.new("ShaderNodeAttribute")
        uv.attribute_name = f"UV{k}"
        c = s.split(uv.outputs["Vector"])
        s.plug(s.combine(c[0], s.math("SUBTRACT", 1.0, c[1]), 0.0), o.inputs[f"UV{k}"])
    geo = t.nodes.new("ShaderNodeNewGeometry")
    # Blender turns normals towards the viewer on back faces, the game does not.
    n = to_unreal(s, s.scale(geo.outputs["Normal"], s.math("MULTIPLY_ADD", geo.outputs["Backfacing"], -2.0, 1.0)))
    a = t.nodes.new("ShaderNodeAttribute")
    a.attribute_name = "rl_tangent"
    vt = t.nodes.new("ShaderNodeVectorTransform")
    vt.vector_type, vt.convert_from, vt.convert_to = "VECTOR", "OBJECT", "WORLD"
    s.plug(a.outputs["Vector"], vt.inputs[0])
    if posed:
        bent = t.nodes.new("ShaderNodeAttribute")
        bent.attribute_name = "rl_normal"
        n = to_unreal(s, s.vmath("NORMALIZE", s.transform(bent.outputs["Vector"], "NORMAL", "OBJECT", "WORLD")))
    tan = to_unreal(s, s.vmath("NORMALIZE", vt.outputs[0]))
    mirror = t.nodes.new("ShaderNodeAttribute")
    mirror.attribute_type, mirror.attribute_name = "OBJECT", "rl_mirror"
    sign = s.math("MULTIPLY", a.outputs["Alpha"], s.math("SUBTRACT", 1.0, s.math("MULTIPLY", 2.0, mirror.outputs["Fac"])))
    bi = s.scale(s.vmath("CROSS_PRODUCT", n, tan), sign)
    s.plug(n, o.inputs["Normal"]); s.plug(tan, o.inputs["Tangent"]); s.plug(bi, o.inputs["Binormal"]); s.plug(sign, o.inputs["Binormal Sign"])
    col = t.nodes.new("ShaderNodeAttribute")
    col.attribute_name = "rl_color"
    s.plug(col.outputs["Color"], o.inputs["Vertex Color"]); s.plug(col.outputs["Alpha"], o.inputs["Vertex Alpha"])
    s.plug(s.vmath("MULTIPLY", geo.outputs["Position"], (100.0, -100.0, 100.0)), o.inputs["World Position"])
    v = to_unreal(s, geo.outputs["Incoming"])
    s.plug(s.combine(s.vmath("DOT_PRODUCT", v, tan), s.vmath("DOT_PRODUCT", v, bi), s.vmath("DOT_PRODUCT", v, n)), o.inputs["Camera Vector"])
    s.plug(s.combine(s.split(tan)[2], s.split(bi)[2], s.split(n)[2]), o.inputs["Sky Vector"])
    ob = t.nodes.new("ShaderNodeAttribute")          # nothing, except on far layers with their origin elsewhere
    ob.attribute_type, ob.attribute_name = "OBJECT", "rl_place"
    s.plug(s.vmath("MULTIPLY", s.transform(ob.outputs["Vector"], "POINT", "OBJECT", "WORLD"), (100.0, -100.0, 100.0)), o.inputs["Object Position"])
    cam = t.nodes.new("ShaderNodeCameraData")
    s.plug(s.math("MULTIPLY", cam.outputs["View Z Depth"], 100.0), o.inputs["Depth"])
    s.plug(s.math("SUBTRACT", 1.0, geo.outputs["Backfacing"]), o.inputs["Front Face"])
    return t


def scene_group(doc, start=0.0):
    """Values shared by every material: time and team colours. Edit here to recolour.
    Explosions and powers have a clock of their own that begins at ``start`` seconds."""
    name = f"RL Scene {doc['map']}" if doc.get("timeline") else shared_name(doc, "RL Scene")
    t = bpy.data.node_groups.get(name)
    if t:
        return t
    outs = [("Time", "Float")] + [(n, "Vector") for n in ("Team 0 Color", "Team 1 Color", "Team 0 Accent", "Team 1 Accent")]
    t, _, o = new_tree(name, [], outs)
    time = t.nodes.new("ShaderNodeValue")
    time.label = "Time (seconds)"
    d = time.outputs[0].driver_add("default_value").driver
    d.type = "SCRIPTED"
    for var, path in (("fps", "render.fps"), ("base", "render.fps_base")):
        v = d.variables.new()
        v.name, v.type = var, "SINGLE_PROP"
        v.targets[0].id_type, v.targets[0].id, v.targets[0].data_path = "SCENE", bpy.context.scene, path
    d.expression = f"frame / fps * base - {start:.5f}" if doc.get("timeline") else "frame / fps * base"
    t.links.new(time.outputs[0], o.inputs["Time"])
    for team, pal in enumerate(doc["team_colors"]):
        for label, c in (("Color", pal[0]), ("Accent", pal[1])):
            n = t.nodes.new("ShaderNodeRGB")
            n.label = f"Team {team} {label}"
            n.outputs[0].default_value = (*c[:3], 1.0)
            t.links.new(n.outputs[0], o.inputs[f"Team {team} {label}"])
    return t


BASIS = ((0.0, 0.816497, 0.57735), (-0.707107, -0.408248, 0.57735), (0.707107, -0.408248, 0.57735))


def directional_weights(s, normal, tan, bi, n):
    """saturate(N . basis)^2 for the three lightmap directions."""
    ts = s.combine(s.vmath("DOT_PRODUCT", normal, tan), s.vmath("DOT_PRODUCT", normal, bi), s.vmath("DOT_PRODUCT", normal, n))
    w = [s.math("MAXIMUM", s.vmath("DOT_PRODUCT", ts, b), 0.0) for b in BASIS]
    return s.combine(*(s.math("MULTIPLY", x, x) for x in w))


def lightmap_group():
    """Baked lighting exactly as the game's base pass evaluates it."""
    name = "RL Lightmap"
    t = bpy.data.node_groups.get(name)
    if t:
        return t
    t, i, o = new_tree(name, [
        ("Average", "Vector", None), ("Directional", "Vector", None), ("Shading Normal", "Vector", (0, 0, 1)), ("Normal", "Vector", (0, 0, 1)),
        ("Tangent", "Vector", (1, 0, 0)), ("Binormal", "Vector", (0, 1, 0))], [("Light", "Vector")])
    s = Sockets(t)
    w = directional_weights(s, *(i.outputs[k] for k in ("Shading Normal", "Tangent", "Binormal", "Normal")))
    s.plug(s.scale(i.outputs["Average"], s.vmath("DOT_PRODUCT", i.outputs["Directional"], w)), o.inputs["Light"])
    return t


def dynamic_light_group(doc):
    """Sky light and suns for objects without baked lighting."""
    name = shared_name(doc, "RL Dynamic Light")
    t = bpy.data.node_groups.get(name)
    if t:
        return t
    t, i, o = new_tree(name, [("Shading Normal", "Vector", (0, 0, 1))], [("Light", "Vector")])
    s = Sockets(t)
    n = i.outputs["Shading Normal"]
    total = (0.0, 0.0, 0.0)
    z = s.split(n)[2]
    up = s.math("MULTIPLY_ADD", z, 0.5, 0.5)
    dn = s.math("SUBTRACT", 1.0, up)
    first = True
    sky, suns = shared.dynamic_lights(doc)
    for upper, lower in sky:
        a = s.vmath("ADD", s.scale(upper, s.math("MULTIPLY", up, up)), s.scale(lower, s.math("MULTIPLY", dn, dn)))
        total, first = (a if first else s.vmath("ADD", total, a)), False
    for towards, color in suns:
        e = s.scale(color, s.math("MAXIMUM", s.vmath("DOT_PRODUCT", n, towards), 0.0))
        total, first = (e if first else s.vmath("ADD", total, e)), False
    s.plug(total, o.inputs["Light"])
    return t


def fog_group(doc):
    """Exponential height fog, per pixel, as in the game's fog shader."""
    name = "RL Fog"
    t = bpy.data.node_groups.get(name)
    if t:
        return t
    t, i, o = new_tree(name, [], [("Color", "Vector"), ("Factor", "Float")])
    s = Sockets(t)
    f = shared.fog(doc)
    if f is None:
        o.inputs["Factor"].default_value = 1.0
        return t
    geo, cam = t.nodes.new("ShaderNodeNewGeometry"), t.nodes.new("ShaderNodeCameraData")
    dist = s.math("MULTIPLY", cam.outputs["View Distance"], 100.0)
    pz = s.math("MULTIPLY", s.split(geo.outputs["Position"])[2], 100.0)
    ray = to_unreal(s, s.scale(geo.outputs["Incoming"], -1.0))
    dz = s.math("MULTIPLY", s.split(ray)[2], dist)
    camz = s.math("SUBTRACT", pz, dz)
    density, falloff = f["density"], f["falloff"]
    base = s.math("MULTIPLY", density, s.math("POWER", 2.0, s.math("MULTIPLY", -falloff, s.math("SUBTRACT", camz, f["height"]))))
    small = s.math("LESS_THAN", s.math("ABSOLUTE", dz), 0.01)
    h = s.math("MULTIPLY", s.mixf(small, dz, 0.01), falloff)
    line = s.math("DIVIDE", s.math("SUBTRACT", 1.0, s.math("POWER", 2.0, s.math("MULTIPLY", h, -1.0))), h)
    amount = s.math("MULTIPLY", s.math("MULTIPLY", s.math("MAXIMUM", s.math("SUBTRACT", dist, f["start"]), 0.0), base), line)
    fac = s.math("MINIMUM", s.math("POWER", 2.0, s.math("MULTIPLY", amount, -1.0)), 1.0)
    fac = s.math("MAXIMUM", fac, f["min_factor"])
    lerp = s.math("POWER", s.math("ABSOLUTE", s.math("MULTIPLY_ADD", s.vmath("DOT_PRODUCT", ray, f["sun"]), -0.499, 0.5)), f["power"])
    col = s.mix(lerp, f["away"], f["toward"])
    s.plug(s.scale(col, s.math("SUBTRACT", 1.0, fac)), o.inputs["Color"])
    s.plug(fac, o.inputs["Factor"])
    return t


MATERIAL_OUTPUTS = [("Emissive", "Vector"), ("Alpha", "Float"), ("Diffuse", "Vector"), ("Shading Normal", "Vector"),
                    ("Specular", "Vector"), ("Gloss", "Float"), ("Mask", "Float"), ("Behind", "Vector")]


def material_group(name, mat, image):
    """Node group holding the material's own shader graph."""
    t, i, o = new_tree(name, SURFACE_INPUTS, MATERIAL_OUTPUTS)
    b = GraphBuilder(t, mat["nodes"], i, image, mat.get("kind", "surface"))
    out = mat["outputs"]
    b.plug(b.vec(out["emissive"]), o.inputs["Emissive"])
    if "behind" in out:
        b.plug(b.vec(out["behind"]), o.inputs["Behind"])
    if "diffuse" in out:
        b.plug(b.vec(out["diffuse"]), o.inputs["Diffuse"])
        n = b.vec(out["normal"])
        b.plug(n if isinstance(n, tuple) else b.vmath("NORMALIZE", n), o.inputs["Shading Normal"])
        b.plug(b.vec(out["specular"][:3]), o.inputs["Specular"])
        b.plug(b.scalar(out["gloss"][0]), o.inputs["Gloss"])
    b.plug(b.scalar(out["alpha"][0]) if out.get("alpha") else 1.0, o.inputs["Alpha"])
    b.plug(b.scalar(out["mask"][0]) if out.get("mask") else 1.0, o.inputs["Mask"])
    layout(t)
    return t, sorted(b.missing)


def layout(tree, dx=230, dy=190):
    """Columns by distance from the output."""
    depth = {}
    into = {}
    for l in tree.links:
        into.setdefault(l.to_node.name, []).append(l.from_node.name)
    order, state = [], {}
    for root in tree.nodes:
        stack = [(root.name, 0)]
        while stack:
            n, k = stack.pop()
            if k == 0 and state.get(n):
                continue
            state[n] = 1
            kids = into.get(n, [])
            if k < len(kids):
                stack.append((n, k + 1))
                if not state.get(kids[k]):
                    stack.append((kids[k], 0))
            else:
                order.append(n)
    for n in reversed(order):
        depth.setdefault(n, 0)
        for c in into.get(n, []):
            depth[c] = max(depth.get(c, 0), depth[n] + 1)
    rows = {}
    for n in tree.nodes:
        if n.bl_idname == "NodeGroupInput":
            depth[n.name] = max(depth.values(), default=0) + 1
        d = depth.get(n.name, 0)
        n.location = (-d * dx, -rows.get(d, 0) * dy)
        rows[d] = rows.get(d, 0) + 1
        if n.bl_idname in ("ShaderNodeMath", "ShaderNodeVectorMath", "ShaderNodeSeparateXYZ", "ShaderNodeCombineXYZ", "ShaderNodeMix"):
            n.hide = True
