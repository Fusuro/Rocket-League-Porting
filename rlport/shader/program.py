"""Turn a cached material program plus instance parameters into output graphs."""
from __future__ import annotations

import re
import struct

from .dxbc import C, Translator, Unsupported, disassemble
from .graph import Graph

FOLD_OPS = {0: "add", 1: "sub", 2: "mul", 3: "div", 4: "dot"}


def bindings(blob: bytes, nv: int, ns: int, n2: int, nc: int) -> dict:
    """Locate the uniform bindings inside a shader's serialized parameters.

    Arrays are stored in a fixed order: scalar groups, vectors, 2D textures,
    cube textures. Each entry is an expression index and a 6-byte parameter."""
    best = None
    for p in range(0, len(blob) - 16, 1):
        got = _try(blob, p, nv, (ns + 3) // 4, n2, nc)
        if got and (best is None or got[0] > best[0]):
            best = got
    if best is None:
        return {"vectors": {}, "scalars": {}, "tex": {}}
    return best[1]


def _array(blob, p, limit, check):
    if p + 4 > len(blob):
        return None
    n = struct.unpack_from("<i", blob, p)[0]
    if not 0 <= n <= limit or p + 4 + 10 * n > len(blob):
        return None
    out, p = [], p + 4
    for _ in range(n):
        i, a, b, c = struct.unpack_from("<i3H", blob, p)
        if not 0 <= i < limit or not check(a, b, c):
            return None
        out.append((i, a, b, c))
        p += 10
    if len({x[0] for x in out}) != n:
        return None
    return out, p


def _try(blob, p, nv, ng, n2, nc):
    const = lambda base, size, buf: buf == 0 and size in (4, 8, 12, 16) and base % 16 == 0 and base >= 448
    res = lambda base, num, smp: num == 1 and base < 32 and smp < 16
    s = _array(blob, p, ng, const)
    if s is None:
        return None
    v = _array(blob, s[1], nv, const)
    if v is None:
        return None
    t = _array(blob, v[1], n2, res)
    if t is None:
        return None
    score = len(s[0]) + len(v[0]) + len(t[0])
    tex = {base: ("2d", i) for i, base, _, _ in t[0]}
    if nc:      # the cube array follows after a run of unrelated parameters
        for q in range(t[1], min(len(blob) - 4, t[1] + 1200), 2):
            c = _array(blob, q, nc, res)
            if c and c[0] and not any(b in tex for _, b, _, _ in c[0]):
                score += len(c[0])
                tex.update({base: ("cube", i) for i, base, _, _ in c[0]})
                break
    if score == 0:
        return None
    return score, {"vectors": {base // 16: i for i, base, _, _ in v[0]},
                   "scalars": {base // 16: i for i, base, _, _ in s[0]}, "tex": tex}


class Uniforms:
    """Evaluates uniform expressions into graph nodes for one instance."""

    def __init__(self, g: Graph, scalars: dict, vectors: dict, textures: dict, compiled: list, emitter: bool = False):
        self.g, self.s, self.v, self.t, self.compiled, self.emitter = g, scalars, vectors, textures, compiled, emitter

    def eval(self, e) -> list:
        g, t = self.g, e[0]
        k = lambda x: [g.const(v) for v in x]
        if t == "Constant":
            v = list(e[1])
            return k([v[0]] * 4 if e[2] in (1, 2, 4, 8, 15) and e[2] != 15 else v)
        if t == "VectorParameter" and self.emitter and e[1].lower() in ("meshemittervertexcolor", "meshemitterdynamicparameter"):
            return [g.input("PCOLOR" if e[1].lower().endswith("color") else "PDYN", c) for c in range(4)]
        if t == "VectorParameter":
            return k(self.v.get(e[1].lower(), e[2]))
        if t == "ScalarParameter":
            v = self.s.get(e[1].lower(), e[2])
            return [self._keys(v)] * 4 if isinstance(v, (list, tuple)) else k([v] * 4)
        if t in ("Time", "RealTime"):
            return [g.input("TIME", 0)] * 4
        if t == "Sine":
            f = "cos" if e[2] else "sin"
            return [g.op(f, x) for x in self.eval(e[1])]
        if t == "Periodic":
            return [g.op("frac", x) for x in self.eval(e[1])]
        if t == "AppendVector":
            a, b, n = self.eval(e[1]), self.eval(e[2]), e[3]
            return (a[:n] + b)[:4]
        if t == "FoldedMath":
            a, b, op = self.eval(e[1]), self.eval(e[2]), FOLD_OPS.get(e[3])
            if op == "sub":
                return [g.sub(x, y) for x, y in zip(a, b)]
            if op == "dot":
                return [g.dot(a, b)] * 4
            if op is None:
                raise Unsupported(f"folded maths {e[3]}")
            return [g.op(op, x, y) for x, y in zip(a, b)]
        if t == "Clamp":
            x, lo, hi = (self.eval(q) for q in e[1:4])
            return [g.op("min", g.op("max", a, b), c) for a, b, c in zip(x, lo, hi)]
        two = {"Min": "min", "Max": "max", "Fmod": "fmod"}
        if t in two:
            return [g.op(two[t], a, b) for a, b in zip(self.eval(e[1]), self.eval(e[2]))]
        one = {"Abs": "abs", "Ceil": "ceil", "Floor": "floor", "Frac": "frac", "SquareRoot": "sqrt"}
        if t in one:
            return [g.op(one[t], x) for x in self.eval(e[1])]
        raise Unsupported(f"uniform expression {t}")

    def _keys(self, keys):
        """A value the game changes while something plays: [[seconds, value], ...]."""
        g = self.g
        t, out = g.input("TIME", 0), g.const(keys[0][1])
        for (a, u), (b, v) in zip(keys, keys[1:]):
            if u != v:
                x = g.op("min", g.op("max", g.sub(t, g.const(a)), g.const(0.0)), g.const(max(b - a, 1e-3)))
                out = g.op("add", out, g.op("mul", x, g.const((v - u) / max(b - a, 1e-3))))
        return out

    def texture(self, e):
        """Return the texture key bound to a texture expression."""
        if e[0] == "TextureParameter" and e[1].lower() in self.t:
            return self.t[e[1].lower()]
        i = e[-1]
        if 0 <= i < len(self.compiled):
            return self.compiled[i]
        return None


# Engine-owned constants. The per-view block comes in two layouts, the second
# shifted by one register; the first material uniform sits at register 57 or 58.
TEAM_REGS = {36: "TEAM0_A", 37: "TEAM0_A", 38: "TEAM1_A", 39: "TEAM1_A",
             40: "TEAM0_B", 41: "TEAM0_B", 42: "TEAM1_B", 43: "TEAM1_B"}


def engine_constant(g: Graph, buf: int, reg: int, c: int, shift: int):
    if buf == 2:
        if reg == 3:
            return g.const((0, 0, 0, 1)[c])          # DiffuseOverrideParameter: no override
        if reg == 1:
            return g.const((1, 0, 0, -1e-6)[c])      # scene depth conversion: everything is far
        if reg == 4:
            return g.const((0, 0, 0, 1)[c])          # SpecularOverrideParameter: no override
    if buf == 1 and reg < 4 and c == 3:              # view-projection w row: camera depth
        return g.input("DEPTH", 0) if reg == 3 else g.const(0)
    if buf == 0:
        r = reg - shift
        if r == 26:
            return g.input("CAMERA", c) if c < 3 else g.const(0)
        if r == 56 and c < 3:
            return g.input("CAMFWD", c)              # last one before the material's own values
        if r == 27:
            return g.input("OBJECTPOS", c)
        if r == 28:
            return g.input("OBJECTBOUNDS", c)        # centre and radius of the object's bounds
        if reg == 8:
            return g.const(1)                        # two-sided sign
        if 45 <= r <= 47 and c < 3:
            return g.input(f"LTW{r - 45}", c)        # axes of the object
        if 48 <= r <= 50 and c < 3:
            return g.input(f"WTL{r - 48}", c)
        if r in TEAM_REGS:
            return g.input(TEAM_REGS[r], c)
    return None


def split_scene(g: Graph, root: int, comp: int, approx: set) -> tuple:
    """Rewrite ``root`` as ``own + behind * scene colour`` for one channel, so a
    renderer without screen reads can use a tinted transparency instead."""
    zero, one, memo = g.const(0), g.const(1), {}

    def walk(i):
        if i in memo:
            return memo[i]
        n = g.nodes[i]
        r = (i, zero)
        if n[0] == "in":
            if n[1] == "SCENE":
                if n[2] != comp:
                    approx.add("mixes colour channels of the background; that part is dropped")
                r = (zero, one if n[2] == comp else zero)
        elif n[0] not in ("c", "tex", "cube"):
            a = [walk(j) for j in n[1:]]
            if any(b != zero for _, b in a) or any(x != j for (x, _), j in zip(a, n[1:])):
                if n[0] == "add":
                    r = (g.op("add", a[0][0], a[1][0]), g.op("add", a[0][1], a[1][1]))
                elif n[0] == "mul" and zero in (a[0][1], a[1][1]):
                    r = (g.op("mul", a[0][0], a[1][0]), g.op("add", g.op("mul", a[0][1], a[1][0]), g.op("mul", a[0][0], a[1][1])))
                elif n[0] == "sel" and a[0][1] == zero:
                    r = (g.op("sel", a[0][0], a[1][0], a[2][0]), g.op("sel", a[0][0], a[1][1], a[2][1]))
                else:
                    if any(b != zero for _, b in a):
                        approx.add("uses the background colour in a way that cannot be separated; treated as black")
                    r = (g.op(n[0], *(x for x, _ in a)), zero)
        memo[i] = r
        return r
    return walk(root)


class _Inputs:
    """A graph with some shader inputs read differently: ``light(c)`` gives the light direction in
    tangent space, ``painted`` reads the vertex colour from the slot the camera direction usually has.
    Meshes hand on every second UV set with its axes exchanged; here z is U and w is V."""

    def __init__(self, g, painted=False, light=None, mesh=True):
        self._g, self._light, self._painted, self._mesh = g, light, painted, mesh

    def __getattr__(self, k):
        return getattr(self._g, k)

    def input(self, name, c):
        if name == "TEXCOORD4" and self._light:
            return self._light(c)
        if self._mesh and name in ("TEXCOORD0", "TEXCOORD1") and c > 1:
            c = 5 - c
        return self._g.input("COLOR0" if name == "TEXCOORD6" and self._painted else name, c)


def shine(g: Graph, prog, u: Uniforms, signed) -> tuple | None:
    """(glow, specular, exponent / 64) of a lit surface, from the variant drawn with one light.

    Lamps are written as a term that answers any light with the lamp's own colour.
    A light from straight behind leaves only that term and the plain glow."""
    code, params, painted = prog.lit
    bind = bindings(params, len(prog.vectors), len(prog.scalars), len(prog.textures), len(prog.cubes))
    if not bind["vectors"]:
        return None
    shift = 1 if min(bind["vectors"]) == 58 else 0
    asm = disassemble(code)
    m = re.search(r"dcl_constantbuffer CB0\[(\d+)\]", asm)
    ambient = int(m.group(1)) - 1 if m else -1
    color = 57 + shift + len(prog.vectors) + (len(prog.scalars) + 3) // 4 + 11
    if not re.search(rf"cb0\[{color}\]", asm, re.I):       # some materials keep six more registers before it
        color = ambient - 16
        if color < 57 or not re.search(rf"cb0\[{color}\]\.xyz", asm, re.I):
            return None

    def const(buf, reg, c):
        if buf == 0 and reg in bind["vectors"]:
            return u.eval(prog.vectors[bind["vectors"][reg]])[c]
        if buf == 0 and reg in bind["scalars"]:
            i = bind["scalars"][reg] * 4 + c
            return u.eval(prog.scalars[i])[0] if i < len(prog.scalars) else g.const(0)
        if buf == 0 and reg in (ambient, color):
            return g.const(1.0 if reg == color else 0.0)
        known = engine_constant(g, buf, reg, c, shift)
        return known if known is not None else g.const(0)

    def slot(n):
        kind, i = bind["tex"].get(n, (None, None))
        if kind is None:
            return "engine", None
        return kind, u.texture((prog.textures if kind == "2d" else prog.cubes)[i]) or "None"

    dark = Translator(_Inputs(g, painted, lambda c: g.const((0.0, 0.0, -1.0, 0.0)[c])), const, slot, signed).run(asm)
    first = len(g.nodes)
    Translator(_Inputs(g, painted, lambda c: g.input("LIGHT", c)), const, slot, signed).run(asm)
    power = None
    for n in g.nodes[first:]:                # the last power of something the light moves: (N.H) ^ exponent
        if n[0] == "pow" and any(g.nodes[i][:2] == ("in", "LIGHT") for i in g.reachable([n[1]])):
            power = n[2]
    zero = g.const(0)
    get = lambda r: [dark.get((r, c), zero) for c in "xyz"]
    return get(0), get(3) if power is not None else [zero] * 3, g.op("mul", power, g.const(1 / 64)) if power is not None else zero


def translate(prog, uniforms_args: dict, unlit: bool, signed=(), solid=False, lit=False) -> dict:
    """Return {'nodes','outputs','approx','unknown'} for one material instance.

    ``lit``: also take the shine and lamps of vehicles and items, see :func:`shine`."""
    g = Graph()
    u = Uniforms(g, **uniforms_args)
    bind = bindings(prog.params, len(prog.vectors), len(prog.scalars), len(prog.textures), len(prog.cubes))
    shift = 1 if bind["vectors"] and min(bind["vectors"]) == 58 else 0
    unknown: set = set()
    memo: dict = {}

    def const(buf, reg, c):
        if buf == 0 and reg in bind["vectors"]:
            i = bind["vectors"][reg]
            if ("v", i) not in memo:
                memo["v", i] = u.eval(prog.vectors[i])
            return memo["v", i][c]
        if buf == 0 and reg in bind["scalars"]:
            i = bind["scalars"][reg] * 4 + c
            if i >= len(prog.scalars):
                return g.const(0)
            if ("s", i) not in memo:
                memo["s", i] = u.eval(prog.scalars[i])[0]
            return memo["s", i]
        if buf == 0 and reg == ambient:      # AmbientColorAndSkyFactor: removed so o0 is emissive only
            return g.const(0)
        known = engine_constant(g, buf, reg, c, shift)
        if known is not None:
            return known
        unknown.add(f"cb{buf}[{reg}].{C[c]}")
        return g.input(f"CB{buf}_{reg}", c)

    def tex(slot):
        kind, i = bind["tex"].get(slot, (None, None))
        if kind is None:
            return "engine" if solid else "scene", None
        src = prog.textures if kind == "2d" else prog.cubes
        key = u.texture(src[i])
        return kind, key or "None"

    asm = disassemble(prog.code)
    m = re.search(r"dcl_constantbuffer CB0\[(\d+)\]", asm)
    last = int(m.group(1)) - 1 if m else -1
    ambient = last if not unlit and last not in bind["vectors"] and last not in bind["scalars"] else -1
    tr = Translator(_Inputs(g, prog.painted, mesh=not prog.particle), const, tex, signed)
    out = tr.run(asm)
    zero, one = g.const(0), g.const(1)
    get = lambda r, cs: [out.get((r, c), zero) for c in cs]
    outputs = {"emissive": get(0, "xyz"), "alpha": get(0, "w")}
    if not unlit:
        outputs["diffuse"] = get(4, "xyz")
        outputs["normal"] = [g.sub(g.op("mul", x, g.const(2)), one) for x in get(1, "xyz")]
        outputs["specular"], outputs["gloss"] = [zero, zero, zero, one], [zero]       # without its exponent the colour is of no use
        if lit and prog.lit:
            try:
                got = shine(g, prog, u, signed)
            except (Unsupported, struct.error):
                got = None
            if got:
                outputs["emissive"], outputs["specular"], outputs["gloss"] = got[0], [*got[1], one], [got[2]]
    reads = [g.reachable([i]) for i in outputs["emissive"]]
    if any(g.nodes[i][:2] == ("in", "SCENE") for r in reads for i in r):
        outputs["behind"] = []
        for c, i in enumerate(list(outputs["emissive"])):
            own, behind = split_scene(g, i, c, tr.approx)
            outputs["emissive"][c] = own
            outputs["behind"].append(behind)
    if tr.kill is not None:
        outputs["mask"] = [tr.kill]
    nodes, outs = g.compact(outputs)
    if prog.particle:                       # colour and dynamic parameter travel as texture coordinates
        flare = "LensFlare" in prog.factory             # here TEXCOORD2 holds distances over the screen and the visible share
        for n in nodes:
            if flare and n[0] == "in" and n[1] == "TEXCOORD2":
                n[:] = ["c", 1.0 if n[2] == 3 else 0.0]
            elif n[0] == "in" and n[1] in ("TEXCOORD1", "TEXCOORD2"):
                n[1] = {"TEXCOORD1": "PCOLOR", "TEXCOORD2": "PDYN"}[n[1]]
    used = {f"{n[1]}.{C[n[2]]}" for n in nodes if n[0] == "in"}
    return {"nodes": nodes, "outputs": outs, "approx": sorted(tr.approx), "unknown": sorted(x for x in unknown if x.replace("cb", "CB").replace("[", "_").replace("]", "") in used)}


def displacement(prog, uniforms_args: dict) -> dict | None:
    """The world position a material gives its vertices.

    The vertex shader runs with an identity view projection, so what it writes as
    screen position is the moved point in game space."""
    code, params, vectors, scalars, factory = prog.vertex
    ribbon = "BeamTrail" in factory
    asm = disassemble(code)
    bind = bindings(params, len(vectors), len(scalars), 0, 0)
    size = len(vectors) + (len(scalars) + 3) // 4
    bound = {*bind["vectors"], *bind["scalars"]}

    def run(free):
        g = Graph()
        u = Uniforms(g, **uniforms_args)
        memo = {}

        def const(buf, reg, c):
            if buf == 0 and reg in bind["vectors"]:
                i = bind["vectors"][reg]
                if i not in memo:
                    memo[i] = u.eval(vectors[i])
                return memo[i][c]
            if buf == 0 and reg in bind["scalars"]:
                i = bind["scalars"][reg] * 4 + c
                return u.eval(scalars[i])[0] if i < len(scalars) else g.const(0)
            if buf == 1 and reg < 4:
                return g.const(float(reg == c))                     # view projection
            if buf == 1 and reg == 4:
                return g.input("CAMERA", c) if c < 3 else g.const(1)
            if buf == 1 and reg == 5:
                return g.const(0)                                   # translation that keeps numbers small
            if buf == 0 and ribbon and reg < 4:
                return g.const(float(reg == c))                     # corners come in world space
            if buf == 0 and factory == "FLocalVertexFactory" and reg < 4:
                return g.input(f"LTW{reg}", c) if c < 3 else g.const(float(reg == 3))
            if buf == 0 and free is not None:
                if reg == free:
                    return g.const(0)                               # offset that belongs to the screen
                if ribbon and free < reg <= free + 4:               # the last one tells how the sheet is turned
                    return g.input(("CAMERA", "CAMRIGHT", "CAMUP")[reg - free - 1], c) if reg < free + 4 and c < 3 else g.const(0)
                if reg in turns and c < 3:                          # the way up of the object
                    up = [g.input("LTW2", j) for j in range(3)]
                    far = g.op("add", g.op("add", g.op("mul", up[0], up[0]), g.op("mul", up[1], up[1])), g.op("mul", up[2], up[2]))
                    return g.op("div", up[c], g.op("sqrt", g.op("max", far, g.const(1e-8))))
                shift = min(max(free - 59 - size, 0), 1)
                known = {26: "CAMERA", 27: "OBJECTPOS", 28: "OBJECTBOUNDS"}.get(reg - shift)
                if known is None and 28 < reg < 32 and c < 3:        # a few materials push these further back
                    known = "OBJECTBOUNDS"
                if known:
                    return g.input(known, c) if c < 3 or reg - shift == 28 else g.const(1)
            return g.input(f"CB{buf}_{reg}", c)

        def tex(slot):
            raise Unsupported("texture read in the vertex shader")

        tr = Translator(g, const, tex)
        out = tr.run(asm)
        at = tr.outputs.get(("SV_POSITION", 0))
        if at is None:
            raise Unsupported("vertex shader without a position")
        return g, [out.get((at, c), g.const(0)) for c in "xyz"]

    turns = set()
    g, root = run(None)
    regs = {int(g.nodes[i][1][4:]) for i in g.reachable(root) if g.nodes[i][0] == "in" and g.nodes[i][1].startswith("CB0_")}
    if factory == "FLocalVertexFactory":
        # A centre is added or subtracted, a direction is multiplied by a position. Their places in
        # the constants vary from one shader to another, so the use tells them apart.
        for i in g.reachable(root):
            n = g.nodes[i]
            if n[0] == "mul":
                for a, b in (n[1:], n[:0:-1]):
                    if g.nodes[a][0] == "in" and g.nodes[a][1] in ("CB0_28", "CB0_29", "CB0_30", "CB0_31") and g.nodes[b][0] != "c":
                        turns.add(int(g.nodes[a][1][4:]))
    # The material's values sit behind the engine's. What follows them is the same in every shader.
    g, root = run(min((r for r in regs if r >= 57 and r not in bound and r > max(bound, default=0)), default=59 + size))
    nodes, outs = g.compact({"position": root})
    unknown = {n[1] for n in nodes if n[0] == "in" and n[1].startswith("CB")}
    return {"nodes": nodes, "position": outs["position"], "factory": factory, "unknown": sorted(unknown)}
