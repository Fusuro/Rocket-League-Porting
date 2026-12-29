"""Hash-consed scalar expression graph with constant folding.

Nodes are tuples ``(op, *args)`` referenced by index. The graph is what gets
exported: the Blender importer turns it into shader nodes and the preview into
GLSL, so both evaluate the same maths the game does.
"""
from __future__ import annotations

import math

COMMUTATIVE = {"add", "mul", "min", "max", "eq", "ne"}


def _safe(fn):
    def run(*a):
        try:
            v = fn(*a)
        except (ValueError, ZeroDivisionError, OverflowError):
            return 0.0
        return v if math.isfinite(v) else 0.0
    return run


FOLD = {
    "add": lambda a, b: a + b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
    "min": min, "max": max, "pow": lambda a, b: max(a, 0.0) ** b, "sqrt": lambda a: math.sqrt(max(a, 0.0)),
    "exp2": lambda a: 2.0 ** a, "log2": lambda a: math.log2(a), "abs": abs,
    "frac": lambda a: a - math.floor(a), "floor": math.floor, "ceil": math.ceil, "trunc": math.trunc,
    "round": round, "sin": math.sin, "cos": math.cos, "atan": math.atan,
    "fmod": math.fmod,
    "lt": lambda a, b: float(a < b), "ge": lambda a, b: float(a >= b),
    "eq": lambda a, b: float(a == b), "ne": lambda a, b: float(a != b),
    "sel": lambda c, a, b: a if c else b,
}
FOLD = {k: _safe(v) for k, v in FOLD.items()}


class Graph:
    def __init__(self):
        self.nodes: list = []
        self._ids: dict = {}

    def _put(self, n: tuple) -> int:
        i = self._ids.get(n)
        if i is None:
            i = self._ids[n] = len(self.nodes)
            self.nodes.append(n)
        return i

    def const(self, v: float) -> int:
        v = float(v)
        return self._put(("c", 0.0 if v == 0 or v != v else v))

    def input(self, name: str, comp: int) -> int:
        if name == "TEXCOORD5" and comp == 3:        # world position carries the camera depth
            name, comp = "DEPTH", 0
        elif name == "TEXCOORD5":                    # passed relative to the camera
            name = "RELPOS"
        return self._put(("in", name, comp))

    def value(self, i: int):
        n = self.nodes[i]
        return n[1] if n[0] == "c" else None

    def op(self, name: str, *a: int) -> int:
        vals = [self.value(x) for x in a]
        if all(v is not None for v in vals) and name in FOLD:
            return self.const(FOLD[name](*vals))
        if name in COMMUTATIVE and a[0] > a[1]:
            a, vals = (a[1], a[0]), vals[::-1]
        if name == "add":
            if vals[0] == 0:
                return a[1]
            if vals[1] == 0:
                return a[0]
            x, y = sorted((self.nodes[i] for i in a), key=str)
            if x[0] == y[0] == "in" and (x[1], y[1]) == ("CAMERA", "RELPOS") and x[2] == y[2]:
                return self._put(("in", "TEXCOORD5", x[2]))              # the plain world position
        elif name == "mul":
            if 0 in vals:
                return self.const(0)
            if vals[0] == 1:
                return a[1]
            if vals[1] == 1:
                return a[0]
            # (x * c1) * c2 -> x * (c1 * c2)
            for i in (0, 1):
                n = self.nodes[a[1 - i]]
                if vals[i] is not None and n[0] == "mul":
                    for j in (1, 2):
                        c = self.value(n[j])
                        if c is not None:
                            return self.op("mul", n[3 - j], self.const(c * vals[i]))
        elif name == "div":
            if vals[1] == 1:
                return a[0]
            if vals[0] == 0:
                return a[0]
            if vals[1]:
                return self.op("mul", a[0], self.const(1.0 / vals[1]))
        elif name == "exp2":
            n = self.nodes[a[0]]              # exp2(log2(x) * y) -> pow(x, y)
            if n[0] == "mul":
                for i in (1, 2):
                    m = self.nodes[n[i]]
                    if m[0] == "log2":
                        return self.op("pow", m[1], n[3 - i])
            if n[0] == "log2":
                return n[1]
        elif name == "pow":
            if vals[1] == 1:
                return a[0]
            if vals[1] == 0:
                return self.const(1)
        elif name == "sel":
            if vals[0] is not None:
                return a[1] if vals[0] else a[2]
            if a[1] == a[2]:
                return a[1]
        elif name in ("min", "max") and a[0] == a[1]:
            return a[0]
        elif name == "abs" and self.nodes[a[0]][0] in ("abs", "sqrt", "frac"):
            return a[0]
        return self._put((name, *a))

    # convenience -----------------------------------------------------------
    def neg(self, a):
        return self.op("mul", a, self.const(-1))

    def sub(self, a, b):
        return self.op("add", a, self.neg(b))

    def sat(self, a):
        return self.op("min", self.op("max", a, self.const(0)), self.const(1))

    def dot(self, a, b):
        s = self.op("mul", a[0], b[0])
        for x, y in zip(a[1:], b[1:]):
            s = self.op("add", s, self.op("mul", x, y))
        return s

    def args(self, i: int) -> tuple:
        n = self.nodes[i]
        if n[0] in ("c", "in"):
            return ()
        if n[0] in ("tex", "cube"):
            return n[3:]
        return n[1:]

    def reachable(self, roots) -> list:
        seen, stack = set(), [r for r in roots if r is not None]
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                stack.extend(self.args(i))
        return sorted(seen)

    def compact(self, outputs: dict) -> tuple[list, dict]:
        """Drop unreachable nodes. Returns (nodes, outputs) with new indices."""
        flat = [i for v in outputs.values() for i in v]
        keep = self.reachable(flat)
        remap = {old: new for new, old in enumerate(keep)}
        nodes = []
        for i in keep:
            n = self.nodes[i]
            if n[0] in ("c", "in"):
                nodes.append(list(n))
            elif n[0] in ("tex", "cube"):
                nodes.append([n[0], n[1], n[2], *(remap[x] for x in n[3:])])
            else:
                nodes.append([n[0], *(remap[x] for x in n[1:])])
        return nodes, {k: [remap[i] for i in v] for k, v in outputs.items()}
