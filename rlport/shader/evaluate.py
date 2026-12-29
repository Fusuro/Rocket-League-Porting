"""Vectorised numpy evaluation of an exported material graph.

Used for tests and to derive simple tints for plain Principled materials."""
from __future__ import annotations

import numpy as np


def evaluate(nodes: list, outputs: dict, inputs, sample) -> dict:
    """``inputs(name, comp)`` returns arrays; ``sample(kind, key, coords)`` RGBA."""
    vals: list = [None] * len(nodes)
    cache: dict = {}
    with np.errstate(all="ignore"):
        for i, n in enumerate(nodes):
            op = n[0]
            if op == "c":
                v = np.float32(n[1])
            elif op == "in":
                v = inputs(n[1], n[2])
            elif op in ("tex", "cube"):
                k = (op, n[1], *n[3:])
                if k not in cache:
                    cache[k] = sample(op, n[1], [vals[j] for j in n[3:]])
                v = cache[k][..., n[2]]
            else:
                a = [vals[j] for j in n[1:]]
                v = _OPS[op](*a)
            vals[i] = np.nan_to_num(np.asarray(v, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return {k: [vals[i] for i in v] for k, v in outputs.items()}


_OPS = {
    "add": lambda a, b: a + b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
    "min": np.minimum, "max": np.maximum, "pow": lambda a, b: np.maximum(a, 0) ** b,
    "sqrt": lambda a: np.sqrt(np.maximum(a, 0)), "exp2": np.exp2, "log2": lambda a: np.log2(np.maximum(a, 1e-20)),
    "abs": np.abs, "frac": lambda a: a - np.floor(a), "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc,
    "round": np.round, "sin": np.sin, "cos": np.cos, "fmod": np.fmod, "atan": np.arctan,
    "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
    "sel": lambda c, a, b: np.where(c != 0, a, b),
}


def covers(nodes: list, alpha) -> bool:
    """Whether a see-through material hides everything behind it at any distance."""
    todo, seen = list(alpha or ()), set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        op, *args = nodes[i]
        if op in ("tex", "cube") or op == "in" and args[0] != "DEPTH":
            return False
        if op not in ("c", "in"):
            todo += args
    depth = np.geomspace(1, 2e5, 64, dtype=np.float32)
    zero = np.zeros(4, np.float32)
    return bool(alpha) and float(np.min(evaluate(nodes, {"a": alpha[:1]}, lambda n, c: depth if n == "DEPTH" else np.float32(0), lambda *_: zero)["a"][0])) > 0.999


def neutral_inputs(team0, team1, u=0.5, v=0.5):
    """Surface facing the viewer at the arena centre."""
    def get(name, c):
        table = {
            "TEXCOORD10": (1, 0, 0, 0), "TEXCOORD11": (0, 0, 1, 1), "COLOR0": (1, 1, 1, 1), "TEXCOORD6": (0, 0, 1, 1),
            "TEXCOORD5": (0, 0, 0, 1), "TEXCOORD4": (0, 0, 0, 1), "TEXCOORD0": (u, v, u, v), "SV_ISFRONTFACE0": (1, 1, 1, 1),
            "TEAM0_A": (*team0[0][:3], 1), "TEAM1_A": (*team1[0][:3], 1), "TEAM0_B": (*team0[1][:3], 1), "TEAM1_B": (*team1[1][:3], 1),
            "PCOLOR": (1, 1, 1, 1), "PDYN": (1, 1, 1, 1), "SCENE": (1e6,) * 4, "DEPTH": (1000,) * 4,
        }
        return np.float32(table.get(name, (0, 0, 0, 0))[c])
    return get
