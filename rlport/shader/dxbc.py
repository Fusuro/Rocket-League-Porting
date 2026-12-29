"""Translate a D3D11 pixel shader into an expression graph.

Windows' own d3dcompiler_47.dll disassembles the bytecode; this module executes
the listing symbolically. Only features that arena materials use are supported,
anything else raises ``Unsupported`` so the caller can fall back honestly.
"""
from __future__ import annotations

import ctypes
import re
import struct
from functools import lru_cache

from .graph import Graph


class Unsupported(Exception):
    pass


@lru_cache(maxsize=1)
def _compiler():
    return ctypes.WinDLL("d3dcompiler_47.dll")


def disassemble(code: bytes) -> str:
    blob = ctypes.c_void_p()
    hr = _compiler().D3DDisassemble(ctypes.c_char_p(code), ctypes.c_size_t(len(code)), 0, None, ctypes.byref(blob))
    if hr or not blob:
        raise Unsupported(f"D3DDisassemble failed ({hr & 0xFFFFFFFF:#x})")
    vt = ctypes.cast(ctypes.cast(blob, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    ptr = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(vt[3])(blob)
    size = ctypes.WINFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(vt[4])(blob)
    text = ctypes.string_at(ptr, size).decode("latin-1")
    ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])(blob)
    return text


_SIG = re.compile(r"^// (\w+)\s+(\d+)\s+([xyzw ]{1,4})\s+(\d+)\s+(\w+)\s+(\w+)")
_OPERAND = re.compile(r"\|?-?\|?[a-z]+\d*(?:\[[^\]]*\])*(?:\([^)]*\))?(?:\.[xyzw]+)?\|?|l\([^)]*\)")
C = "xyzw"


def _split(s: str) -> list:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


class Translator:
    """``const(buffer, register, component)`` supplies constant buffer values and
    ``tex(slot)`` maps a t# register to a texture key."""

    def __init__(self, g: Graph, const, tex, signed=()):
        self.g, self.const, self.tex, self.signed = g, const, tex, signed
        self.regs: dict = {}
        self.inputs: dict = {}
        self.outputs: dict = {}
        self.out: dict = {}
        self.icb: list = []
        self.kill = None           # accumulated "keep" condition (0/1)
        self.approx: set = set()

    def run(self, asm: str) -> dict:
        lines = asm.split("\n")
        section = None
        body = []
        in_icb = False
        for ln in lines:
            if ln.startswith("//"):
                if "Input signature" in ln:
                    section = "in"
                elif "Output signature" in ln:
                    section = "out"
                m = _SIG.match(ln)
                if m and section == "in":
                    self.inputs.setdefault(int(m.group(4)), []).append((m.group(1).upper(), int(m.group(2)), m.group(3)))
                elif m and section == "out":
                    self.outputs[m.group(1).upper(), int(m.group(2))] = int(m.group(4))
                continue
            s = ln.strip()
            if s.startswith("dcl_immediateConstantBuffer"):
                in_icb = True
            if in_icb:
                for grp in re.findall(r"\{\s*([^{}]+)\}", s):
                    self.icb.append([_lit(x) for x in grp.split(",")])
                if s.endswith("}") and "} }" in s or s.endswith("}}"):
                    in_icb = False
                continue
            if s and not s.startswith(("dcl_", "ps_", "vs_")):
                body.append(s)
        self._block(body, 0, None)
        return self.out

    # -- control flow ------------------------------------------------------
    def _block(self, body, i, _):
        while i < len(body):
            s = body[i]
            op, _, rest = s.partition(" ")
            if op.startswith("if_"):
                cond = self._src(_split(rest)[0], "x")[0]
                if op == "if_z":
                    cond = self._not(cond)
                else:
                    cond = self._bool(cond)
                before, bo, bk = dict(self.regs), dict(self.out), self.kill
                j = self._block(body, i + 1, None)
                ra, oa, ka = self.regs, self.out, self.kill
                self.regs, self.out, self.kill = dict(before), dict(bo), bk
                if body[j].startswith("else"):
                    j = self._block(body, j + 1, None)
                self.regs = self._merge(cond, ra, self.regs)
                self.out = self._merge(cond, oa, self.out)
                if ka is not None or self.kill is not None:
                    one = self.g.const(1)
                    self.kill = self.g.op("sel", cond, one if ka is None else ka, one if self.kill is None else self.kill)
                i = j + 1
                continue
            if op in ("else", "endif"):
                return i
            if op == "ret":
                return i
            if op in ("loop", "switch", "endloop", "break", "breakc_nz", "breakc_z", "continue", "case", "default", "call", "retc_nz", "retc_z"):
                raise Unsupported(f"control flow '{op}'")
            self._exec(op, rest)
            i += 1
        return i

    def _merge(self, cond, a, b):
        out = {}
        zero = self.g.const(0)
        for k in a.keys() | b.keys():
            x, y = a.get(k, zero), b.get(k, zero)
            out[k] = x if x == y else self.g.op("sel", cond, x, y)
        return out

    # -- operands ----------------------------------------------------------
    def _bool(self, a):
        n = self.g.nodes[a]
        if n[0] in ("lt", "ge", "eq", "ne", "not"):
            return a
        v = self.g.value(a)
        if v is not None:
            return self.g.const(1 if v else 0)
        return self.g.op("ne", a, self.g.const(0))

    def _not(self, a):
        n = self.g.nodes[a]
        flip = {"lt": "ge", "ge": "lt", "eq": "ne", "ne": "eq"}
        if n[0] in flip:
            return self.g.op(flip[n[0]], n[1], n[2])
        return self.g.op("eq", a, self.g.const(0))

    def _src(self, s: str, want: str) -> list:
        g = self.g
        neg = ab = False
        if s.startswith("-"):
            neg, s = True, s[1:]
        if s.startswith("|"):
            ab, s = True, s.strip("|")
        if s.startswith("l("):
            v = [_lit(x) for x in s[2:-1].split(",")]
            if len(v) == 1:
                v = v * 4
            ids = [g.const(v[C.index(c)]) for c in want]
        else:
            m = re.match(r"([a-zA-Z]+)(\d*)(?:\[([^\]]+)\])?(?:\.([xyzw]+))?$", s)
            if not m:
                raise Unsupported(f"operand {s!r}")
            kind, num, idx, sw = m.groups()
            sw = sw or C
            comps = [sw[C.index(c)] if len(sw) == 4 else sw[0] if len(sw) == 1 else sw[min(C.index(c), len(sw) - 1)] for c in want]
            ids = [self._read(kind, num, idx, c) for c in comps]
        if ab:
            ids = [g.op("abs", i) for i in ids]
        if neg:
            ids = [g.neg(i) for i in ids]
        return ids

    def _read(self, kind, num, idx, c):
        g = self.g
        if kind == "r":
            return self.regs.get((int(num), c), g.const(0))
        if kind == "v":
            r = int(num)
            for name, i, mask in self.inputs.get(r, ()):
                if c in mask:
                    return g.input(f"{name}{i}", C.index(c))
            return g.const(0)
        if kind == "cb":
            if not idx.isdigit():
                raise Unsupported("indexed constant buffer")
            return self.const(int(num), int(idx), C.index(c))
        if kind == "icb":
            raise Unsupported("immediate constant buffer")
        if kind == "x":
            raise Unsupported("indexable temporaries")
        raise Unsupported(f"register {kind}{num}")

    def _write(self, dst: str, vals_for, sat: bool):
        if dst in ("null", "oMask") or dst.startswith("oMask"):
            return             # screen-door coverage for LOD fades
        m = re.match(r"([a-zA-Z]+)(\d*)(?:\.([xyzw]+))?$", dst)
        if not m or m.group(1) not in ("r", "o", "oDepth"):
            raise Unsupported(f"destination {dst!r}")
        mask = m.group(3) or C
        vals = vals_for(mask)
        if sat:
            vals = [self.g.sat(v) for v in vals]
        if m.group(1) == "oDepth":
            return
        bank = self.regs if m.group(1) == "r" else self.out
        for c, v in zip(mask, vals):
            bank[(int(m.group(2)), c)] = v

    # -- instructions ------------------------------------------------------
    def _exec(self, op: str, rest: str):
        g = self.g
        a = _split(rest)
        base = op.split("(")[0]
        sat = base.endswith("_sat")
        if sat:
            base = base[:-4]
        src = self._src

        def each(fn, n):
            self._write(a[0], lambda mk: [fn(*x) for x in zip(*(src(a[1 + i], mk) for i in range(n)))], sat)

        if base.startswith("sample"):
            return self._sample(base, a, sat)
        if base in ("mov", "itof", "utof"):
            return each(lambda x: x, 1)
        if base == "mad":
            return each(lambda x, y, z: g.op("add", g.op("mul", x, y), z), 3)
        if base in ("add", "iadd"):
            return each(lambda x, y: g.op("add", x, y), 2)
        if base in ("mul", "div", "min", "max"):
            return each(lambda x, y: g.op(base, x, y), 2)
        if base in ("imin", "umin", "imax", "umax"):
            return each(lambda x, y: g.op(base[1:], x, y), 2)
        if base in ("dp2", "dp3", "dp4"):
            n = int(base[2])
            v = g.dot(src(a[1], C[:n]), src(a[2], C[:n]))
            return self._write(a[0], lambda mk: [v] * len(mk), sat)
        one = {"sqrt": "sqrt", "exp": "exp2", "log": "log2", "frc": "frac", "round_ni": "floor",
               "round_pi": "ceil", "round_z": "trunc", "round_ne": "round", "ftoi": "trunc", "ftou": "trunc"}
        if base in one:
            return each(lambda x: g.op(one[base], x), 1)
        if base == "rsq":
            return each(lambda x: g.op("div", g.const(1), g.op("sqrt", x)), 1)
        if base == "rcp":
            return each(lambda x: g.op("div", g.const(1), x), 1)
        if base == "sincos":
            if a[0] != "null":
                sv = src(a[2], C)
                self_s = {c: g.op("sin", sv[C.index(c)]) for c in C}
            if a[1] != "null":
                cv = src(a[2], C)
                self_c = {c: g.op("cos", cv[C.index(c)]) for c in C}
            if a[0] != "null":
                self._write(a[0], lambda mk: [self_s[c] for c in mk], sat)
            if a[1] != "null":
                self._write(a[1], lambda mk: [self_c[c] for c in mk], sat)
            return
        cmp = {"lt": "lt", "ge": "ge", "eq": "eq", "ne": "ne", "ilt": "lt", "ige": "ge", "ieq": "eq", "ine": "ne", "ult": "lt", "uge": "ge"}
        if base in cmp:
            return each(lambda x, y: g.op(cmp[base], x, y), 2)
        if base == "movc":
            return each(lambda c, x, y: g.op("sel", self._bool(c), x, y), 3)
        if base == "and":
            return each(self._and, 2)
        if base == "or":
            return each(self._or, 2)
        if base == "not":
            return each(self._not, 1)
        if base == "ineg":
            return each(g.neg, 1)
        if base.startswith("deriv_"):
            self.approx.add("screen-space derivatives treated as zero")
            return each(lambda x: g.const(0), 1)
        if base in ("discard_nz", "discard_z"):
            c = src(a[0], "x")[0]
            keep = self._not(c) if base == "discard_nz" else self._bool(c)
            self.kill = keep if self.kill is None else g.op("mul", self.kill, keep)
            return
        if base == "nop":
            return
        raise Unsupported(f"instruction '{base}'")

    def _and(self, x, y):
        g = self.g
        for p, q in ((x, y), (y, x)):
            v = g.value(p)
            if v == 0:
                return p
            if self._is_mask(p):
                return g.op("mul", p, g.const(1) if g.value(q) == -1 else q)
        raise Unsupported("bitwise and on numbers")

    def _or(self, x, y):
        g = self.g
        if g.value(x) == 0:
            return y
        if g.value(y) == 0:
            return x
        if self._is_mask(x) and self._is_mask(y):
            return g.op("max", x, y)
        return g.op("add", x, y)    # disjoint masked values

    def _is_mask(self, i, depth=0) -> bool:
        n = self.g.nodes[i]
        if n[0] in ("lt", "ge", "eq", "ne"):
            return True
        if n[0] in ("mul", "max") and depth < 6:
            return self._is_mask(n[1], depth + 1) and self._is_mask(n[2], depth + 1)
        if n[0] == "in":
            return n[1].startswith("SV_ISFRONTFACE")
        return n[0] == "c" and n[1] in (0.0, 1.0)

    def _sample(self, base, a, sat):
        g = self.g
        if "_c" in base.replace("_indexable", ""):
            raise Unsupported("shadow comparison sample")
        m = re.match(r"t(\d+)\.([xyzw]+)$", a[2])
        if not m:
            raise Unsupported(f"resource operand {a[2]!r}")
        kind, key = self.tex(int(m.group(1)))
        sw = m.group(2)
        if kind == "engine":       # solid surfaces cannot see the background
            self.approx.add("reads a buffer the engine fills while playing; treated as white")
            return self._write(a[0], lambda mk: [g.const(1) for _ in mk], sat)
        if kind == "scene":        # scene depth/colour reads (soft particles)
            self.approx.add("background reads ignore refraction offsets; depth fades assume nothing close behind")
            return self._write(a[0], lambda mk: [g.input("SCENE", C.index(sw[C.index(c)])) for c in mk], sat)
        if kind == "cube":
            uv = self._src(a[1], "xyz")
        elif kind == "2d":
            uv = self._src(a[1], "xy")
        else:
            raise Unsupported(f"texture slot t{m.group(1)} is not a material texture")
        op = "cube" if kind == "cube" else "tex"

        def fetch(c):
            ch = C.index(sw[C.index(c)])
            v = g._put((op, key, ch, *uv))
            if key in self.signed:         # R8G8_SNORM: the GPU returns -1..1 in xy, 0 in z
                return g.op("add", g.op("mul", v, g.const(2)), g.const(-1)) if ch < 2 else g.const(ch - 2)
            return v
        self._write(a[0], lambda mk: [fetch(c) for c in mk], sat)


def _lit(s: str) -> float:
    s = s.strip()
    if s.startswith("0x"):
        v = int(s, 16)
        if v == 0xFFFFFFFF:
            return -1.0
        if 0x30000000 <= v & 0x7FFFFFFF <= 0x50000000:
            return struct.unpack("<f", struct.pack("<I", v))[0]
        return float(v)
    try:
        return float(s)
    except ValueError:
        return 0.0
