"""Plays the game's particle systems. NumPy only: the preview and Blender share it.

Follows Unreal Engine 3's particle emitter update: kill, reset, spawn, update,
integrate, once per 1/60 s. Positions are centimetres in Unreal space with row
vectors; :func:`simulate` returns export space (metres, right-handed, Z up)."""
import math

import numpy as np

RATE = 60
TAU = 2 * math.pi
_FLIP = np.array([1.0, -1.0, 1.0])
_LOCK = {1: ((1, 0),), 2: ((2, 0),), 3: ((2, 1),), 4: ((1, 0), (2, 0))}


class Dist:
    """One 'raw distribution': a value, a curve or a range, evaluated per particle."""

    def __init__(self, d, dim, params):
        self.dim, self.const, self.kind = dim, None, "table"
        if d is None:
            self.const = np.zeros(dim)
        elif "param" in d:
            self._param(d, params)
        elif "curve" in d:
            pts = d["curve"]
            self.t = np.array([p[0] for p in pts], float)
            v = []
            for p in pts:
                q = params.get(str(p[2]).lower()) if len(p) > 2 and p[2] else None
                v.append(_vec(q["v"] if q and "v" in q else p[1], dim))
            self.kind, self.v = "curve", np.array(v, float)
            if len(pts) == 1:
                self.const = self.v[0]
        else:
            v = np.array(d["v"], float)
            self.op, self.lock = d.get("op", 1), d.get("lock", 0)
            chunk = dim * (2 if self.op > 1 else 1)
            e = v[2:2 + (len(v) - 2) // chunk * chunk].reshape(-1, chunk)
            self.e, self.ts, self.t0 = (e if len(e) else np.zeros((1, chunk))), d.get("ts", 0.0), d.get("t0", 0.0)
            if self.op == 1 and (self.ts == 0 or len(self.e) == 1 or np.ptp(self.e, axis=0).max() == 0):
                self.const = self.e[0]
            elif self.op > 1 and (self.ts == 0 or np.ptp(self.e, axis=0).max() == 0):
                self.e = self.e[:1]

    def _param(self, d, params):
        q = params.get(str(d["param"]).lower())
        q = q if q else {"v": d["const"]}
        modes = d.get("modes") or [0] * self.dim

        def remap(v):
            v = _vec(v, self.dim).astype(float).copy()
            if "in" in d:
                lo, hi, a, b = (_vec(x, self.dim) for x in (*d["in"], *d["out"]))
                for i in range(self.dim):
                    if modes[i] != 2:
                        x = abs(v[i]) if modes[i] == 1 else v[i]
                        g = (b[i] - a[i]) / (hi[i] - lo[i]) if hi[i] > lo[i] else 0.0
                        v[i] = a[i] + (min(max(x, lo[i]), hi[i]) - lo[i]) * g
            return v
        if "v" in q:
            self.const = remap(q["v"])
        else:
            self.kind, self.op, self.lock, self.ts, self.t0 = "table", 2, 0, 0.0, 0.0
            self.e = np.concatenate([remap(q["lo"]), remap(q["hi"])])[None]

    def __call__(self, t, n, rng):
        if self.const is not None:
            return np.broadcast_to(self.const, (n, self.dim))
        t = np.broadcast_to(np.asarray(t, float), (n,))
        if self.kind == "curve":
            return np.stack([np.interp(t, self.t, self.v[:, k]) for k in range(self.dim)], 1)
        x = np.clip((t - self.t0) * self.ts, 0, len(self.e) - 1)
        i = x.astype(int)
        j = np.minimum(i + 1, len(self.e) - 1)
        v = self.e[i] + (self.e[j] - self.e[i]) * (x - i)[:, None]
        if self.op == 1:
            return v
        r = rng.random((n, self.dim))
        if self.op == 3:
            r = (r > 0.5).astype(float)
        if self.dim == 3:
            for a, b in _LOCK.get(self.lock, ()):
                r[:, a] = r[:, b]
        return v[:, :self.dim] + (v[:, self.dim:] - v[:, :self.dim]) * r

    def one(self, t, rng):
        return self(t, 1, rng)[0]


# Axis locks: (right, up, mode); mode 2 keeps both axes, 3 turns about the first towards the camera.
LOCKS = {
    "x": ((0, 1, 0), (0, 0, 1), 2), "y": ((-1, 0, 0), (0, 0, 1), 2), "z": ((0, -1, 0), (-1, 0, 0), 2),
    "negative_x": ((0, -1, 0), (0, 0, 1), 2), "negative_y": ((1, 0, 0), (0, 0, 1), 2), "negative_z": ((0, 1, 0), (-1, 0, 0), 2),
    "rotate_x": ((1, 0, 0), (0, 0, 0), 3), "rotate_y": ((0, 1, 0), (0, 0, 0), 3), "rotate_z": ((0, 0, 1), (0, 0, 0), 3),
}


def _vec(v, dim):
    v = np.atleast_1d(np.asarray(v, float))
    return np.resize(v, dim) if len(v) < dim else v[:dim]


MESH_LOCKS = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "negative_x": (-1, 0, 0), "negative_y": (0, -1, 0), "negative_z": (0, 0, -1)}


def euler(e):
    """Roll, pitch, yaw in degrees (n,3) to row-vector rotation matrices."""
    r, p, y = np.radians(e[:, 0]), np.radians(e[:, 1]), np.radians(e[:, 2])
    sp, cp, sy, cy, sr, cr = np.sin(p), np.cos(p), np.sin(y), np.cos(y), np.sin(r), np.cos(r)
    m = np.empty((len(e), 3, 3))
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = cp * cy, cp * sy, sp
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = -(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp
    return m


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def look(d):
    """Rotations whose X axis points along ``d``."""
    d = _unit(d)
    yaw = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    pitch = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return euler(np.stack([np.zeros(len(d)), pitch, yaw], 1))


FIELDS = {
    "pos": 3, "vel": 3, "bvel": 3, "size": 3, "bsize": 3, "col": 4, "bcol": 4, "rel": 0, "inv": 0, "rot": 0, "rr": 0, "brr": 0,
    "sub": 0, "movie": 0, "dyn": 4, "cam": 0, "mrot": 3, "mrr": 3, "bmrr": 3, "age": 0, "birth": 0, "id": 0, "trail": 0, "hits": 0,
    "orbit": 3, "frozen": 0, "rnd": 0,
}


class Emitter:
    def __init__(self, spec, params, seed, source_mesh=None):
        self.spec, self.rng = spec, np.random.default_rng(seed)
        self.name, self.rq, self.kind = spec["name"], spec["required"], spec["kind"]
        self.local = bool(self.rq.get("local"))
        self.p = {k: np.zeros((0, d) if d else 0) for k, d in FIELDS.items()}
        self.t, self.left, self.unit_left, self.count, self.events, self.loop, self.fired = 0.0, 0.0, 0.0, 0, [], -1, set()
        self.trail_state, self.sel, self.params, self.world = {}, 0, params, {}
        self.reach = Dist(spec["type"].get("distance"), 1, params)
        D = lambda d, n: Dist(d, n, params)
        self.rate, self.rate_scale = D(spec["spawn"].get("rate"), 1), D(spec["spawn"].get("scale"), 1)
        self.bursts = spec["spawn"].get("bursts", [])
        self.mods = []
        for i, m in enumerate(spec["modules"]):
            q = dict(m)
            for k, dim in m.get("dims", {}).items():
                q[k] = D(m.get(k), dim)
            if m["t"] == "ParameterDynamic":
                q["values"] = [(v, D(v.get("value"), 1)) for v in m["params"]]
            q["i"] = i
            self.mods.append(q)
            if m["t"] in ("Acceleration",):
                self.p[f"acc{i}"] = np.zeros((0, 3))
            if m["t"] == "Orbit":
                for k in ("off", "ro", "rate"):
                    self.p[f"{k}{i}"] = np.zeros((0, 3))
            if m["t"] in ("LocationEmitterDirect",):
                self.p[f"src{i}"] = np.zeros(0)
        self.has_life = any(m["t"] == "Lifetime" for m in self.mods)
        self.per_unit = next((m for m in self.mods if m["t"] == "SpawnPerUnit"), None)
        self.trail_source = next((m for m in self.mods if m["t"] == "TrailSource" and m.get("method") == "particle"), None)

    def __len__(self):
        return len(self.p["rel"])

    def _keep(self, mask):
        for k in self.p:
            self.p[k] = self.p[k][mask]

    # -- timing ------------------------------------------------------------
    def _clock(self, dt):
        """Emitter time in the current loop, or None while nothing may spawn."""
        r = self.rq
        self.t += dt
        delay, dur, loops = r.get("delay", 0.0), r.get("duration", 1.0), r.get("loops", 0)
        t = self.t - delay
        if t < 0:
            return None
        if dur <= 0:
            loop, et = 0, t
        elif r.get("delay_first", False) or delay == 0:
            loop, et = int(t // dur), t % dur
        else:
            loop, et = int(t // (dur + delay)), t % (dur + delay)
            if et > dur:
                return None
        if loop != self.loop:
            self.loop, self.fired = loop, set()
        if loops and loop >= loops:
            return None
        return et

    def step(self, dt, M, M0, world, spawning=True):
        p, rng = self.p, self.rng
        self.events = []
        self.M, self.R, self.world = M, _unit(M[:3, :3]), world
        self.scale = np.linalg.norm(M[:3, :3], axis=1)
        et = self._clock(dt)
        self.et = et if et is not None else max(0.0, self.t - self.rq.get("delay", 0.0))
        if len(self):
            dead = (p["rel"] >= 1.0) & (p["inv"] > 0)
            if dead.any():
                self._death(dead)
                self._keep(~dead)
            p["vel"], p["size"], p["col"], p["rr"], p["mrr"] = (p[k].copy() for k in ("bvel", "bsize", "bcol", "brr", "bmrr"))
            p["rel"] = p["rel"] + p["inv"] * dt
            p["age"] = p["age"] + dt
        if et is not None and spawning:
            self._spawn_frame(dt, et, M, M0, world)
        if len(self):
            for m in self.mods:
                f = getattr(self, "u_" + m["t"], None)
                if f:
                    f(m, dt, world)
            self._orbits(dt)
            go = p["frozen"][:, None] == 0
            p["pos"] = p["pos"] + p["vel"] * dt * go
            p["rot"] = p["rot"] + p["rr"] * dt
            p["mrot"] = p["mrot"] + p["mrr"] * dt * (p["frozen"][:, None] < 2)
            for m in self.mods:
                if m["t"] == "SourceMovement" and not self.local:
                    move = M[3, :3] - M0[3, :3]
                    p["pos"] = p["pos"] + move * m["scale"](p["rel"], len(self), rng)

    def _death(self, dead):
        for e in self._generated("death"):
            for i in np.flatnonzero(dead):
                self.events.append(("death", e["name"], self.p["pos"][i].copy(), self.p["vel"][i].copy()))

    def _generated(self, kind):
        return [e for m in self.mods if m["t"] == "EventGenerator" for e in m["events"] if e["type"] == kind]

    # -- spawning ----------------------------------------------------------
    def _spawn_frame(self, dt, et, M, M0, world):
        rng = self.rng
        if self.spec["type"].get("beam") and self.spec["type"]["count"] > 0:      # beams are kept at their number
            n = self.spec["type"]["count"] - len(self)
            return self.spawn(n, np.zeros(n), np.ones(n), M, M0, world) if n > 0 else None
        if self.kind == "trail" and not self.spec["type"].get("beam"):
            return self._spawn_trail(dt, et, M, M0, world)
        n_unit = 0
        rate_on = self.spec["spawn"].get("process_rate", True)
        if self.per_unit:
            m = self.per_unit
            move = M[3, :3] - M0[3, :3]
            if m.get("ignore"):
                move = move * [0 if k in m["ignore"] else 1 for k in "xyz"]
            dist = float(np.linalg.norm(move))
            if dist > m.get("tolerance", 0.1) and (not m.get("max") or dist <= m["max"]):
                self.unit_left += dist * float(m["per_unit"].one(et, rng)[0]) / max(m["scalar"], 1e-6)
                n_unit = int(self.unit_left)
                self.unit_left -= n_unit
                if m.get("no_rate"):
                    rate_on = False
        n = 0
        if rate_on:
            self.left += max(0.0, float(self.rate.one(et, rng)[0]) * float(self.rate_scale.one(et, rng)[0])) * dt
            n = int(self.left)
            self.left -= n
        n += n_unit
        if n:
            k = (np.arange(n) + 1) / n
            self.spawn(n, (1 - k) * dt, k, M, M0, world)
        b = self._burst(et)
        if b:
            self.spawn(b, np.zeros(b), np.ones(b), M, M0, world)

    def _burst(self, et):
        n = 0
        dur = self.rq.get("duration", 1.0)
        for i, (count, low, at) in enumerate(self.bursts):
            at = at * dur if dur > 0 else at
            if i not in self.fired and et >= at - 1e-6:
                self.fired.add(i)
                n += count if low < 0 or low >= count else int(self.rng.integers(low, count + 1))
        return n

    def _spawn_trail(self, dt, et, M, M0, world):
        """Ribbons follow the emitter, or particles of another emitter."""
        rng, src = self.rng, None
        if self.trail_source:
            src = world.get(self.trail_source["source"])
            if src is None or not len(src):
                return
            now = src.world_positions(M)
            heads = {int(i): q for i, q in zip(src.p["id"], now)}
        else:
            heads = {0: M[3, :3]}
        limit = self.spec["type"].get("max_trails", 1)
        for i, q in heads.items():
            st = self.trail_state.get(i)
            if st is None:
                if len([1 for j in self.trail_state if j in heads]) >= max(limit, 1) and src is not None:
                    continue
                st = self.trail_state[i] = {"last": (M0[3, :3] if src is None else q).copy(), "left": 0.0, "first": True, "far": 0.0}
            move = q - st["last"]
            dist = float(np.linalg.norm(move))
            st["far"] += dist
            n = 0
            if self.per_unit and dist > self.per_unit.get("tolerance", 0.1):
                st["left"] += dist * float(self.per_unit["per_unit"].one(et, rng)[0]) / max(self.per_unit["scalar"], 1e-6)
            if self.spec["spawn"].get("process_rate", True):
                st["left"] += max(0.0, float(self.rate.one(et, rng)[0]) * float(self.rate_scale.one(et, rng)[0])) * dt
            n = int(st["left"])
            st["left"] -= n
            if st["first"]:
                n, st["first"] = max(n, 1), False
            if n:
                n = min(n, 60)
                k = (np.arange(n) + 1) / n
                self.spawn(n, (1 - k) * dt, k, M, M0, world, base=st["last"] + move * k[:, None], trail=i)
            st["last"] = q.copy()

    def spawn(self, n, before, frac, M, M0, world, base=None, vel=None, trail=0):
        """``before``: seconds between each particle's birth and the end of the step."""
        room = 5000 - len(self)
        if n > room:
            n = max(room, 0)
            before, frac = before[:n], frac[:n]
            base = base[:n] if base is not None and np.ndim(base) == 2 else base
        if not n:
            return
        q = {k: np.zeros((n,) + v.shape[1:]) for k, v in self.p.items()}
        if base is not None:
            q["pos"][:] = base if not self.local or self.kind == "trail" else self._to_local(base)
        elif not self.local:
            q["pos"][:] = M0[3, :3] + (M[3, :3] - M0[3, :3]) * np.asarray(frac)[:, None]
        if vel is not None:
            q["bvel"][:] = vel
        q["bcol"][:] = 1.0
        q["dyn"][:] = 1.0
        q["trail"][:], q["id"][:] = trail, self.count + np.arange(n)
        q["birth"][:] = self.t - before
        q["rnd"][:] = self.rng.random(n)
        self.count += n
        self.move = (M[3, :3] - M0[3, :3]) * RATE
        for m in self.mods:
            f = getattr(self, "s_" + m["t"], None)
            if f:
                f(m, q, n, np.asarray(before, float), world)
        q["vel"], q["size"], q["col"], q["rr"], q["mrr"] = (q[k].copy() for k in ("bvel", "bsize", "bcol", "brr", "bmrr"))
        q["rel"] = np.asarray(before) * q["inv"]
        q["age"] = np.asarray(before, float).copy()
        q["pos"] += q["bvel"] * np.asarray(before)[:, None]
        for e in self._generated("spawn"):
            for i in range(n):
                self.events.append(("spawn", e["name"], q["pos"][i].copy(), q["vel"][i].copy()))
        if self._generated("burst"):
            for e in self._generated("burst"):
                self.events.append(("burst", e["name"], q["pos"][0].copy(), q["vel"][0].copy()))
        for k in self.p:
            self.p[k] = np.concatenate([self.p[k], q[k]])

    def _to_local(self, v):
        return (np.atleast_2d(v) - self.M[3, :3]) @ np.linalg.inv(self.M[:3, :3])

    def _dir(self, v, m=None):
        """Emitter-space direction to the space particles live in."""
        return v if self.local else v @ (self.M[:3, :3] if m is None else self.R)

    def world_positions(self, M):
        return self.p["pos"] @ M[:3, :3] + M[3, :3] if self.local else self.p["pos"]

    # spawn modules
    def s_Lifetime(self, m, q, n, before, w):
        life = m["life"](self.et, n, self.rng)[:, 0]
        old = np.where(q["inv"] > 0, 1 / np.maximum(q["inv"], 1e-9), 0.0)
        life = life + old
        q["inv"] = np.where(life > 0, 1 / np.maximum(life, 1e-4), 0.0)

    def s_Size(self, m, q, n, before, w):
        q["bsize"] = q["bsize"] + m["size"](self.et, n, self.rng)

    def s_Color(self, m, q, n, before, w):
        q["bcol"][:, :3] = m["color"](self.et, n, self.rng)
        a = m["alpha"](self.et, n, self.rng)[:, 0]
        q["bcol"][:, 3] = np.clip(a, 0, 1) if m.get("clamp", True) else a

    def s_ColorOverLife(self, m, q, n, before, w):
        q["bcol"][:, :3] = m["color"](0.0, n, self.rng)
        q["bcol"][:, 3] = m["alpha"](0.0, n, self.rng)[:, 0]

    def s_Location(self, m, q, n, before, w):
        v = m["loc"](self.et, n, self.rng)
        k = m.get("points")
        if k:
            i = self.rng.integers(0, max(int(k), 1), n)
            v = m["loc"](i / max(k - 1, 1), n, self.rng)
        q["pos"] = q["pos"] + self._dir(v)

    def _flags(self, m, d):
        for i, a in enumerate("xyz"):
            pos, neg = m["pos"][i], m["neg"][i]
            d[:, i] = np.where(pos and neg, d[:, i], np.where(pos, np.abs(d[:, i]), np.where(neg, -np.abs(d[:, i]), 0.0)))
        return d

    def s_LocationPrimitiveSphere(self, m, q, n, before, w):
        d = _unit(self._flags(m, self.rng.standard_normal((n, 3))))
        r = m["radius"](self.et, n, self.rng)
        off = d * r * (1.0 if m.get("surface") else self.rng.random((n, 1)))
        q["pos"] = q["pos"] + self._dir(off + m["loc"](self.et, n, self.rng))
        if m.get("velocity"):
            v = off * m["vscale"](self.et, n, self.rng)
            q["bvel"] = q["bvel"] + self._dir(v)

    def s_LocationPrimitiveCylinder(self, m, q, n, before, w):
        a, rng = m.get("axis", 2), self.rng
        u, v = [i for i in range(3) if i != a]
        d = np.zeros((n, 3))
        k = self._flags(m, rng.standard_normal((n, 3)))
        k[:, a] = 0
        k = _unit(k)
        r = m["radius"](self.et, n, rng)[:, 0] * (1.0 if m.get("surface") else np.sqrt(rng.random(n)))
        d[:, u], d[:, v] = k[:, u] * r, k[:, v] * r
        h = rng.random(n) * 2 - 1
        h = np.where(m["pos"][a] and m["neg"][a], h, np.where(m["pos"][a], np.abs(h), np.where(m["neg"][a], -np.abs(h), 0)))
        d[:, a] = h * m["height"](self.et, n, rng)[:, 0] * 0.5
        q["pos"] = q["pos"] + self._dir(d + m["loc"](self.et, n, rng))
        if m.get("velocity"):
            v3 = d * m["vscale"](self.et, n, rng)
            if m.get("radial", True):
                v3[:, a] = 0
            q["bvel"] = q["bvel"] + self._dir(v3)

    def s_Velocity(self, m, q, n, before, w):
        v = m["vel"](self.et, n, self.rng).copy()
        if m.get("owner_scale"):
            v = v * self.scale
        if m.get("world") and self.local:
            v = v @ self.R.T
        elif not self.local and not m.get("world"):
            v = v @ self.R
        origin = 0.0 if self.local else self.M[3, :3]
        v = v + _unit(q["pos"] - origin) * m["radial"](self.et, n, self.rng)
        q["bvel"] = q["bvel"] + v

    def s_VelocityCone(self, m, q, n, before, w):
        ang = np.radians(m["angle"](self.et, n, self.rng)[:, 0]) * np.sqrt(self.rng.random(n))
        phi = self.rng.random(n) * TAU
        d = _unit(np.array([m["dir"]], float))
        a = _unit(np.cross(d, [[0, 0, 1.0]] if abs(d[0, 2]) < 0.9 else [[1.0, 0, 0]]))
        b = np.cross(d, a)
        v = d * np.cos(ang)[:, None] + (a * np.cos(phi)[:, None] + b * np.sin(phi)[:, None]) * np.sin(ang)[:, None]
        q["bvel"] = q["bvel"] + self._dir(v * m["speed"](self.et, n, self.rng), 1)

    def s_VelocityInheritParent(self, m, q, n, before, w):
        v = self.move * m["scale"](self.et, n, self.rng)
        lim = m.get("max", -1)
        if lim is not None and lim > 0:
            s = np.linalg.norm(v, axis=1, keepdims=True)
            v = v * np.minimum(1, lim / np.maximum(s, 1e-6))
        q["bvel"] = q["bvel"] + (v @ self.R.T if self.local else v)

    def s_Acceleration(self, m, q, n, before, w):
        a = m["acc"](self.et, n, self.rng).copy()
        if m.get("owner_scale"):
            a = a * self.scale
        if m.get("world") and self.local:
            a = a @ self.R.T
        elif not m.get("world") and not self.local:
            a = a @ self.R
        q[f"acc{m['i']}"] = a
        q["bvel"] = q["bvel"] + a * before[:, None]

    def u_Acceleration(self, m, dt, w):
        a = self.p[f"acc{m['i']}"] * dt
        self.p["vel"] = self.p["vel"] + a
        self.p["bvel"] = self.p["bvel"] + a

    def u_AccelerationOverLifetime(self, m, dt, w):
        a = m["acc"](self.p["rel"], len(self), self.rng) * dt
        if m.get("world") and self.local:
            a = a @ self.R.T
        elif not m.get("world") and not self.local:
            a = a @ self.R
        self.p["vel"] = self.p["vel"] + a
        self.p["bvel"] = self.p["bvel"] + a

    def s_Rotation(self, m, q, n, before, w):
        q["rot"] = q["rot"] + TAU * m["rot"](self.et, n, self.rng)[:, 0]

    def s_RotationRate(self, m, q, n, before, w):
        q["brr"] = q["brr"] + TAU * m["rate"](self.et, n, self.rng)[:, 0]

    def u_RotationRateMultiplyLife(self, m, dt, w):
        self.p["rr"] = self.p["rr"] * m["mul"](self.p["rel"], len(self), self.rng)[:, 0]

    def s_MeshRotation(self, m, q, n, before, w):
        q["mrot"] = q["mrot"] + 360 * m["rot"](self.et, n, self.rng)

    def s_MeshRotationRate(self, m, q, n, before, w):
        q["bmrr"] = q["bmrr"] + 360 * m["rate"](self.et, n, self.rng)

    def u_MeshRotationRateMultiplyLife(self, m, dt, w):
        self.p["mrr"] = self.p["mrr"] * m["mul"](self.p["rel"], len(self), self.rng)

    def u_MeshRotationRateOverLife(self, m, dt, w):
        v = m["rate"](self.p["rel"], len(self), self.rng)
        self.p["mrr"] = self.p["mrr"] * v if m.get("scale_rate") else self.p["mrr"] + 360 * v

    def s_LocationEmitter(self, m, q, n, before, w):
        src = w.get(m["source"])
        if src is None or not len(src):
            return
        k = len(src)
        i = self.rng.integers(0, k, n) if m.get("random") else (self.sel + np.arange(n)) % k
        self.sel += n
        pos = src.world_positions(self.M)[i]
        q["pos"] = self._to_local(pos) if self.local else pos.copy()
        if m.get("velocity"):
            v = src.p["vel"][i] * m.get("vscale", 1.0)
            if src.local and not self.local:
                v = v @ self.M[:3, :3]
            elif self.local and not src.local:
                v = v @ self.R.T
            q["bvel"] = q["bvel"] + v
        if m.get("rotation"):
            q["mrot"] = q["mrot"] + src.p["mrot"][i]
            q["rot"] = q["rot"] + src.p["rot"][i]

    def s_LocationEmitterDirect(self, m, q, n, before, w):
        src = w.get(m["source"])
        q[f"src{m['i']}"] = q["id"].copy()
        if src is not None and len(src):
            q["pos"] = src.world_positions(self.M)[np.minimum(np.arange(n), len(src) - 1)].copy()

    def u_LocationEmitterDirect(self, m, dt, w):
        src = w.get(m["source"])
        if src is None or not len(src):
            return
        order = {int(i): k for k, i in enumerate(src.p["id"])}
        pos = src.world_positions(self.M)
        for k, i in enumerate(self.p[f"src{m['i']}"]):
            j = order.get(int(i))
            if j is not None:
                self.p["pos"][k] = self._to_local(pos[j])[0] if self.local else pos[j]
        self.p["vel"][:] = 0

    def _direct(self, m, t, n):
        return self._dir(m["loc"](t, n, self.rng) * m["fac"](t, n, self.rng) + m["off"](t, n, self.rng)) + (0 if self.local else self.M[3, :3])

    def s_LocationDirect(self, m, q, n, before, w):
        q["pos"] = self._direct(m, 0.0, n)

    def u_LocationDirect(self, m, dt, w):
        self.p["pos"] = self._direct(m, self.p["rel"], len(self))
        self.p["vel"][:] = 0

    def s_LocationMesh(self, m, q, n, before, w):
        """Points of a skeletal mesh."""
        v = np.asarray(m["points"], float).reshape(-1, 3)
        if len(v):
            q["pos"] = q["pos"] + self._dir(v[self.rng.integers(0, len(v), n)])

    def _params(self, m, t, vel, n, spawn):
        out = {}
        for k, (v, d) in enumerate(m["values"][:4]):
            if v.get("spawn_only") and not spawn:
                continue
            method = v.get("method", "user")
            x = d(self.et if v.get("emitter_time") else t, n, self.rng)[:, 0]
            if method != "user":
                s = np.linalg.norm(vel, axis=1) if method == "mag" else vel[:, "xyz".index(method)]
                x = s * x if v.get("scale_velocity") else s
            out[k] = x
        return out

    def s_ParameterDynamic(self, m, q, n, before, w):
        for k, x in self._params(m, 0.0, q["bvel"], n, True).items():
            q["dyn"][:, k] = x

    def s_SubUVMovie(self, m, q, n, before, w):
        q["movie"] = np.full(n, m.get("start", 1) - 1.0) if m.get("start", 1) else np.floor(self.rng.random(n) * self._frames())

    def s_ColorScaleOverLife(self, m, q, n, before, w):
        pass

    def s_Orbit(self, m, q, n, before, w):
        q[f"off{m['i']}"] = m["offset"](self.et, n, self.rng).copy()
        q[f"ro{m['i']}"] = m["rotation"](self.et, n, self.rng).copy()
        q[f"rate{m['i']}"] = m["rate"](self.et, n, self.rng).copy()

    # update modules
    def u_ColorScaleOverLife(self, m, dt, w):
        t = self.et if m.get("emitter_time") else self.p["rel"]
        n = len(self)
        self.p["col"][:, :3] *= m["color"](t, n, self.rng)
        self.p["col"][:, 3] *= m["alpha"](t, n, self.rng)[:, 0]

    def u_ColorOverLife(self, m, dt, w):
        n = len(self)
        self.p["col"][:, :3] = m["color"](self.p["rel"], n, self.rng)
        self.p["col"][:, 3] = m["alpha"](self.p["rel"], n, self.rng)[:, 0]

    def _axes(self, m, v):
        return np.where(m.get("axes", [1, 1, 1]), v, 1.0)

    def u_SizeMultiplyLife(self, m, dt, w):
        self.p["size"] = self.p["size"] * self._axes(m, m["mul"](self.p["rel"], len(self), self.rng))

    def u_SizeScale(self, m, dt, w):
        self.p["size"] = self.p["bsize"] * self._axes(m, m["mul"](self.p["rel"], len(self), self.rng))

    def u_SizeScaleByTime(self, m, dt, w):
        self.p["size"] = self.p["size"] * self._axes(m, m["mul"](self.p["age"], len(self), self.rng))

    def u_SizeMultiplyVelocity(self, m, dt, w):
        s = np.abs(self.p["vel"]) if False else np.linalg.norm(self.p["vel"], axis=1, keepdims=True)
        v = s * m["mul"](self.p["rel"], len(self), self.rng)
        size = self.p["size"] * self._axes(m, v)
        lo, hi = np.array(m["min"]), np.array(m["max"])
        size = np.where(lo > 0, np.maximum(size, lo), size)
        self.p["size"] = np.where(hi > 0, np.minimum(size, hi), size)

    def u_VelocityOverLifetime(self, m, dt, w):
        v = m["mul"](self.p["rel"], len(self), self.rng)
        if m.get("absolute"):
            self.p["vel"] = self._dir(v, 1).copy()
        elif self.local or m.get("world"):
            self.p["vel"] = self.p["vel"] * v
        else:
            self.p["vel"] = (self.p["vel"] @ self.R.T * v) @ self.R

    def u_SubUV(self, m, dt, w):
        self.p["sub"] = m["index"](self.p["rel"], len(self), self.rng)[:, 0].copy()

    def _frames(self):
        c, r = self.rq.get("sub", [1, 1])
        return max(c * r, 1)

    def u_SubUVMovie(self, m, dt, w):
        t = self.et if m.get("emitter_time") else self.p["rel"]
        self.p["movie"] = self.p["movie"] + m["fps"](t, len(self), self.rng)[:, 0] * dt
        self.p["sub"] = self.p["movie"] % self._frames()

    def u_CameraOffset(self, m, dt, w):
        self.p["cam"] = m["offset"](self.p["rel"], len(self), self.rng)[:, 0].copy()

    def u_ParameterDynamic(self, m, dt, w):
        for k, x in self._params(m, self.p["rel"], self.p["vel"], len(self), False).items():
            self.p["dyn"][:, k] = x

    def u_AttractorPoint(self, m, dt, w):
        d = self._dir(m["pos"](self.et, 1, self.rng)) + (0 if self.local else self.M[3, :3]) - self.p["pos"]
        self._attract(m, d, dt, m["range"](self.et, 1, self.rng)[0, 0])

    def u_AttractorParticle(self, m, dt, w):
        src = w.get(m["source"])
        if src is None or not len(src):
            return
        t = src.world_positions(self.M)[np.arange(len(self)) % len(src)]
        self._attract(m, (self._to_local(t) if self.local else t) - self.p["pos"], dt, m["range"](self.et, 1, self.rng)[0, 0])

    def _attract(self, m, d, dt, reach):
        dist = np.linalg.norm(d, axis=1)
        t = (reach - dist) / reach if m.get("by_distance", True) and reach > 0 else self.p["rel"]
        s = m["strength"](t, len(self), self.rng)[:, 0]
        near = (dist < reach)[:, None] if reach > 0 else True
        v = _unit(d) * s[:, None] * dt * near
        if m.get("override"):
            self.p["vel"] = np.where(near, _unit(d) * s[:, None], self.p["vel"])
        else:
            self.p["vel"] = self.p["vel"] + v
            self.p["bvel"] = self.p["bvel"] + v

    def u_KillBox(self, m, dt, w):
        lo, hi = m["lo"].one(self.et, self.rng), m["hi"].one(self.et, self.rng)
        q = self.p["pos"] - (0 if self.local or m.get("absolute") else self.M[3, :3])
        inside = ((q >= lo) & (q <= hi)).all(1)
        self._keep(~inside if m.get("inside") else inside)

    def u_KillHeight(self, m, dt, w):
        z = self.world_positions(self.M)[:, 2] - (0 if m.get("absolute") else self.M[3, 2])
        h = m["height"].one(self.et, self.rng)[0]
        self._keep(z > h if m.get("floor") else z < h)

    def u_Collision(self, m, dt, w):
        """The only obstacle known here is the ground under the effect."""
        ground = w.get("*ground")
        if ground is None:
            return
        p = self.p
        z = self.world_positions(self.M)[:, 2] + p["vel"][:, 2] * dt - ground - np.abs(p["size"][:, 0]) * 0.5 / max(m.get("dir", 3.5), 1) * 0
        hit = (z < 0) & (p["vel"][:, 2] < 0) & (p["frozen"] == 0)
        if not hit.any():
            return
        i = np.flatnonzero(hit)
        for e in self._generated("collision"):
            for k in i:
                self.events.append(("collision", e["name"], self.world_positions(self.M)[k].copy(), p["vel"][k].copy()))
        damp = m["damp"](p["rel"], len(self), self.rng)
        v = p["bvel"][i].copy()
        v[:, 2] = np.abs(v[:, 2])
        p["bvel"][i] = v * damp[i]
        p["vel"][i] = p["bvel"][i]
        p["bmrr"][i] = p["bmrr"][i] * m["damp_rot"](p["rel"], len(self), self.rng)[i]
        p["hits"][i] += 1
        limit = m["max"](self.et, len(self), self.rng)[:, 0]
        done = hit & (p["hits"] > limit)
        how = m.get("done", "kill")
        if how == "kill":
            p["rel"] = np.where(done, 1.0, p["rel"])
            p["inv"] = np.where(done & (p["inv"] == 0), 1.0, p["inv"])
        else:
            p["frozen"] = np.where(done, {"translation": 1, "movement": 2, "rotation": 0}.get(how, 2), p["frozen"])

    def _orbits(self, dt):
        mods = [m for m in self.mods if m["t"] == "Orbit"]
        if not mods:
            return
        p, n = self.p, len(self)
        total, off, rot = np.zeros((n, 3)), None, None

        def commit():
            return np.einsum("ni,nij->nj", off, euler(rot * 360))
        for m in mods:
            i = m["i"]
            if m.get("offset_update"):
                p[f"off{i}"] = m["offset"](self.et if m.get("offset_emitter") else p["rel"], n, self.rng).copy()
            if m.get("rate_update"):
                p[f"rate{i}"] = m["rate"](self.et if m.get("rate_emitter") else p["rel"], n, self.rng).copy()
            if m.get("rotation_update"):
                p[f"ro{i}"] = m["rotation"](p["rel"], n, self.rng).copy()
            p[f"ro{i}"] = p[f"ro{i}"] + p[f"rate{i}"] * dt
            o, r = p[f"off{i}"], p[f"ro{i}"]
            if off is None:
                off, rot = o, r
            elif m.get("chain") == "add":
                off, rot = off + o, rot + r
            elif m.get("chain") == "scale":
                off, rot = off * o, rot * r
            else:
                total = total + commit()
                off, rot = o, r
        p["orbit"] = total + commit()

    # -- output ------------------------------------------------------------
    def picture(self, frame, M):
        """World-space render data of this step, or None."""
        n = len(self)
        if not n or self.rq.get("hidden"):
            return None
        p, s = {k: v.copy() for k, v in self.p.items()}, self.scale       # modules go on writing to theirs
        pos = p["pos"] + (p["orbit"] if self.local else p["orbit"] @ self.R)
        pos = pos @ M[:3, :3] + M[3, :3] if self.local else pos
        vel = p["vel"] @ self.R if self.local else p["vel"]
        base = {"f": np.full(n, frame, np.int32), "pos": pos, "col": p["col"], "dyn": p["dyn"], "vel": vel, "id": p["id"].astype(np.int32)}
        limit = int(self.rq.get("max_draw", 500))
        if self.kind == "trail":
            return self._beams(frame, base, s, M) if self.spec["type"].get("beam") else self._ribbon(frame, base, s, M)
        size = p["size"] * s
        if self.kind == "mesh":
            t = self.spec["type"]
            rot = euler(p["mrot"])
            if t.get("rotation"):
                rot = euler(np.array([t["rotation"]], float)) @ rot if any(t["rotation"]) else rot
            face, a1 = 0, np.zeros((n, 3))
            if t.get("facing"):
                rot, face, a1 = self._facing(t, rot, vel)
            elif self.rq.get("align") == "velocity":
                still = np.linalg.norm(vel, axis=1) < 1e-3
                rot = np.where(still[:, None, None], rot, rot @ look(np.where(still[:, None], [1.0, 0, 0], vel)))
            elif self.local:
                rot = rot @ self.R
            out = {**base, "scale": size, "axes": rot, "cam": p["cam"], "a1": a1, "face": np.full(n, face)}
        else:
            sub = p["sub"]
            if self.rq.get("interp") in ("random", "random_blend"):
                k, total = max(self.rq.get("image_changes", 0), 0), self._frames()
                step = np.floor(p["rel"] * k) if k else 0
                sub = np.floor(((p["rnd"] * 7919.0 + step * 0.618) % 1.0) * total)
            if self.rq.get("align", "square") == "square":
                size = size[:, [0, 0, 0]]
            a1, a2, face = vel, np.zeros((n, 3)), 0
            lock = self.rq.get("lock")
            if lock:
                R = self.R if self.local else np.eye(3)
                right, up, face = LOCKS[lock]
                a1, a2 = np.tile(np.array(right, float) @ R, (n, 1)), np.tile(np.array(up, float) @ R, (n, 1))
            elif self.rq.get("align") == "velocity":
                face = 1
            out = {**base, "size": size[:, :2], "rot": p["rot"], "sub": sub, "cam": p["cam"], "a1": a1, "a2": a2, "face": np.full(n, face)}
        return {k: v[:limit] for k, v in out.items()} if n > limit else out

    def _facing(self, t, rot, vel):
        """Meshes that turn to the viewer: their rotation inside a frame the renderer aims, how, and the kept axis.

        1: X looks at the viewer, Z is up. 2: X stays on the kept axis, Z looks at the viewer as far as that allows."""
        kind = t["facing"]
        if kind.startswith("XAxisFacing"):
            turn = [[1, 0, 0], [0, 0, 1], [0, -1, 0]] if "YUp" in kind else np.eye(3)
            return rot @ np.array(turn, float), 1, np.zeros((len(rot), 3))
        side = kind.split("_")[1].replace("AxisFacing", "")
        turn = {"Z": np.eye(3), "NegativeZ": np.diag([1.0, -1, -1]), "Y": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
                "NegativeY": np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])}.get(side, np.eye(3))
        lock = t.get("lock", "none").replace("rotate_", "")
        still = np.array(MESH_LOCKS.get(lock, (1.0, 0, 0)), float) @ (self.R if self.local else np.eye(3))
        axis = np.tile(still, (len(rot), 1))
        if kind.startswith("Velocity"):
            fast = np.linalg.norm(vel, axis=1) > 1e-3
            axis[fast] = vel[fast]
        return rot @ turn, 2, axis

    def _beam_end(self, m, M, default):
        """Where a beam starts or ends: a place handed over by the game, or a fixed offset."""
        if m is None:
            return default
        given = self.params.get("@" + m["source"].lower()) if m["method"] == "actor" else None
        if given:
            return M[3, :3] + np.asarray(given["v"], float)
        if m["method"] in ("particle", "emitter"):
            src = self.world.get(m["source"])
            if src is not None and len(src):
                return src.world_positions(M)[0]
        v = m["point"](self.et, 1, self.rng)[0]
        return v if m["absolute"] else v @ M[:3, :3] + M[3, :3]

    def _beams(self, frame, b, s, M):
        t = self.spec["type"]
        get = lambda k: next((m for m in self.mods if m["t"] == k), None)
        a, z, noise = self._beam_end(get("BeamSource"), M, M[3, :3]), self._beam_end(get("BeamTarget"), M, None), get("BeamNoise")
        if z is None:
            z = a + self.R[0] * float(self.reach.one(self.et, self.rng)[0])
        n = max(t.get("points", 0), 1) + 1
        if noise and noise["points"]:
            n = max(n, (noise["points"] + 1) * 4 + 1)
        u = np.linspace(0, 1, n)
        axis = _unit((z - a)[None])[0]
        rows = []
        for i in range(len(self)):
            c = a + (z - a) * u[:, None]
            if noise and noise["points"]:
                k = noise["points"]
                hold = noise["hold"]
                stamp = int(self.t / hold) if hold > 0 else 0 if hold < 0 else frame
                rng = np.random.default_rng((int(self.p["id"][i]) * 7919 + stamp) & 0x7FFFFFFF)
                j = np.zeros((k + 2, 3))
                j[1:-1] = noise["range"](self.et, k, rng)
                side = _unit(np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])[None])[0]
                j = j[:, :1] * axis + j[:, 1:2] * side + j[:, 2:3] * np.cross(side, axis)
                c = c + np.stack([np.interp(u * (k + 1), np.arange(k + 2), j[:, q]) for q in range(3)], 1)
            dist = float(np.linalg.norm(z - a))
            tiles = dist / t["tiling"] if t.get("tiling") else 1.0
            rows.append({"f": np.full(n, frame, np.int32), "pos": c, "tan": _unit(np.gradient(c, axis=0)), "width": np.full(n, self.p["size"][i, 0] * s[0]),
                         "u": np.stack([u * tiles, u], 1), "col": np.repeat(b["col"][i:i + 1], n, 0), "dyn": np.repeat(b["dyn"][i:i + 1], n, 0), "strip": np.full(n, i, np.int32)})
        return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]} if rows else None

    def _ribbon(self, frame, b, s, M):
        t = self.spec["type"]
        rows = []
        for trail in np.unique(self.p["trail"]):
            i = np.flatnonzero(self.p["trail"] == trail)
            i = i[np.argsort(self.p["birth"][i], kind="stable")][-int(t.get("max_particles", 500)):]
            if len(i) < 2:
                continue
            c = b["pos"][i]
            w = self.p["size"][i, 0] * s[0]
            step = max(t.get("step", 15.0), 1.0)
            seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
            k = np.clip(np.ceil(seg / step), 1, 12).astype(int) if t.get("step") else np.ones(len(seg), int)
            u = np.concatenate([[0.0], *(np.arange(1, q + 1) / q + j for j, q in enumerate(k))])
            j = np.minimum(u.astype(int), len(c) - 2)
            a = (u - j)[:, None]
            tan = np.gradient(c, axis=0)
            h = (2 * a ** 3 - 3 * a ** 2 + 1) * c[j] + (a ** 3 - 2 * a ** 2 + a) * tan[j] + (3 * a ** 2 - 2 * a ** 3) * c[j + 1] + (a ** 3 - a ** 2) * tan[j + 1]
            mix = lambda v: v[i][j] * (1 - a if v.ndim > 1 else 1 - a[:, 0]) + v[i][j + 1] * (a if v.ndim > 1 else a[:, 0])
            dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))])
            # First set: 0 at the newest end, 1 at the oldest. Second set: repeats along the way travelled.
            u1, tile = 1 - u / (len(c) - 1), t.get("tiling", 0.0)
            far = self.trail_state.get(int(trail), {}).get("far", 0.0)
            u2 = (far - (dist[-1] - dist)) / tile if tile > 0 else u1
            rows.append({"f": np.full(len(h), frame, np.int32), "pos": h, "tan": _unit(np.gradient(h, axis=0)), "width": mix(self.p["size"][:, 0]) * s[0],
                         "u": np.stack([u1, u2], 1), "col": mix(b["col"]), "dyn": mix(b["dyn"]), "strip": np.full(len(h), int(trail), np.int32)})
        return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]} if rows else None


def simulate(system, duration, motion=None, params=None, seed=1, ground=None, stop=None, warmup=True, matrix=None):
    """Bake ``system`` for ``duration`` seconds.

    ``motion(t)`` returns the emitter's row-vector matrix in game space; without
    it the emitter rests at ``matrix`` or the origin. ``stop``: time the emitter
    is switched off, as when the player releases the boost button, or a function
    of the time that tells whether it is on."""
    params = {k.lower(): v for k, v in (params or {}).items()}
    fixed = np.eye(4) if matrix is None else np.asarray(matrix, float)
    motion = motion or (lambda t: fixed)
    ems = [Emitter(e, params, seed * 1000 + i) for i, e in enumerate(system["emitters"])]
    world = {e.name: e for e in reversed(ems)}
    if ground is not None:
        world["*ground"] = float(ground)
    dt, frames = 1.0 / RATE, int(round(duration * RATE))
    out = [[] for _ in ems]
    warm = int(system.get("warmup", 0.0) * RATE) if warmup else 0
    prev = motion(0.0)
    for f in range(-warm, frames):
        now = motion(max(f, 0) * dt)
        on = stop is None or (stop(f * dt) if callable(stop) else f * dt < stop)
        for e in ems:
            e.step(dt, now, prev, world, on)
        _events(ems, now, prev, world)
        if f >= 0:
            for k, e in enumerate(ems):
                d = e.picture(f, now)
                if d is not None:
                    out[k].append(d)
        prev = now
    baked = []
    for e, rows in zip(ems, out):
        if not rows:
            continue
        d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        baked.append(_export(e, d))
    return baked


def _events(ems, M, M0, world):
    fired = [x for e in ems for x in e.events]
    if not fired:
        return
    for e in ems:
        for m in e.mods:
            if m["t"] != "EventReceiverSpawn":
                continue
            for kind, name, pos, vel in fired:
                if name == m["event"] and (m["kind"] == "any" or kind == m["kind"]):
                    n = int(round(float(m["count"].one(0.0, e.rng)[0])))
                    if n > 0:
                        v = vel * m["vscale"].one(0.0, e.rng) if m.get("velocity") else None
                        e.spawn(min(n, 500), np.zeros(min(n, 500)), np.ones(min(n, 500)), M, M0, world, base=np.repeat(pos[None], min(n, 500), 0), vel=v)


def _export(e, d):
    """Game space to export space."""
    r = {"name": e.name, "kind": e.kind, "f": d["f"], "pos": (d["pos"] * _FLIP * 0.01).astype(np.float32),
         "col": d["col"].astype(np.float32), "dyn": d["dyn"].astype(np.float32), "spec": e.spec}
    if e.kind == "trail":
        r.update(tan=(d["tan"] * _FLIP).astype(np.float32), width=(d["width"] * 0.01).astype(np.float32), u=d["u"].astype(np.float32), strip=d["strip"])
        return r
    r.update(cam=(d["cam"] * 0.01).astype(np.float32), id=d["id"])
    if e.kind == "mesh":
        a = np.swapaxes(d["axes"], 1, 2) * _FLIP[:, None] * _FLIP          # column vectors
        r.update(scale=d["scale"].astype(np.float32), axes=a.astype(np.float32), face=d["face"].astype(np.int32), a1=_unit(d["a1"] * _FLIP).astype(np.float32))
        return r
    cols, rows = e.rq.get("sub", [1, 1])
    total = max(cols * rows, 1)
    i = np.clip(np.floor(d["sub"] + 1e-4), 0, total - 1).astype(int) if total > 1 else np.zeros(len(d["f"]), int)
    r["rect"] = np.stack([(i % cols) / cols, (i // cols) / rows, np.full(len(i), 1 / cols), np.full(len(i), 1 / rows)], 1).astype(np.float32)
    r.update(size=(d["size"] * 0.01).astype(np.float32), rot=d["rot"].astype(np.float32), face=d["face"].astype(np.int32),
             a1=_unit(d["a1"] * _FLIP).astype(np.float32), a2=(d["a2"] * _FLIP).astype(np.float32))
    return r


DRIVE = 6.0          # seconds of driving that are repeated


def driven(system, speed, base, params=None, seed=1, lead=1.5):
    """An effect on something that moves at ``speed`` (cm/s, game space), seen from
    that thing. The first ``lead`` seconds only fill the trail and are dropped."""
    v = np.asarray(speed, float)

    def motion(t):
        m = base.copy()
        m[3, :3] = v * t
        return m
    out, skip = [], int(lead * RATE)
    for b in simulate(system, DRIVE + lead, motion, params, seed):
        keep = b["f"] >= skip
        if not keep.any():
            continue
        n = len(keep)
        b = {k: x[keep] if isinstance(x, np.ndarray) and len(x) == n else x for k, x in b.items()}
        b["pos"] = b["pos"] - (b["f"] / RATE)[:, None].astype(np.float32) * (v * _FLIP * 0.01).astype(np.float32)
        b["f"] = b["f"] - skip
        out.append(b)
    return out


def ambient(doc, seconds=10.0, most=240000, log=lambda f: None):
    """Bake every placed effect of an exported scene once per distinct setup.

    Yields ``(emitters, frames, [(effect, matrix)])``; the matrix (export space,
    column vectors) carries the shared simulation to each effect's place."""
    groups = {}
    timeline = doc.get("timeline")
    for e in doc.get("effects", []):
        m = np.array(e["matrix"], float)
        k = e["system"], repr(sorted(e.get("params", {}).items())), np.round(m[:3, :3], 4).tobytes(), e.get("delay", 0.0), e.get("stop"), e.get("ground"), tuple(e.get("speed") or ())
        groups.setdefault(k, []).append((e, m))
    for i, (k, items) in enumerate(groups.items()):
        log(i / len(groups))
        e, m = items[0]
        base = m.copy()
        base[3, :3] = 0
        s = doc["systems"][k[0]]
        if k[6]:
            out, frames = driven(s, k[6], base, e.get("params"), i + 1), int(DRIVE * RATE)
        elif timeline:
            out = simulate(s, max(timeline - k[3], 0.1), params=e.get("params"), matrix=base, stop=k[4], ground=k[5], seed=i + 1)
            frames = int(round(timeline * RATE))
            for b in out:
                b["f"] = b["f"] + int(round(k[3] * RATE))
        else:
            probe = simulate(s, 0.5, params=e.get("params"), matrix=base, seed=i + 1)
            load = sum(len(b["f"]) for b in probe) / 0.5
            t = min(seconds, max(most / max(load, 1), 2.0))
            out, frames = simulate(s, t, params=e.get("params"), matrix=base, seed=i + 1), int(round(t * RATE))
        places = []
        for e, m in items:
            x = np.eye(4)
            x[:3, 3] = m[3, :3] * _FLIP * 0.01
            places.append((e, x))
        yield out, frames, places


def length(system, params=None, limit=12.0):
    """Seconds until a one-shot effect has faded, 0 for one that never ends."""
    params, end, forever = {k.lower(): v for k, v in (params or {}).items()}, 0.0, False
    for e in system["emitters"]:
        r = e["required"]
        life = 0.0
        for m in e["modules"]:
            if m["t"] == "Lifetime":
                d = Dist(m.get("life"), 1, params)
                life += float(np.max(d.const if d.const is not None else (d.e if d.kind == "table" else d.v)))
        rate = Dist(e["spawn"].get("rate"), 1, params)
        spawns = (rate.const is None or rate.const[0] > 0) or e["spawn"].get("bursts") or any(m["t"] in ("SpawnPerUnit", "EventReceiverSpawn") for m in e["modules"])
        if not spawns:
            continue
        if not r.get("loops") or life <= 0:
            forever = forever or not r.get("loops")
            continue
        end = max(end, r.get("delay", 0) * (1 if r.get("delay_first") else r["loops"]) + r.get("duration", 1.0) * r["loops"] + life)
    return 0.0 if forever and end == 0 else min(end or limit, limit)
