"""Movement shared by the preview and Blender: moving actors and skinned poses."""
import math

import numpy as np


def _euler(e):
    cx, sx, cy, sy, cz, sz = (f(a) for a in e for f in (math.cos, math.sin))
    return np.array([[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], [-sy, cy * sx, cy * cx]])


def phase(d, t):
    """Time within a looping or one-shot movement."""
    t = max(t - d.get("start", 0.0), 0.0)
    return t % d["length"] if d.get("loop") else min(t, d["length"])


def mover(d, arrays, t):
    """4x4 matrix that carries things from their extracted place to where they are at ``t`` seconds."""
    m = np.eye(4)
    rest = np.array(d["rest"], float).reshape(4, 4)
    if d["type"] == "spin":
        m[:3, :3] = _euler([a + b * t for a, b in zip(d["euler"], d["rate"])])
        m[:3, 3] = rest[:3, 3]
    else:
        k = arrays[d["key"]]
        f = phase(d, t) / d["length"] * (len(k) - 1)
        i = min(int(f), len(k) - 2) if len(k) > 1 else 0
        a = k[i].reshape(3, 4)
        m[:3] = a + (k[min(i + 1, len(k) - 1)].reshape(3, 4) - a) * (f - i)
    return m @ np.linalg.inv(rest)


def skin(a, matrices):
    """Positions, normals and tangents of a mesh under (bones, 3, 4) matrices."""
    m = np.einsum("nk,nkij->nij", a["we"], matrices[a["bo"]])
    co = np.einsum("nij,nj->ni", m[:, :, :3], a["co"]) + m[:, :, 3]
    no = np.einsum("nij,nj->ni", m[:, :, :3], a["no"])
    ta = np.einsum("nij,nj->ni", m[:, :, :3], a["ta"][:, :3])
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    return co.astype(np.float32), unit(no).astype(np.float32), unit(ta).astype(np.float32)


# -- vehicles ----------------------------------------------------------------
def shown(state, now):
    """Whether something with ``state`` ("boost", "boost|supersonic", "boost&supersonic") shows while ``now`` holds."""
    if not state:
        return True
    return all(s in now for s in state.split("&")) if "&" in state else any(s in now for s in state.split("|"))


def parts(car, arrays, since):
    """{bone: 4x4 turn} of flaps, wings and body animations, and a value that changes when they move.

    ``since(state)``: seconds for which a state has been holding, or None."""
    out, stamp = {}, []
    for m in car.get("moves", ()):
        t = since(m["state"])
        if t is None or m["key"] not in arrays:
            continue
        f, a = int(t * m["fps"]), arrays[m["key"]]
        if f > m["start"]:
            f = m["start"] + (f - m["start"]) % m["loop"] if m["loop"] else m["start"]
        f = min(f, len(a) - 1)
        stamp.append((m["key"], f))
        for b, x in zip(m["bones"], a[f]):
            y = np.eye(4)
            y[:3] = x
            out[b] = out[b] @ y if b in out else y
    return out, stamp


def _about(axis, angle, at):
    """Rotation about a line through ``at``."""
    a = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-9)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    m[:3, 3] = np.asarray(at) - m[:3, :3] @ np.asarray(at)
    return m


def _turn(a, b):
    """Smallest rotation (3x3) from direction ``a`` to ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def wheel_bones(skeleton, car):
    """{wheel: (suspension bone, steering bone or None, wheel bone)} as skeleton indices."""
    at, out = {b["name"]: i for i, b in enumerate(skeleton)}, {}
    for w, d in car["wheels"].items():
        disc = at.get(d["bone"])
        if disc is None:
            continue
        up, i = [], skeleton[disc]["parent"]
        while i >= 0:
            up.append(i)
            i = skeleton[i]["parent"]
        find = lambda word: next((i for i in up if word in skeleton[i]["name"].lower()), None)
        out[w] = find("wheeltranslation"), find("pivot"), disc
    return out


def car_pose(skeleton, car, place, c):
    """How far every bone moves things from their rest place, as world 4x4 matrices.

    ``place`` is the body's matrix. ``c``: steer, pitch, lean (radians), height (m),
    suspension {wheel: m}, roll {wheel: radians}, parts {bone: 4x4} from :func:`parts`."""
    rest = [place @ np.array(b["rest"], float).reshape(4, 4) for b in skeleton]
    wheels, own = wheel_bones(skeleton, car), {}
    chassis = next((i for i, b in enumerate(skeleton) if b["name"].lower() == "chassis_jnt"), None)
    if chassis is not None:
        p = np.mean([w["center"] for w in car["wheels"].values()], 0) if car["wheels"] else rest[chassis][:3, 3]
        m = _about((1, 0, 0), c.get("lean", 0.0), p) @ _about((0, 1, 0), c.get("pitch", 0.0), p)
        m[2, 3] += c.get("height", 0.0)
        own[chassis] = m
    for w, (up, pivot, disc) in wheels.items():
        t = np.eye(4)
        t[2, 3] = c.get("suspension", {}).get(w, 0.0)
        i = disc if up is None else up
        own[i] = t
        if pivot is not None:
            own[pivot] = own.get(pivot, np.eye(4)) @ _about((0, 0, 1), c.get("steer", 0.0) * car.get("steer_scale", 1.0), rest[pivot][:3, 3])
        own[disc] = own.get(disc, np.eye(4)) @ _about((0, 1, 0), c.get("roll", {}).get(w, 0.0), rest[disc][:3, 3])
    if c.get("parts"):
        back = np.linalg.inv(place)
        for i, b in enumerate(skeleton):
            if b["name"] in c["parts"]:
                own[i] = own.get(i, np.eye(4)) @ place @ c["parts"][b["name"]] @ back
    out = []
    for i, b in enumerate(skeleton):          # parents come first
        m = out[b["parent"]] if b["parent"] >= 0 else np.eye(4)
        out.append(m @ own[i] if i in own else m.copy())
    index = {b["name"]: i for i, b in enumerate(skeleton)}
    pos = lambda i: (out[i] @ rest[i])[:3, 3]
    turned = []
    for k in car.get("lookat", []):           # shock absorbers and drive shafts
        i, j = index.get(k["bone"]), index.get(k["target"])
        if i is None or j is None:
            continue
        a, b = out[i][:3, :3] @ (rest[j][:3, 3] - rest[i][:3, 3]), pos(j) - pos(i)
        if np.linalg.norm(a) > 1e-4 and np.linalg.norm(b) > 1e-4:
            m = np.eye(4)
            m[:3, :3] = _turn(a, b)
            m[:3, 3] = pos(i) - m[:3, :3] @ pos(i)
            turned.append((i, m @ out[i]))
    for i, m in turned:
        out[i] = m
    return {b["name"]: m for b, m in zip(skeleton, out)}
