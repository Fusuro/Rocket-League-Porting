"""Flattens each material to plain colour textures for formats that cannot hold
shader graphs (FBX, OBJ, glTF). View-dependent and world-space effects are
evaluated once, for a surface seen from the front, so this is an approximation."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from ..shader.evaluate import evaluate
from .bundle import safe_name
from .images import shrink
from .unwrap import unwrap

VERSION = 16
# Inputs of a surface at the arena centre, facing the viewer.
NEUTRAL = {"TEXCOORD10": (1, 0, 0, 0), "TEXCOORD11": (0, 0, 1, 1), "COLOR0": (1, 1, 1, 1), "TEXCOORD6": (0, 0, 1, 1), "TEXCOORD5": (0, 0, 0, 1), "RELPOS": (0, 0, -1000, 1), "CAMERA": (0, 0, 1000, 1), "CAMFWD": (0, 0, -1, 0),
           "TEXCOORD4": (0, 0, 0, 1), "TEXCOORD2": (1, 1, 1, 1), "TEXCOORD3": (1, 1, 1, 1), "SV_ISFRONTFACE0": (1,) * 4, "DEPTH": (1000,) * 4}


class Sampler:
    """Bilinear lookups in the exported textures, in linear light."""

    def __init__(self, folder: str, textures: dict, limit: int):
        self.folder, self.info, self.limit, self.cache = folder, textures, limit, {}

    def load(self, key: str):
        if key not in self.cache:
            t = self.info.get(key, {})
            a = None
            if t.get("file", "").endswith(".png"):
                with Image.open(os.path.join(self.folder, t["file"])) as im:
                    if max(im.size) > self.limit:
                        s = self.limit / max(im.size)
                        im = shrink(im, round(im.width * s), round(im.height * s))
                    a = np.asarray(im.convert("RGBA"), np.float32) / 255
                if t.get("srgb"):
                    a = np.dstack([np.where(a[..., :3] <= 0.04045, a[..., :3] / 12.92, ((a[..., :3] + 0.055) / 1.055) ** 2.4), a[..., 3]])
            self.cache[key] = a
        return self.cache[key]

    def __call__(self, kind, key, uv):
        a = self.load(key)
        if a is None:
            return np.array([0, 0, 0, 1], np.float32)
        if kind == "cube":
            return a.reshape(-1, 4).mean(0)
        h, w = a.shape[:2]
        x, y = (np.nan_to_num(np.asarray(c, np.float32)) for c in uv[:2])
        mode = self.info[key].get("address", ["wrap", "wrap"])

        def index(v, n, how):
            v = np.clip(v, -1e6, 1e6) * n - 0.5
            i = np.floor(v)
            f = v - i
            i = i.astype(np.int64)

            def fold(j):
                if how == "clamp":
                    return np.clip(j, 0, n - 1)
                if how == "mirror":
                    j = j % (2 * n)
                    return np.where(j >= n, 2 * n - 1 - j, j)
                return j % n
            return fold(i), fold(i + 1), f[..., None]
        x0, x1, fx = index(x, w, mode[0])
        y0, y1, fy = index(y, h, mode[1])
        flat = a.reshape(-1, 4)           # np.take lets other threads run, plain indexing does not
        pick = lambda j, i: np.take(flat, j * w + i, axis=0)
        top = pick(y0, x0)
        top += (pick(y0, x1) - top) * fx
        low = pick(y1, x0)
        low += (pick(y1, x1) - low) * fx
        top += (low - top) * fy
        return top


def bake(scene_json: str, size: int = 1024, progress=lambda f, m: None, objects=None, log=lambda level, m: None) -> dict:
    """Write ``textures/baked`` next to the scene; returns its index."""
    folder = os.path.dirname(os.path.abspath(scene_json))
    index = os.path.join(folder, "textures", "baked", "index.json")
    with open(scene_json, encoding="utf-8") as f:
        doc = json.load(f)
    only = set(objects or ())
    stamp = [VERSION, size, doc["created"], sorted(only)]
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            old = json.load(f)
        if old["stamp"] == stamp:
            return old
    os.makedirs(os.path.dirname(index), exist_ok=True)
    sampler = Sampler(folder, doc["textures"], size)
    team = [[np.float32(c) for c in pal] for pal in doc["team_colors"]]
    used = {p for o in doc["objects"] if o["id"] in only for p in o["materials"]} if only else set(doc["materials"])
    jobs = [(p, m, 0) for p, m in doc["materials"].items() if m["source"] == "shader" and p in used]
    # The two team colours meet at the centre line, so each half gets its own copy.
    jobs += [(p + key, m, side) for p, m, _ in jobs if _two_teams(m) for key, side in (("|+", 1), ("|-", -1))]

    # Props that fade in and out are pictured in the middle of the time they are shown.
    when = {p: sum(o.get("show") or (0, doc["timeline"])) / 2 for o in doc["objects"] for p in o["materials"]} if doc.get("timeline") else {}

    def evaluate_rows(m, n_rows, n_cols, inputs_for):
        """Evaluate a material in strips; ``inputs_for(y0, y1)`` supplies the inputs."""
        lit = "diffuse" in m["outputs"]
        color, glow = [], []
        for y0 in range(0, n_rows, 64):
            y1 = min(n_rows, y0 + 64)
            shape = y1 - y0, n_cols
            given = inputs_for(y0, y1)

            def inp(name, c):
                if (name, c) in given:
                    return given[name, c]
                if name.startswith("TEAM"):
                    return team[int(name[4])][0 if name.endswith("A") else 1][min(c, 2)]
                return np.float32(NEUTRAL.get(name, (0, 0, 0, 0))[c])
            out = evaluate(m["nodes"], {k: x for k, x in m["outputs"].items() if k in ("diffuse", "emissive", "alpha", "mask")}, inp, sampler)
            full = lambda x: np.broadcast_to(x, shape)
            al = full(out["mask"][0]) if "mask" in out else full(out["alpha"][0]) if m["blend"] == "BLEND_Translucent" else np.ones(shape, np.float32)
            rgb = np.clip(np.stack([full(x) for x in out["diffuse" if lit else "emissive"]], -1), 0, None)
            if m["blend"] == "BLEND_Additive":        # light added on top: brightness becomes opacity
                al = np.clip(rgb.max(-1), 0, 1)
                rgb = rgb / np.maximum(al, 1e-4)[..., None]
            color.append(np.dstack([rgb, al]))
            if lit:
                glow.append(np.stack([full(x) for x in out["emissive"]] + [np.ones(shape, np.float32)], -1))
        return {"color": np.concatenate(color), **({"emissive": np.concatenate(glow)} if lit else {})}

    fx, looks = _particles(doc, folder, sampler) if any(e for e in doc.get("effects", ())) else ({}, {})

    def write(parts, label):
        files = {}
        for slot, a in parts.items():
            a = np.clip(a, 0, None)
            if slot == "emissive" and a[..., :3].max() < 0.004:
                continue
            seen = a[..., :3][a[..., 3] > 0.02] if slot == "color" else a[..., :3]          # colours nobody can see do not count
            scale = max(1.0, float(np.percentile(seen if seen.size else a[..., :3], 99.5)))      # keep bright emission in the strength
            rgb = np.clip(a[..., :3] / scale, 0, 1)
            rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.maximum(rgb, 1e-9) ** (1 / 2.4) - 0.055)
            img = (np.dstack([rgb, np.clip(a[..., 3], 0, 1)]) * 255 + 0.5).astype(np.uint8)
            if (img == img[0, 0]).all():
                img = img[:4, :4]
            name = f"textures/baked/{safe_name(label)}_{slot}.png"
            alpha = bool((img[..., 3] < 250).any())
            Image.fromarray(img if alpha else img[..., :3]).save(os.path.join(folder, name), compress_level=1)
            files[slot] = {"file": name, "strength": round(scale, 3), "alpha": alpha}
        return files

    try:
        from ..gl.bake import Baker
        gpu = Baker(folder, doc, size)
    except Exception as ex:           # no usable graphics driver
        log("info", f"Baking on the processor, no OpenGL 4.3: {ex}")
        gpu = None
        for _, m, _ in jobs:
            for t in m["textures"]:
                sampler.load(t)

    def around(m, h, w, rows):
        """Opacity that depends on the angle it is seen from: the average around a round shape."""
        total = None
        for deg in (10, 30, 50, 70):
            tilt = {("TEXCOORD6", 0): np.float32(np.sin(np.radians(deg))), ("TEXCOORD6", 1): np.float32(0), ("TEXCOORD6", 2): np.float32(np.cos(np.radians(deg)))}
            part = {s: np.nan_to_num(a) for s, a in evaluate_rows(m, h, w, lambda y0, y1: {**rows(y0, y1), **tilt}).items()}
            al = np.clip(part["color"][..., 3:], 0, 1)
            part = {s: np.dstack([a[..., :3] * al, al]) for s, a in part.items()}
            total = part if total is None else {s: total[s] + a for s, a in part.items()}
        return {s: np.dstack([a[..., :3] / np.maximum(a[..., 3:], 1e-5), a[..., 3] / 4]) for s, a in total.items()}

    def one(job):
        path, m, side = job
        if path in looks:                           # seen on particles: with their own colours and parameters
            side, refs, more = looks[path]
            res = [doc["textures"][n[1]].get("out_width", 256) for n in m["nodes"] if n[0] == "tex" and n[1] in doc["textures"]]
            n = max(int(min(size, max(res, default=128), 1024)) // (1 if side == 1 else 2 if side < 4 else 4), 64)
            u = np.broadcast_to((np.arange(n, dtype=np.float32) + 0.5) / n, (n, n))
            sheet = None
            for k, (col, dyn) in enumerate(refs):
                def grid(y0, y1):
                    v = np.broadcast_to(((np.arange(y0, y1, dtype=np.float32) + 0.5) / n)[:, None], (y1 - y0, n))
                    return {("TEXCOORD0", 0): u[y0:y1], ("TEXCOORD0", 1): v, ("TEXCOORD0", 2): u[y0:y1], ("TEXCOORD0", 3): v,
                            **{("PCOLOR", c): np.float32(col[c]) for c in range(4)}, **{("PDYN", c): np.float32(dyn[c]) for c in range(4)}}
                one = evaluate_rows(m, n, n, grid)
                if sheet is None:
                    sheet = {s: np.zeros((n * side, n * side, 4), np.float32) for s in one}
                y, x = k // side * n, k % side * n
                for s, a in one.items():
                    sheet[s][y:y + n, x:x + n] = np.nan_to_num(a)
            parts = {s: a * np.float32((more[0],) * 3 + (more[1] if s == "color" else 1.0,)) for s, a in sheet.items()}
            return path, (m["name"], parts)
        label = m["name"] + {0: "", 1: "_side1", -1: "_side2"}[side]
        res = [doc["textures"][n[1]].get("out_width", 256) for n in m["nodes"] if n[0] == "tex" and n[1] in doc["textures"]]
        n = int(min(size, max(res, default=16)))
        facing = m["blend"] == "BLEND_Translucent" and any(k == "TEXCOORD6" for k, _ in _inputs(m, ("alpha",)))
        fades = path in when and ("TIME", 0) in _inputs(m, tuple(m["outputs"]))
        if gpu and not facing and not fades:
            return path, (label, gpu.draw(m, n, n, matrix=[1e-3, 0, 0, 0, 0, 1e-3, 0, 20.0 * side, 0, 0, 1e-3, 0, 0, 0, 0, 1]))
        u = np.broadcast_to((np.arange(n, dtype=np.float32) + 0.5) / n, (n, n))

        def rows(y0, y1):
            v = np.broadcast_to(((np.arange(y0, y1, dtype=np.float32) + 0.5) / n)[:, None], (y1 - y0, n))
            return {("TEXCOORD0", 0): u[y0:y1], ("TEXCOORD0", 1): v, ("TEXCOORD0", 2): u[y0:y1], ("TEXCOORD0", 3): v, ("TEXCOORD5", 1): np.float32(-2000 * side), ("TIME", 0): np.float32(when.get(path, 0))}
        if not facing:
            return path, (label, evaluate_rows(m, n, n, rows))
        return path, (label, around(m, n, n, rows))

    def flat(job):
        """Ground meshes whose pattern depends on the position in the arena."""
        o, mesh, slot, m = job
        own = (o["mesh"], slot) in layouts
        with np.load(os.path.join(folder, mesh["file"])) as z:
            a = {k: z[k] for k in z.files}
        inputs = _inputs(m, COLOURS)
        facing = own and m["blend"] == "BLEND_Translucent" and any(k == "TEXCOORD6" for k, _ in inputs)
        cpu = not gpu or facing or own and ("TIME", 0) in inputs and bool(when)
        lo, hi = a["co"][:, :2].min(0), a["co"][:, :2].max(0)
        span = np.maximum(hi - lo, 1e-3)
        w, h = np.maximum(8, np.round(span / span.max() * min(size * 2, span.max() / 0.04))).astype(int)   # 4 cm per pixel
        first = [(f, c) for f, c, s in a["sec"] if s == slot]
        tris = np.concatenate([a["ix"][f:f + c] for f, c in first])
        key, label = f"{o['id']}:{slot}", f"{o['name']}_{o['id']}_{slot}_{m['name']}"
        if own:                                    # every corner on its own, at its place in the new unwrap
            place = layouts[o["mesh"], slot].reshape(-1, 2)
            a = {k: v[tris.ravel()] for k, v in a.items() if len(v) == len(a["co"]) and k not in ("ix", "sec")}
            a["uv3"], tris = place, np.arange(len(place)).reshape(-1, 3)
            w = h = min(size, 512) if cpu else min(size * 2, 2048)
            if not cpu:
                return key, (label, gpu.draw(m, w, h, a, o["matrix"], tris, own=True))
        elif gpu:
            return key, (label, gpu.draw(m, int(w), int(h), a, o["matrix"], tris, (*map(float, lo), *map(float, span))))
        mw = np.array(o["matrix"], np.float32).reshape(4, 4)
        world = (a["co"] @ mw[:3, :3].T + mw[:3, 3]) * (100, -100, 100)
        flip = lambda x: x * (1, -1, 1)
        nw = flip(a["no"] @ mw[:3, :3].T)
        tw = flip(a["ta"][:, :3] @ mw[:3, :3].T)
        nw, tw = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6) for x in (nw, tw))
        sign = a["ta"][:, 3] * np.sign(np.linalg.det(mw[:3, :3]))
        bw = np.cross(nw, tw) * sign[:, None]
        col = a["col"] / 255 if "col" in a else np.ones((len(world), 4))
        uv = [a.get(f"uv{k}", a["uv0"]) for k in range(2)]
        attr = np.column_stack([uv[0], uv[1], world, col, tw, bw, nw, sign]).astype(np.float32)
        who = raster((a["uv3"] if own else (a["co"][:, :2] - lo) / span)[tris] * (w, h), w, h)
        keys = [("TEXCOORD0", 0), ("TEXCOORD0", 1), ("TEXCOORD0", 2), ("TEXCOORD0", 3), ("TEXCOORD5", 0), ("TEXCOORD5", 1), ("TEXCOORD5", 2),
                ("COLOR0", 0), ("COLOR0", 1), ("COLOR0", 2), ("COLOR0", 3), ("TEXCOORD10", 0), None, ("TEXCOORD11", 0), ("TEXCOORD10", 1), None,
                ("TEXCOORD11", 1), ("TEXCOORD10", 2), None, ("TEXCOORD11", 2), ("TEXCOORD11", 3)]
        tri, b1, b2 = who

        def rows(y0, y1):
            t = tri[y0:y1]
            corner = np.take(tris, np.maximum(t, 0), axis=0)
            q = np.take(attr, corner[..., 0], axis=0) * (1 - b1[y0:y1] - b2[y0:y1])[..., None]
            for c, b in ((1, b1), (2, b2)):
                q += np.take(attr, corner[..., c], axis=0) * b[y0:y1][..., None]
            return {**{k: q[..., i] for i, k in enumerate(keys) if k}, ("TIME", 0): np.float32(when.get(m["path"], 0))}
        return key, (label, around(m, h, w, rows) if facing else evaluate_rows(m, h, w, rows))
    out, special = {}, {}
    flats = []
    for o in doc["objects"]:
        me = doc["meshes"][o["mesh"]]
        _, _, _, bx, by, bz, _ = me["bounds"]
        if (only and o["id"] not in only) or o["hidden"] or bz > 0.05 * max(bx, by) or max(bx, by) < 4 or o.get("instances"):
            continue
        for slot, p in enumerate(o["materials"]):
            m = doc["materials"].get(p)
            if m and m["source"] == "shader" and any(n[0] == "in" and n[1] == "TEXCOORD5" and n[2] < 2 for n in m["nodes"]):
                flats.append((bx * by, len(flats), o, me, slot, m))
    flats = [f[2:] for f in sorted(flats, reverse=True)[:60]]
    layouts, same, whole = {}, {}, {}
    for o in doc["objects"] if doc.get("kind") else ():
        if (only and o["id"] not in only) or o["hidden"]:
            continue
        me = doc["meshes"][o["mesh"]]
        todo = [(slot, doc["materials"][p]) for slot, p in enumerate(o["materials"]) if doc["materials"].get(p, {}).get("source") == "shader"]
        with np.load(os.path.join(folder, me["file"])) as z:
            two = "uv1" in z.files and np.abs(z["uv1"] - z["uv0"]).max() > 1e-3
            shaded = "col" in z.files and np.ptp(z["col"], axis=0).max() > 2
            for slot, m in todo:
                ins = _inputs(m, COLOURS)
                if not (two and any(k == "TEXCOORD0" and c > 1 for k, c in ins) or shaded and m["blend"] in ("BLEND_Translucent", "BLEND_Additive") and any(k == "COLOR0" for k, _ in ins)):
                    continue
                key = o["mesh"], slot, m["path"]
                if key in same:
                    same[key].append(f"{o['id']}:{slot}")
                    continue
                same[key] = [f"{o['id']}:{slot}"]
                flats.append((o, me, slot, m))
                if key[:2] not in layouts:
                    mask = np.zeros(len(z["ix"]), bool)
                    for f, c, s in z["sec"]:
                        mask[f:f + c] |= s == slot
                    # In the order of the sections, as the triangles are drawn.
                    layouts[key[:2]] = unwrap(z["co"], z["uv0"], z["ix"][mask], min(size, 512) if m["blend"] != "BLEND_Opaque" else min(size * 2, 2048))
                    whole.setdefault(o["mesh"], np.zeros((len(mask), 3, 2), np.float32))[mask] = layouts[key[:2]]
    if whole:
        np.savez_compressed(os.path.join(os.path.dirname(index), "layout.npz"), names=np.array(list(whole)), **{f"t{i}": x for i, x in enumerate(whole.values())})
    total, step = len(jobs) + len(flats), 0
    with ThreadPoolExecutor(8) as ex:
        for work, items, target, text in ((one, jobs, out, "Baking plain material colours"), (flat, flats, special, "Baking the ground")):
            saved = []
            # The graphics context belongs to this thread; images are written by the others.
            # Particle materials are worked out by the processor either way.
            for key, (label, parts) in map(work, items) if gpu else ex.map(work, items):
                saved.append((key, ex.submit(write, parts, label)))
                step += 1
                progress(step / total, text)
                if len(saved) > 12:
                    saved[-12][1].result()
            for key, job in saved:
                target[key] = job.result()
    for ids in same.values():
        special.update({k: special[ids[0]] for k in ids[1:]})
    tint = _tints(doc, folder, only, team)
    if fx:
        np.savez(os.path.join(os.path.dirname(index), "fx.npz"), names=np.array(list(fx)), **{f"t{i}": a for i, a in enumerate(fx.values())})
    result = {"stamp": stamp, "materials": out, "objects": special, "tint": tint, "layout": bool(whole)}
    with open(index, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return result


def _particles(doc: dict, folder: str, sampler) -> tuple:
    """What particle colours and parameters do to a material.

    Returns ({material: one row per (colour, parameters) seen: those 8 numbers, 4 factors up to 1, picture cell of 3},
    {material: (cells per side, [(colour, parameters)], (peak brightness, peak alpha))}).
    One picture is enough when the parameters only change brightness or opacity. Where they move or
    reshape the pattern, the picture becomes a sheet of its phases and every particle points at one."""
    from ..gl.shared import cascade
    groups, fits = {}, {}
    for emitters, _, _ in cascade.ambient(doc):
        for b in emitters:
            mats = [k for k in b["spec"].get("materials") or [] if k]
            if len(b["f"]) and mats and doc["materials"].get(mats[0], {}).get("source") == "shader":
                groups.setdefault(mats[0], []).append(np.column_stack([b["col"], b["dyn"]]).astype(np.float32))
                inside = b["kind"] == "sprite"
                if b["kind"] == "mesh" and b["spec"]["type"]["mesh"] in doc["meshes"]:
                    with np.load(os.path.join(folder, doc["meshes"][b["spec"]["type"]["mesh"]]["file"])) as z:
                        inside = z["uv0"].min() > -0.01 and z["uv0"].max() < 1.01
                fits[mats[0]] = fits.get(mats[0], True) and bool(inside)
    out, looks = {}, {}
    side = (np.arange(16, dtype=np.float32) + 0.5) / 16
    gu, gv = (x.ravel()[None] for x in np.meshgrid(side, side))
    for path, items in groups.items():
        m = doc["materials"][path]
        rows = np.concatenate(items)
        for steps in (64, 24, 10, 4):               # few enough different ones to work out
            span = np.maximum(np.abs(rows).max(0), 1e-3)
            kinds, back = np.unique(np.round(rows / span * steps).astype(np.int32), axis=0, return_inverse=True)
            if len(kinds) <= 2000:
                break
        kinds, back = (kinds / steps * span).astype(np.float32), back.ravel()
        parts = []
        for i in range(0, len(kinds), 400):
            part = kinds[i:i + 400]

            def inp(name, c, part=part):
                if name in ("PCOLOR", "PDYN"):
                    return part[:, c + 4 * (name == "PDYN"), None]
                if name == "TEXCOORD0":
                    return gu if c in (0, 2) else gv
                if name.startswith("TEAM"):
                    return np.float32(doc["team_colors"][int(name[4])][0 if name.endswith("A") else 1][min(c, 2)])
                return np.float32(NEUTRAL.get(name, (0, 0, 0, 0))[c])
            key = "diffuse" if "diffuse" in m["outputs"] else "emissive"
            v = evaluate(m["nodes"], {x: y for x, y in m["outputs"].items() if x in (key, "alpha", "mask")}, inp, sampler)
            full = lambda x: np.nan_to_num(np.broadcast_to(x, (len(part), gu.size)))
            rgb = np.clip(np.stack([full(x) for x in v[key]], -1), 0, 1e3)
            if m["blend"] == "BLEND_Additive":
                a = np.clip(rgb.max(-1), 0, 1)
                rgb = rgb / np.maximum(a, 1e-4)[..., None]
            else:
                a = np.clip(full(v["mask"][0]) if "mask" in v else full(v["alpha"][0]) if m["blend"] == "BLEND_Translucent" else np.ones_like(rgb[..., 0]), 0, 1)
            parts.append((rgb.astype(np.float32), a.astype(np.float32)))
        rgb, al = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
        mean = np.column_stack([(rgb * al[..., None]).sum(1) / np.maximum(al.sum(1), 1e-5)[:, None], al.mean(1)])
        weight = mean[:, 3] * (mean[:, :3].max(1) + 0.05) * np.bincount(back, minlength=len(kinds)) + 1e-9
        # Patterns without their overall strength, to see whether the parameters change more than that.
        shape = al * (rgb.max(-1) + 0.05)
        shape = shape / np.maximum(shape.sum(1, keepdims=True), 1e-6)
        picks = [int(weight.argmax())]
        gap = np.abs(shape - shape[picks[0]]).sum(1)
        cell = np.zeros(len(kinds), int)
        live = mean[:, 3] > 0.01 * max(float(mean[:, 3].max()), 1e-6)
        while fits[path] and len(picks) < 64:       # the phase least like the chosen ones comes next
            k = int(np.where(live, gap, 0).argmax())
            if not live[k] or gap[k] < 0.25:
                break
            d = np.abs(shape - shape[k]).sum(1)
            cell[d < gap] = len(picks)
            gap = np.minimum(gap, d)
            picks.append(k)
        n = int(np.ceil(np.sqrt(len(picks))))
        base = mean[picks][cell]
        f = mean / np.maximum(base, 1e-4)
        dark = base[:, :3] < 1e-3
        f[:, :3] = np.where(dark, np.where(mean[:, :3] < 1e-3, 1.0, 0.0), f[:, :3])
        f[:, 3] = np.where(mean[:, 3] < 1e-5, 0.0, f[:, 3])
        top = float(np.clip(np.quantile(f[live, :3].max(1), 0.98) if live.any() else 1, 1e-3, 50)), float(np.clip(np.quantile(f[live, 3], 0.98) if live.any() else 1, 1e-3, 20))
        f = np.clip(f / np.float32((top[0],) * 3 + (top[1],)), 0, 1).astype(np.float32)
        cells = np.stack([cell % n / n, cell // n / n, np.full(len(cell), 1 / n)], 1).astype(np.float32)
        looks[path] = n, [(kinds[k][:4], kinds[k][4:]) for k in picks], top
        out[path] = np.column_stack([kinds, f, cells])
    return out, looks


COLOURS = ("diffuse", "emissive", "alpha", "mask")


def _inputs(m: dict, outputs: tuple) -> set:
    """The (name, component) inputs that reach these outputs."""
    nodes, seen, found, todo = m["nodes"], set(), set(), [i for k in outputs for i in m["outputs"].get(k, ())]
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        n = nodes[i]
        if n[0] == "in":
            found.add((n[1], n[2]))
        todo += n[3:] if n[0] in ("tex", "cube") else [] if n[0] in ("c", "in") else n[1:]
    return found


def _painted(m: dict) -> bool:
    """Whether the vertex colours of a mesh reach the surface colour."""
    return m["source"] == "shader" and any(n == "COLOR0" and c < 3 for n, c in _inputs(m, ("diffuse",)))


def _two_teams(m: dict) -> bool:
    found = _inputs(m, ("diffuse", "emissive", "alpha"))
    return ("TEXCOORD5", 1) in found and len({n[:5] for n, _ in found if n.startswith("TEAM")}) == 2


def _tints(doc: dict, folder: str, only: set, team: list) -> dict:
    """Colours painted on the vertices, as a factor over the baked texture.

    Textures count with their average here, so a factor never carries detail."""
    painted = {p: m for p, m in doc["materials"].items() if _painted(m)}
    lit = os.path.join(folder, "lighting", "vertex.npz")
    extra = np.load(lit) if os.path.exists(lit) else {}
    means, meshes, factors = {}, {}, {}
    sampler = Sampler(folder, doc["textures"], 64)

    def mean(kind, key, uv):
        if key not in means:
            a = sampler.load(key)
            means[key] = np.array([0, 0, 0, 1], np.float32) if a is None else a.reshape(-1, 4).mean(0)
        return means[key]

    def shade(m, col):
        def inp(name, c):
            if name == "COLOR0":
                return col[:, c]
            if name.startswith("TEAM"):
                return team[int(name[4])][0 if name.endswith("A") else 1][min(c, 2)]
            return np.float32(0.5 if name == "TEXCOORD0" else NEUTRAL.get(name, (0, 0, 0, 0))[c])
        v = evaluate(m["nodes"], {"diffuse": m["outputs"]["diffuse"]}, inp, mean)["diffuse"]
        return np.clip(np.nan_to_num(np.stack([np.broadcast_to(x, len(col)) for x in v], -1)), 0, None)
    for o in doc["objects"]:
        slots = [(i, p) for i, p in enumerate(o["materials"]) if p in painted]
        if not slots or (only and o["id"] not in only):
            continue
        name = o["mesh"]
        if name not in meshes:
            with np.load(os.path.join(folder, doc["meshes"][name]["file"])) as z:
                meshes[name] = {k: z[k] for k in ("ix", "sec", "col") if k in z.files}, len(z["co"])
        a, count = meshes[name]
        col = extra[f"c{o['colors']}"] if o.get("colors") is not None else a.get("col")
        if col is None or len(col) != count:
            continue
        for i, p in slots:
            use = np.unique(np.concatenate([a["ix"][f:f + c].ravel() for f, c, s in a["sec"] if s == i] or [np.zeros(0, int)])).astype(int)
            if len(use) == 0:
                continue
            kinds, back = np.unique(col[use].reshape(-1, 4), axis=0, return_inverse=True)
            if len(kinds) == 1 and (kinds[0, :3] == 255).all():
                continue
            m = painted[p]
            f = (shade(m, kinds / np.float32(255)) + 1e-3) / (shade(m, np.ones((1, 4), np.float32)) + 1e-3)
            factors.setdefault(p, []).append((o["id"], count, use, f[back.ravel()]))
    arrays, index, peaks = {}, {}, {}
    for p, items in factors.items():
        peak = peaks[p] = max(1.0, float(np.percentile(np.concatenate([f.max(1) for *_, f in items]), 99.5)))
        for oid, count, use, f in items:
            v = arrays.setdefault(str(oid), np.full((count, 4), 255, np.uint8))
            v[use, :3] = np.clip(f / peak, 0, 1) * 255 + 0.5
    # Placements of one mesh with the same paint share their colours.
    seen, kept = {}, {}
    for oid, v in arrays.items():
        h = hash(v.tobytes())
        if h not in seen:
            seen[h], kept[oid] = oid, v
        index[oid] = seen[h]
    if kept:
        np.savez(os.path.join(folder, "textures", "baked", "tint.npz"), **kept)
    return {"objects": index, "materials": peaks}


def raster(p: np.ndarray, w: int, h: int) -> tuple:
    """Triangle index and two barycentric weights for every pixel. Pixels outside
    keep the nearest triangle found, clamped, so edges do not bleed."""
    tri = np.full((h, w), -1, np.int32)
    b1, b2 = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    lo = np.clip(np.floor(p.min(1)).astype(int) - 1, 0, (w - 1, h - 1))
    hi = np.clip(np.ceil(p.max(1)).astype(int) + 1, 1, (w, h))
    for i in np.nonzero(np.abs(det) > 1e-9)[0]:
        (x0, y0), (x1, y1) = lo[i], hi[i]
        dx = np.arange(x0, x1) + 0.5 - p[i, 0, 0]
        dy = (np.arange(y0, y1) + 0.5 - p[i, 0, 1])[:, None]
        u = (dx * e2[i, 1] - dy * e2[i, 0]) / det[i]
        v = (dy * e1[i, 0] - dx * e1[i, 1]) / det[i]
        inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0001)
        near = ~inside & (tri[y0:y1, x0:x1] < 0) & (u > -0.5) & (v > -0.5) & (u + v < 1.5)
        for mask, code in ((near, -2), (inside, i)):
            if mask.any():
                s = tri[y0:y1, x0:x1]
                if code == -2:
                    s[mask] = -2 - i
                else:
                    s[mask] = i
                b1[y0:y1, x0:x1][mask], b2[y0:y1, x0:x1][mask] = u[mask], v[mask]
    tri = np.where(tri <= -2, -tri - 2, tri)
    return tri, b1, b2
