"""Builds items (vehicles, boosts, goal explosions, Rumble powers) as scene.json folders."""
from __future__ import annotations

import json
import os
import re
import shutil
import time

from .. import paths
from ..core.library import Library
from ..core.reader import ParseError
from ..export.bundle import Exporter, Memo, Options, safe_name
from . import balls, items, powers

KINDS = {"car": "Vehicles", "boost": "Boosts", "explosion": "Goal Explosions", "power": "Rumble Powers", "ball": "Balls"}
SLOTS = ("body", "skin", "wheels", "boost", "hat", "antenna", "team_finish", "custom_finish")
PREVIEW_LIMIT = 3 << 30


def preview_dir() -> str:
    return os.path.join(paths.CACHE_DIR, "preview")


def shop_name(product: str) -> str:
    """What the game calls a product, from the item list when it was read before."""
    try:
        with open(os.path.join(paths.CACHE_DIR, "catalogue.json"), encoding="utf-8") as f:
            for i in json.load(f)["items"]:
                if i["name"].lower() == product.lower():
                    return i["title"]
    except (OSError, ValueError, KeyError):
        pass
    return items.title(product)


def item_name(kind: str, spec: dict) -> str:
    """Folder and scene name of an item that was not named by the user."""
    if kind == "car":
        return spec.get("name") or shop_name(spec.get("body") or "Body_Octane")
    if kind == "power":
        return powers.POWERS[spec["name"]][0]
    if kind == "ball":
        return balls.BALLS[spec["name"]][1]
    paint = spec.get("paint")
    return shop_name(spec["name"]) + (f" paint {paint}" if paint else "")


def clean_preview() -> None:
    """The preview folder only holds copies; empty it when it has grown large."""
    d, total = preview_dir(), 0
    for root, _, files in os.walk(d):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    if total > PREVIEW_LIMIT:
        shutil.rmtree(d, ignore_errors=True)


class Service:
    def __init__(self, lib: Library, shaders, log=lambda level, m: None, progress=lambda f, m: None):
        self.lib, self.shaders, self.log, self.progress = lib, shaders, log, progress
        self.builder = items.Builder(lib, log)
        self.memos: dict = {}
        self.screen = None

    def scene(self, kind: str, spec: dict, name: str):
        self.builder._tag = 0
        if kind == "car":
            return self.builder.car(spec, name)
        if kind == "power":
            return powers.build(self.builder, spec["name"])
        if kind == "ball":
            return balls.build(self.builder, spec["name"], name)
        if kind == "boost":
            return self.builder.boost(spec["name"], int(spec.get("paint") or 0), name)
        if kind == "explosion":
            return self.builder.explosion(spec["name"], int(spec.get("paint") or 0), int(spec.get("team") or 0), name)
        raise ParseError(f"unknown kind of item: {kind}")

    def write(self, kind: str, spec: dict, name: str = "", root: str = "", max_texture: int = 0) -> str:
        """Self-contained export, ready for Blender."""
        t = time.time()
        name = safe_name(name or item_name(kind, spec))
        sc = self.scene(kind, spec, name)
        opt = Options(max_texture=max_texture, baked_lighting=False)
        folder = os.path.join(root or paths.DEFAULT_EXPORTS, KINDS[kind])
        return Exporter(self.lib, self.shaders, self.log, self.progress).write(sc, name, folder, opt, t, spec=spec, **items.extras(sc, kind))

    def preview(self, kind: str, spec: dict, max_texture: int = 1024) -> str:
        """The same export into a shared folder, reusing everything that did not change."""
        t = time.time()
        sc = self.scene(kind, spec, item_name(kind, spec))
        memo = self.memos.setdefault((kind, max_texture), Memo())
        return Exporter(self.lib, self.shaders, self.log, self.progress, memo=memo).write(
            sc, f"{kind}_{max_texture}", preview_dir(), Options(max_texture=max_texture, baked_lighting=False), t, spec=spec, **items.extras(sc, kind))


# -- pictures ----------------------------------------------------------------
def portrait(s: "Service", name: str, size: int = 192):
    """Balls have no picture in the game: draw one."""
    import math

    import numpy as np

    from ..gl.api import E, Offscreen
    from ..gl.renderer import Data, Renderer, camera
    if s.screen is None:
        s.screen = Offscreen()
    g = s.screen.gl
    r = Renderer(g)
    r.load(Data(s.preview("ball", {"name": name}, 512), 512))
    r.clock, r.floor, r.stage = 0.5, False, (0.0, 0.0, 0.0)
    while r.step(0.5):
        time.sleep(0.005)
    n = size * 2
    tex = g.texture(None, E["RGBA8"], E["RGBA"], E["UBYTE"], (n, n), mip=False)
    fb = g.gen("Framebuffers")
    g.BindFramebuffer(E["FB"], fb)
    g.FramebufferTexture2D(E["FB"], E["COLOR0"], E["TEX2D"], tex, 0)
    lo, hi = r.scene_bounds
    to, eye = (lo + hi) / 2, (lo + hi) / 2 + np.array([1.4, -2.0, 0.85]) * float(np.linalg.norm(hi - lo)) * 0.62
    shots = []
    for back in (0.0, 1.0):                         # the difference between black and white tells what is see-through
        r.stage = (back,) * 3
        r.render(camera(eye, to - eye, np.array([0, 0, 1.0]), math.radians(34), 1.0, 0.05), n, n, fb)
        g.BindFramebuffer(E["FB"], fb)
        shots.append(g.read(0, 0, n, n, E["RGBA"], E["UBYTE"])[::-1, :, :3].astype(np.float32))
    alpha = np.clip(255.0 - (shots[1] - shots[0]).mean(-1), 0, 255)
    r.clear()
    g.drop("Framebuffers", fb)
    g.drop("Textures", tex)
    return np.dstack([np.clip(shots[0] * 255 / np.maximum(alpha, 1.0)[..., None], 0, 255), alpha]).astype(np.uint8)


def picture(lib: Library, kind: str, name: str, package: str, service: "Service | None" = None) -> str:
    """The game's own picture of an item as a file. Kept on disk."""
    from PIL import Image
    d = os.path.join(paths.CACHE_DIR, "thumbs")
    f = os.path.join(d, re.sub(r"[^\w-]", "_", name) + ".png")
    if not os.path.exists(f):
        a = powers.icon(lib, name) if kind == "power" else portrait(service, name) if kind == "ball" else items.thumbnail(lib, package, name)
        os.makedirs(d, exist_ok=True)
        im = Image.fromarray(a, "RGBA") if a.shape[2] == 4 else Image.fromarray(a)
        im.thumbnail((192, 192), Image.LANCZOS)
        im.save(f + ".tmp", "PNG")
        os.replace(f + ".tmp", f)
    return f


def catalogue(lib: Library, progress=lambda f, m: None) -> dict:
    d = dict(items.catalogue(lib, paths.CACHE_DIR, progress))
    d["powers"], d["balls"] = powers.listing(lib), balls.listing(lib)
    return d


# -- persistent process --------------------------------------------------------
def serve(lib: Library, shaders, out, stream) -> int:
    """Answers one JSON request per line. Builds go before pictures, and only the
    newest waiting preview is built."""
    import queue
    import threading
    inbox: queue.Queue = queue.Queue()

    def listen():
        for line in stream:
            try:
                inbox.put(json.loads(line))
            except ValueError:
                pass
        inbox.put(None)
    threading.Thread(target=listen, daemon=True).start()
    clean_preview()
    s = Service(lib, shaders, out.log, out.progress)
    builds, thumbs = [], []
    out.item({"ready": True})
    while True:
        try:
            m = inbox.get(block=not (builds or thumbs))
            if m is None:
                return 0
            if m["cmd"] == "preview":
                builds = [b for b in builds if b["cmd"] != "preview"]
            if m["cmd"] == "thumbs":
                thumbs = m["items"] + [t for t in thumbs if t not in m["items"]]      # what is on screen now goes first
            else:
                builds.append(m)
            continue
        except queue.Empty:
            pass
        if not builds:
            kind, name, package = thumbs.pop(0)
            try:
                out.item({"thumb": name, "file": picture(lib, kind, name, package, s)})
            except Exception as ex:                       # a picture is never worth stopping for
                out.item({"thumb": name, "file": "", "error": str(ex)})
            continue
        m = builds.pop(0)
        try:
            t = time.time()
            if m["cmd"] == "catalogue":
                r = catalogue(lib, out.progress)
            else:
                r = {"scene": s.preview(m["kind"], m["spec"], m.get("max_texture", 1024)), "seconds": round(time.time() - t, 2)}
            out.item({"done": m.get("id"), "cmd": m["cmd"], **r})
        except Exception as ex:
            import traceback
            out.log("info", traceback.format_exc())
            out.item({"done": m.get("id"), "cmd": m["cmd"], "error": f"{ex}" if isinstance(ex, ParseError) else f"{type(ex).__name__}: {ex}"})
