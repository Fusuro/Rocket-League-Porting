"""Command line. The desktop app runs the same commands with ``--json``."""
from __future__ import annotations

import argparse
import collections
import json
import os
import struct
import sys
import time
import traceback

from . import __version__, paths
from .core.reader import ParseError


class Out:
    def __init__(self, as_json: bool):
        self.json, self._last = as_json, 0.0

    def _write(self, d: dict):
        sys.stdout.write(json.dumps(d) + "\n")
        sys.stdout.flush()

    def progress(self, f: float, m: str):
        now = time.time()
        if now - self._last < 0.08 and f < 1:
            return
        self._last = now
        if self.json:
            self._write({"t": "progress", "f": round(f, 4), "m": m})
        else:
            sys.stderr.write(f"\r{f * 100:5.1f}%  {m[:70]:70s}")
            if f >= 1:
                sys.stderr.write("\n")

    def log(self, level: str, m: str):
        if self.json:
            self._write({"t": "log", "level": level, "m": m})
        elif level != "info":
            sys.stderr.write(f"\n{level}: {m}\n")

    def item(self, d: dict):
        if self.json:
            self._write({"t": "item", **d})

    def result(self, d: dict, text: str = ""):
        if self.json:
            self._write({"t": "result", "data": d})
        elif text:
            print(text)


def game_folder(args) -> str:
    from .core.install import detect, validate
    if args.game:
        root = validate(args.game)
        if not root:
            raise SystemExit(f"error: no Rocket League installation in {args.game}")
    else:
        found = detect()
        if not found:
            raise SystemExit("error: Rocket League was not found. Pass its folder with --game")
        root = found[0].root
    return os.path.join(root, "TAGame", "CookedPCConsole")


def _keys(args, out=None):
    """Every key this run may use: Emii's list and the user's own file."""
    from .core import toga
    from .core.package import add_keys
    toga.load(not args.offline, out.log if out else (lambda level, m: None))
    if args.keys:
        add_keys(args.keys)


def _library(args, out=None):
    from .core.library import Library
    _keys(args, out)
    return Library(game_folder(args))


def cmd_detect(args, out):
    from .core.install import detect
    f = [{"root": i.root, "store": i.store} for i in detect()]
    out.result({"installs": f}, "\n".join(f"{i['store']}: {i['root']}" for i in f) or "Rocket League was not found")
    return 0 if f else 1


def _parts(cooked, maps, out) -> None:
    """Mark packages the game only loads as a piece of another arena (``part_of``)."""
    from .core.package import Package
    store = os.path.join(paths.CACHE_DIR, "parts.json")
    try:
        with open(store, encoding="utf-8") as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    by_name, fresh = {m["package"].lower(): m for m in maps}, {}
    for i, m in enumerate(maps):
        if m["state"] != "ok":
            continue
        out.progress(0.2 + 0.8 * i / len(maps), f"Reading {m['package']}")
        path = os.path.join(cooked, m["package"] + ".upk")
        stamp = [m["size"], os.stat(path).st_mtime_ns]
        old = known.get(m["package"])
        if not old or old[0] != stamp:
            try:
                # An arena names the levels it streams in.
                old = [stamp, sorted({str(n).lower() for n in Package(path).names if str(n).lower().endswith("_p")})]
            except (ParseError, OSError, struct.error):
                continue
        fresh[m["package"]] = old
    # The menu streams its backgrounds, which are complete scenes.
    for parent, (_, names) in sorted(fresh.items()):
        if parent.lower().startswith("menu_"):
            continue
        for n in names:
            if n in by_name and n != parent.lower():
                by_name[n].setdefault("part_of", parent)
    if fresh != known:
        os.makedirs(paths.CACHE_DIR, exist_ok=True)
        with open(store, "w", encoding="utf-8") as f:
            json.dump(fresh, f)


def cmd_keys(args, out):
    from .core import toga
    toga.refresh(True, out.log)
    n = toga.load(False)
    out.result({"keys": n, "names": len(toga.products())}, f"{n} keys, {len(toga.products())} names")
    return 0 if n else 1


def cmd_maps(args, out):
    from .core.install import list_maps
    from .core.package import is_locked
    cooked = game_folder(args)
    _keys(args, out)
    maps = []
    entries = list_maps(cooked)
    for i, m in enumerate(entries):
        out.progress(0.2 * i / len(entries), m.package)
        try:
            state = "locked" if is_locked(os.path.join(cooked, m.package + ".upk")) else "ok"
        except (ParseError, OSError) as ex:
            state = f"unreadable: {ex}"
        maps.append({"package": m.package, "title": m.title, "variant": m.variant, "name": m.name, "size": m.size, "state": state})
    _parts(cooked, maps, out)
    out.progress(1, "Done")
    out.result({"cooked": cooked, "maps": maps}, "\n".join(f"{m['package']:32s} {m['title']} {m['variant']}{'' if m['state'] == 'ok' else '  [' + m['state'] + ']'}{'  (part of ' + m['part_of'] + ')' if 'part_of' in m else ''}" for m in maps))
    return 0


def cmd_pictures(args, out):
    """The game's own preview picture of every arena, as thumbnails."""
    from PIL import Image

    from .core.package import Package
    from .ue3.texture import load_pixels, read_texture
    lib = _library(args, out)
    os.makedirs(args.out, exist_ok=True)
    files = sorted(n for n in lib.files.values() if n.lower().endswith("_mapimage_sf.upk"))
    done = 0
    for i, f in enumerate(files):
        name = f[:-len("_MapImage_SF.upk")]
        target = os.path.join(args.out, name + ".jpg")
        out.progress(i / max(1, len(files)), f"Picture {name}")
        if not os.path.exists(target):
            try:
                p = Package(os.path.join(lib.cooked, f))
                e = next((e for e in p.exports if e.class_name == "Texture2D"), None)
                if e is None:
                    continue
                a = load_pixels(read_texture(p, e), lib.tfc)
                Image.fromarray(a[..., :3]).resize((1024, 512), Image.LANCZOS).save(target, quality=88)
            except (ParseError, OSError, ValueError) as ex:
                out.log("info", f"No picture for {name}: {ex}")
                continue
        done += 1
        out.item({"map": name, "file": target})
    out.progress(1, "Done")
    out.result({"pictures": done}, f"{done} pictures")
    return 0


def cmd_inspect(args, out):
    from .scene.extract import Extractor
    sc = Extractor(_library(args, out), out.log).run(args.map, out.progress)
    c = collections.Counter(o.category for o in sc.objects if not o.hidden)
    d = {"map": args.map, "levels": sc.levels, "objects": len(sc.objects), "hidden": sum(o.hidden for o in sc.objects),
         "meshes": len({o.mesh.path for o in sc.objects}), "lights": len(sc.lights), "fogs": len(sc.fogs), "categories": dict(c.most_common()),
         "effects": len(sc.effects), "moving": sum(bool(o.mover or o.pose) for o in sc.objects), "skipped": dict(sc.skipped.most_common()), "problems": sc.problems}
    out.result(d, json.dumps(d, indent=1))
    return 0


def _shaders(lib, out):
    from .shader.cache import ShaderCache
    os.makedirs(paths.CACHE_DIR, exist_ok=True)
    try:
        return ShaderCache(lib.cooked, paths.CACHE_DIR)
    except (ParseError, OSError) as ex:
        out.log("warning", f"Compiled shaders unavailable, materials will be rebuilt from their textures: {ex}")


def cmd_items(args, out):
    from .scene.service import catalogue
    d = catalogue(_library(args, out), out.progress)
    if args.kind:
        d = {**d, **{k: [i for i in d[k] if i["kind"] == args.kind] for k in ("items", "powers", "balls")}}
    rows = d["items"] + d["powers"] + d["balls"]
    out.result(d, "\n".join(f"{i['kind']:10s} {i['name']:40s} {i['title']}{'' if i['state'] == 'ok' else '  [' + i['state'] + ']'}" for i in rows)
               + ("" if args.kind else "\n\nPaints: " + ", ".join(f"{p['id']} {p['name']}" for p in d["paints"])))
    return 0


def _json(text: str) -> dict:
    if text.startswith("@"):
        with open(text[1:], encoding="utf-8") as f:
            return json.load(f)
    return json.loads(text)


def cmd_item(args, out):
    from .scene.service import Service
    if args.kind == "car":
        spec = _json(args.spec) if args.spec else {}
        if args.item:
            spec["body"] = args.item
    elif not args.item:
        raise SystemExit("error: say which item, for example: rlport item boost Boost_Standard")
    else:
        spec = {"name": args.item, "paint": args.paint, "team": args.team}
    lib, t = _library(args, out), time.time()
    try:
        p = Service(lib, _shaders(lib, out), out.log, out.progress).write(args.kind, spec, args.name, args.out, args.max_texture)
    except ParseError as ex:
        out.log("error", str(ex))
        return 1
    out.item({"kind": args.kind, "scene": p, "seconds": round(time.time() - t, 1)})
    out.result({"scene": p}, f"{p} ({time.time() - t:.1f} s)")
    return 0


def cmd_serve(args, out):
    from .scene.service import serve
    lib = _library(args, out)
    return serve(lib, _shaders(lib, out), out, sys.stdin)


def cmd_extract(args, out):
    from .export.bundle import Exporter, Options
    lib = _library(args, out)
    shaders = None if args.no_shaders else _shaders(lib, out)
    opt = Options(max_texture=args.max_texture, lods=args.lods, include_hidden=not args.no_hidden, categories=tuple(args.category or ()), baked_lighting=not args.no_baked,
                  effects=not args.no_effects, motion=not args.no_motion, scripted_levels=args.scripted_levels)
    failed = 0
    for i, m in enumerate(args.maps):
        t = time.time()
        try:
            p = Exporter(lib, shaders, out.log, lambda f, msg: out.progress((i + f) / len(args.maps), f"{m}: {msg}")).run(m, args.out, opt)
        except (ParseError, OSError) as ex:
            out.log("error", f"{m}: {ex}")
            failed += 1
            continue
        out.item({"map": m, "scene": p, "seconds": round(time.time() - t, 1)})
        if not args.json:
            print(f"{m}: {p} ({time.time() - t:.1f} s)")
    out.result({"failed": failed})
    return 1 if failed else 0


def cmd_export(args, out):
    from .blender import bridge
    from .export.bake import bake
    exe = args.blender or next(iter(bridge.find_blenders()), None)
    if not exe:
        raise SystemExit("error: Blender was not found. Pass blender.exe with --blender")
    v = bridge.version(exe)
    if not v or v < (5, 0, 0):
        raise SystemExit(f"error: Blender 5.0 or newer is needed, {exe} is {'.'.join(map(str, v)) if v else 'not Blender'}")
    kinds = [k.strip() for k in args.formats.split(",") if k.strip()]
    bad = [k for k in kinds if k not in bridge.FORMATS]
    if bad or not kinds:
        raise SystemExit(f"error: unknown format {', '.join(bad) or '(none)'}; choose from {', '.join(bridge.FORMATS)}")
    scene = args.scene if args.scene.endswith("scene.json") else os.path.join(args.scene, "scene.json")
    if not os.path.isfile(scene):
        raise SystemExit(f"error: {scene} does not exist; extract the map first")
    extra = {}
    if args.options:
        if args.options.startswith("@"):
            with open(args.options[1:], encoding="utf-8") as f:
                extra = json.load(f)
        else:
            extra = json.loads(args.options)
    options = {"mode": args.mode, **extra}
    if args.target == "octane":
        options["target"] = "OCTANE"
    if args.target == "c4d":
        kinds = ["c4d"]
    name = args.name or os.path.basename(os.path.dirname(os.path.abspath(scene)))
    folder = args.out or os.path.join(os.path.dirname(os.path.abspath(scene)), "export")
    exchange = [k for k in kinds if k in ("glb", "gltf", "fbx", "obj")]
    part = 0.0
    if exchange or "c4d" in kinds or options.get("target") == "OCTANE":
        part = 0.5
        bake(scene, args.bake_size, lambda f, m: out.progress(part * f, m), objects=options.get("objects"), log=out.log)
    suffix = {"VISUAL": "", "OPTIMIZED": "_optimized", "ORIGINAL": "_original"}[options["mode"]]
    outs = [{"kind": k, "path": os.path.join(folder, "cinema4d", f"{name}.py") if k == "c4d" else
             os.path.join(folder, k if k in ("gltf", "obj") else "", f"{name}{suffix if k in ('blend', 'png') else ''}{'_octane' if options.get('target') == 'OCTANE' else ''}.{k}")} for k in kinds]
    try:
        r = bridge.run_job(exe, scene, outs, options, lambda f, m: out.progress(part + (1 - part) * f, m), out.log)
    except bridge.BlenderError as ex:
        out.log("error", str(ex))
        return 1
    for w in r["warnings"]:
        out.log("warning", w)
    def size(o):                                    # Cinema 4D: the script and the files it loads
        if o["kind"] != "c4d":
            return os.path.getsize(o["path"])
        base = os.path.splitext(o["path"])[0]
        own = [base + e for e in (".py", ".json", ".fbx", ".abc") if os.path.isfile(base + e)]
        return sum(map(os.path.getsize, own))

    for o in outs:
        out.item({"kind": o["kind"], "file": o["path"], "size": size(o)})
        if not args.json:
            print(o["path"])
    out.progress(1, "Done")
    out.result({"files": [o["path"] for o in outs]})
    return 0


def cmd_bake(args, out):
    from .export.bake import bake
    scene = args.scene if args.scene.endswith("scene.json") else os.path.join(args.scene, "scene.json")
    bake(scene, args.bake_size, lambda f, m: out.progress(f, m), log=out.log)
    out.result({"scene": scene}, "Done")
    return 0


def cmd_addon(args, out):
    from .blender import bridge
    if args.zip:
        out.result({"zip": bridge.build_addon(args.zip)}, args.zip)
        return 0
    exe = args.blender or next(iter(bridge.find_blenders()), None)
    if not exe:
        raise SystemExit("error: Blender was not found. Pass blender.exe with --blender")
    try:
        v = bridge.install_addon(exe)
    except bridge.BlenderError as ex:
        out.log("error", str(ex))
        return 1
    out.result({"blender": v}, f"Installed in Blender {v}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rlport", description="Rocket League Porting Tool")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--json", action="store_true", help="machine-readable progress, one JSON object per line")
    ap.add_argument("--game", help="Rocket League folder (found automatically when omitted)")
    ap.add_argument("--keys", help="text file with additional package keys, one hex key per line")
    ap.add_argument("--offline", action="store_true", help="do not look for new package keys and names on the internet")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keys", help="download the current package keys and names").set_defaults(fn=cmd_keys)
    sub.add_parser("detect", help="find installations").set_defaults(fn=cmd_detect)
    sub.add_parser("maps", help="list arenas").set_defaults(fn=cmd_maps)
    p = sub.add_parser("pictures", help="save the game's arena pictures")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_pictures)
    p = sub.add_parser("inspect", help="count what an arena contains without extracting it")
    p.add_argument("map")
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("extract", help="extract arenas to a folder")
    p.add_argument("maps", nargs="+")
    p.add_argument("--out", default=paths.DEFAULT_EXPORTS)
    p.add_argument("--max-texture", type=int, default=0, help="largest texture side in pixels, 0 keeps the original")
    p.add_argument("--category", action="append", help="only this category (repeatable)")
    p.add_argument("--lods", action="store_true", help="also save lower levels of detail")
    p.add_argument("--no-hidden", action="store_true", help="skip objects hidden in the game")
    p.add_argument("--no-baked", action="store_true", help="skip baked lighting")
    p.add_argument("--no-effects", action="store_true", help="skip particle systems")
    p.add_argument("--no-motion", action="store_true", help="leave moving objects still")
    p.add_argument("--no-shaders", action="store_true", help="skip compiled shaders and rebuild materials from textures")
    p.add_argument("--scripted-levels", action="store_true", help="include levels only streamed by tutorials and menus")
    p.set_defaults(fn=cmd_extract)
    kinds = ("car", "boost", "explosion", "power", "ball")
    p = sub.add_parser("items", help="list vehicle parts, boosts, goal explosions, Rumble powers and paints")
    p.add_argument("--kind", choices=("body", "skin", "wheels", "boost", "explosion", "hat", "antenna", "finish", "power", "ball"))
    p.set_defaults(fn=cmd_items)
    p = sub.add_parser("item", help="extract a vehicle, boost, goal explosion or Rumble power")
    p.add_argument("kind", choices=kinds)
    p.add_argument("item", nargs="?", default="", help="internal name from the items command (for a vehicle, its body)")
    p.add_argument("--spec", help='vehicle parts as JSON or @file, e.g. {"body":"Body_Octane","wheels":"...","paints":{"wheels":3},"team":0}')
    p.add_argument("--paint", type=int, default=0)
    p.add_argument("--team", type=int, default=0, choices=(0, 1))
    p.add_argument("--name", default="", help="name of the folder")
    p.add_argument("--out", default=paths.DEFAULT_EXPORTS)
    p.add_argument("--max-texture", type=int, default=0)
    p.set_defaults(fn=cmd_item)
    sub.add_parser("serve", help="keep running and answer JSON requests on standard input (used by the app)").set_defaults(fn=cmd_serve)
    p = sub.add_parser("export", help="turn an extracted arena or item into Blender, glTF, FBX, OBJ or a picture")
    p.add_argument("scene", help="extracted arena folder or its scene.json")
    p.add_argument("--formats", default="blend")
    p.add_argument("--mode", default="VISUAL", choices=("VISUAL", "OPTIMIZED", "ORIGINAL"))
    p.add_argument("--target", default="blender", choices=("blender", "octane", "c4d"), help="program the files are for")
    p.add_argument("--options", help="importer options as JSON, or @file")
    p.add_argument("--out")
    p.add_argument("--name")
    p.add_argument("--blender")
    p.add_argument("--bake-size", type=int, default=1024)
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("bake", help="write plain pictures of an export's materials, for renderers that cannot run the game's shaders")
    p.add_argument("scene")
    p.add_argument("--bake-size", type=int, default=1024)
    p.set_defaults(fn=cmd_bake)
    p = sub.add_parser("addon", help="install the Blender add-on or save it as a zip")
    p.add_argument("--blender")
    p.add_argument("--zip")
    p.set_defaults(fn=cmd_addon)
    args = ap.parse_args(argv)
    out = Out(args.json)
    try:
        return args.fn(args, out)
    except SystemExit as ex:
        if isinstance(ex.code, str):
            out.log("error", ex.code.removeprefix("error: "))
            return 2
        raise
    except KeyboardInterrupt:
        return 130
    except Exception as ex:  # report instead of dying silently inside the app
        out.log("error", f"{type(ex).__name__}: {ex}")
        out.log("info", traceback.format_exc())
        return 3
