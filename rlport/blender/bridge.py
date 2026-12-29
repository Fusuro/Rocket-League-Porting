"""Everything the app needs from Blender: find it, run jobs, talk to an open session."""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import zipfile

from .. import paths

MAGIC, PORT = b"RLPORT1\n", 41784
FORMATS = {"blend": "Blender file (.blend)", "glb": "glTF binary (.glb)", "gltf": "glTF with separate files (.gltf)", "fbx": "FBX (.fbx)",
           "obj": "Wavefront OBJ (.obj)", "png": "Rendered picture (.png)",
           "c4d": "Cinema 4D files (.fbx, .abc and import script)"}
TARGETS = {"blender": "Blender", "octane": "Octane Blender", "c4d": "Cinema 4D"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class BlenderError(Exception):
    pass


def find_blenders() -> list[str]:
    out = [os.path.join(paths.ROOT, "tools", "blender", "blender.exe")]
    for base in (os.environ.get("ProgramFiles", ""), os.environ.get("LOCALAPPDATA", "")):
        if base:
            out += sorted(glob.glob(os.path.join(base, "Blender Foundation", "Blender*", "blender.exe")), reverse=True)
    for base in (r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"):
        out.append(os.path.join(base, "steamapps", "common", "Blender", "blender.exe"))
    w = shutil.which("blender")
    if w:
        out.append(w)
    return [p for i, p in enumerate(out) if os.path.isfile(p) and p not in out[:i]]


def version(exe: str) -> tuple | None:
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30, creationflags=_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"Blender (\d+)\.(\d+)\.?(\d+)?", r.stdout)
    return tuple(int(x or 0) for x in m.groups()) if m else None


def run_job(exe: str, scene: str, outputs: list, options: dict, progress=lambda f, m: None, log=lambda level, m: None, cancelled=lambda: False, size=(1920, 1080)) -> dict:
    """Import ``scene`` in a background Blender and write ``outputs`` ([{kind, path}])."""
    with tempfile.TemporaryDirectory(prefix="rlport_") as tmp:
        job = os.path.join(tmp, "job.json")
        with open(job, "w", encoding="utf-8") as f:
            json.dump({"addon_dir": paths.ADDON_DIR, "scene": os.path.abspath(scene), "options": options, "size": list(size),
                       "outputs": [{**o, "path": os.path.abspath(o["path"])} for o in outputs]}, f)
        for o in outputs:
            os.makedirs(os.path.dirname(os.path.abspath(o["path"])), exist_ok=True)
        # Octane is an add-on, so its Blender has to start with the user's own set-up.
        clean = [] if options.get("target") == "OCTANE" else ["--factory-startup"]
        p = subprocess.Popen([exe, "-b", *clean, "-P", os.path.join(os.path.dirname(__file__), "job.py"), "--", job],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)
        result, tail = None, []

        def watch():
            while p.poll() is None:
                if cancelled():
                    p.kill()
                time.sleep(0.2)
        threading.Thread(target=watch, daemon=True).start()
        for line in p.stdout:
            line = line.rstrip()
            if line.startswith("@RLP "):
                _, f, m = line.split(" ", 2)
                progress(float(f), m)
            elif line.startswith("@RLPDONE "):
                result = json.loads(line[9:])
            elif line:
                tail = (tail + [line])[-40:]
        p.wait()
        if cancelled():
            raise BlenderError("Cancelled")
        if result is None:
            log("error", "\n".join(tail))
            raise BlenderError("Blender stopped before finishing: " + (tail[-1] if tail else f"exit code {p.returncode}"))
    missing = [o["path"] for o in outputs if not os.path.isfile(o["path"])]
    if missing:
        raise BlenderError("Blender did not write " + ", ".join(map(os.path.basename, missing)))
    return result


def _call(msg: dict, port: int = PORT, timeout: float = 1.0) -> dict:
    b = json.dumps(msg).encode()
    with socket.create_connection(("127.0.0.1", port), timeout) as s:
        s.settimeout(10)
        s.sendall(MAGIC + struct.pack("<I", len(b)) + b)
        f = s.makefile("rb")
        if f.read(len(MAGIC)) != MAGIC:
            raise BlenderError("Another program answers on the add-on's port")
        n = struct.unpack("<I", f.read(4))[0]
        return json.loads(f.read(n))


def ping(port: int = PORT) -> dict | None:
    try:
        return _call({"cmd": "ping"}, port, 0.3)
    except (OSError, BlenderError, struct.error, ValueError):
        return None


def send(scene: str, options: dict, port: int = PORT) -> None:
    try:
        r = _call({"cmd": "import", "scene": os.path.abspath(scene), "options": options}, port)
    except OSError as ex:
        raise BlenderError("No open Blender with the RL Porting add-on was found") from ex
    if not r.get("ok"):
        raise BlenderError(r.get("error", "Blender refused the import"))


def build_addon(target: str) -> str:
    """Pack the add-on as an installable zip."""
    src = os.path.join(paths.ADDON_DIR, "rl_porting")
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(os.listdir(src)):
            if n.endswith((".py", ".toml")):
                z.write(os.path.join(src, n), n)
    return target


def install_addon(exe: str) -> str:
    v = version(exe)
    if v is None or v < (5, 0, 0):
        raise BlenderError("The add-on needs Blender 5.0 or newer")
    zip_path = build_addon(os.path.join(paths.DATA_DIR, "rl_porting.zip"))
    r = subprocess.run([exe, "--command", "extension", "install-file", "-r", "user_default", "--enable", zip_path],
                       capture_output=True, text=True, timeout=180, creationflags=_NO_WINDOW)
    if r.returncode:
        raise BlenderError((r.stdout + r.stderr).strip()[-400:] or "Blender could not install the add-on")
    return ".".join(map(str, v))
