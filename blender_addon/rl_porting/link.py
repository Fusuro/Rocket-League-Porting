"""Local link with the desktop app: one framed JSON message per connection."""
import json
import os
import queue
import socket
import struct
import threading

import bpy

MAGIC = b"RLPORT1\n"
PORT = 41784
_jobs: queue.Queue = queue.Queue()
_server = None
last_error = ""


def _read(conn, n):
    b = b""
    while len(b) < n:
        d = conn.recv(n - len(b))
        if not d:
            raise ConnectionError("closed")
        b += d
    return b


def _reply(conn, d):
    b = json.dumps(d).encode()
    conn.sendall(MAGIC + struct.pack("<I", len(b)) + b)


def _serve(sock):
    while True:
        try:
            conn, _ = sock.accept()
        except OSError:
            return
        try:
            conn.settimeout(10)
            if _read(conn, len(MAGIC)) != MAGIC:
                raise ValueError("not a porting tool message")
            n = struct.unpack("<I", _read(conn, 4))[0]
            if n > 1 << 20:
                raise ValueError("message too large")
            msg = json.loads(_read(conn, n))
            if msg.get("cmd") == "ping":
                _reply(conn, {"ok": True, "blender": ".".join(map(str, bpy.app.version))})
            elif msg.get("cmd") == "import":
                p = msg.get("scene", "")
                if os.path.basename(p) != "scene.json" or not os.path.isfile(p):
                    raise ValueError("no exported arena at that path")
                _jobs.put((p, dict(msg.get("options") or {})))
                _reply(conn, {"ok": True})
            else:
                raise ValueError("unknown command")
        except Exception as ex:  # a bad client must not stop the listener
            try:
                _reply(conn, {"ok": False, "error": str(ex)})
            except OSError:
                pass
        finally:
            conn.close()


def _pump():
    try:
        path, options = _jobs.get_nowait()
    except queue.Empty:
        return 0.5
    from . import run_import
    try:
        run_import(path, options)
    except Exception as ex:
        import traceback
        traceback.print_exc()
        bpy.context.window_manager.rl_porting.status = f"Import failed: {ex}"
    return 0.5


def start(port=PORT):
    global _server, last_error
    stop()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        s.listen(4)
    except OSError as ex:
        s.close()
        last_error = f"Port {port} is in use" if ex.errno else str(ex)
        return False
    last_error = ""
    _server = s
    threading.Thread(target=_serve, args=(s,), daemon=True).start()
    if not bpy.app.timers.is_registered(_pump):
        bpy.app.timers.register(_pump, persistent=True)
    return True


def stop():
    global _server
    if _server:
        _server.close()
        _server = None
    if bpy.app.timers.is_registered(_pump):
        bpy.app.timers.unregister(_pump)


def running():
    return _server is not None
