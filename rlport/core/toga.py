"""Package keys and shop names from Emii's Toga-Files repository.

https://github.com/ShinyEmii/Toga-Files lists every key the current build of the game uses, and
the names players see. The lists are downloaded, kept in the data folder, and checked again twice
a day. Without a connection the last copy is used. Nothing about the user or the game folder is sent."""
from __future__ import annotations

import base64
import csv
import json
import os
import time
import urllib.error
import urllib.request

from .. import paths
from . import package

SOURCE = "https://raw.githubusercontent.com/ShinyEmii/Toga-Files/master/"
PAGE = "https://github.com/ShinyEmii/Toga-Files"
# ``sorted_aes.txt`` holds one key per line, most used first: "<base64> : <packages>".
FILES = ("sorted_aes.txt", "products.csv", "maps.csv", "meta.txt")
AGE, LIMIT = 12 * 3600, 32 << 20


def folder() -> str:
    return os.path.join(paths.DATA_DIR, "toga")


def _state() -> dict:
    try:
        with open(os.path.join(folder(), "state.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _put(name: str, data: bytes) -> None:
    f = os.path.join(folder(), name)
    tmp = f"{f}.{os.getpid()}.tmp"
    with open(tmp, "wb") as h:
        h.write(data)
    os.replace(tmp, f)


def refresh(force: bool = False, log=lambda level, m: None) -> bool:
    """Download the lists that changed. True when at least one did."""
    s = _state()
    if not force and time.time() - s.get("checked", 0) < AGE:
        return False
    os.makedirs(folder(), exist_ok=True)
    s["checked"], changed = time.time(), False
    _put("state.json", json.dumps(s).encode())           # other processes do not ask at the same time
    for n in FILES:
        q = urllib.request.Request(SOURCE + n, headers={"User-Agent": "rlport"})
        if s.get(n) and os.path.exists(os.path.join(folder(), n)):
            q.add_header("If-None-Match", s[n])
        try:
            with urllib.request.urlopen(q, timeout=12) as r:
                data = r.read(LIMIT)
                s[n] = r.headers.get("ETag", "")
            _put(n, data)
            changed = True
        except urllib.error.HTTPError as ex:
            if ex.code != 304:
                log("warning", f"Package keys: {n} answered {ex.code}")
        except (OSError, ValueError) as ex:
            log("warning", f"Package keys were not updated, the last copy is used: {getattr(ex, 'reason', ex)}")
            s["checked"] = time.time() - AGE + 900        # try again in a quarter of an hour
            break
    _put("state.json", json.dumps(s).encode())
    return changed


def _key(text: str) -> bytes | None:
    try:
        k = base64.b64decode(text.partition(" ")[0].strip(), validate=True)
    except ValueError:
        return None
    return k if len(k) == 32 else None


def _rows(name: str) -> list:
    try:
        with open(os.path.join(folder(), name), encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except (OSError, ValueError, csv.Error):
        return []


def load(online: bool = True, log=lambda level, m: None) -> int:
    """Make the keys known to the package reader. Returns how many there are."""
    if online:
        refresh(log=log)
    try:
        with open(os.path.join(folder(), "sorted_aes.txt"), encoding="utf-8") as f:
            found = [k for k in map(_key, f) if k]
    except (OSError, ValueError):
        found = []
    have = set(package.DEFAULT_KEYS)
    package.DEFAULT_KEYS += [k for k in dict.fromkeys(found) if k not in have]
    for r in _rows("products.csv"):
        k = _key(r.get("AES") or "")
        if k and r.get("Package"):
            package.HINTS[r["Package"].lower() + "_sf"] = k
    for r in _rows("maps.csv"):
        k = _key(r.get("AES") or "")
        if k and r.get("Name"):
            package.HINTS[r["Name"].lower()] = k
    return len(found)


def products() -> dict:
    """Product number: name in the shop."""
    out = {}
    for r in _rows("products.csv"):
        if (r.get("ID") or "").isdigit() and (r.get("Label") or "").strip():
            out[int(r["ID"])] = r["Label"].strip()
    return out


def maps() -> dict:
    """Package in lower case: (name, variant)."""
    out = {}
    for r in _rows("maps.csv"):
        t = (r.get("Label") or "").replace("()", "").strip()
        if r.get("Name") and t:
            a, _, b = t.partition(" (")
            out[r["Name"].lower()] = a, b.rstrip(")")
    return out


def stamp() -> list:
    """Changes whenever the lists do."""
    s = _state()
    return [s.get(n, "") for n in FILES]


def count() -> int:
    """Different keys in the downloaded lists."""
    return load(False)
