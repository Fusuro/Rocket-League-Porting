"""Cross-package object resolution and archetype/default inheritance."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict

from ..ue3.bulk import TextureCaches
from ..ue3.properties import ObjRef, object_props
from .package import Export, Package
from .reader import ParseError

# Cooked packages that hold shared assets, in lookup order.
SHARED = ("Startup", "TAGame", "Engine", "ProjectX", "Core")


class Ref:
    """A resolved export: a package plus an export in it."""
    __slots__ = ("pkg", "export")

    def __init__(self, pkg: Package, export: Export):
        self.pkg, self.export = pkg, export

    @property
    def path(self) -> str:
        p = self.pkg.object_path(self.export.index + 1)
        return p

    @property
    def cls(self) -> str:
        return self.export.class_name

    @property
    def key(self) -> tuple:
        return self.pkg.name.lower(), self.export.index


class Library:
    def __init__(self, cooked: str, cache_packages: int = 48):
        self.cooked = cooked
        self.tfc = TextureCaches(cooked)
        self.files = {n[:-4].lower(): n for n in os.listdir(cooked) if n.lower().endswith(".upk")}
        self._pk: OrderedDict = OrderedDict()
        self._index: dict = {}
        self._props: dict = {}
        self._limit = cache_packages
        self._lock = threading.RLock()

    def has(self, name: str) -> bool:
        return name.lower() in self.files

    def package(self, name: str) -> Package:
        k = name.lower()
        with self._lock:
            if k in self._pk:
                self._pk.move_to_end(k)
                return self._pk[k]
            if k not in self.files:
                raise FileNotFoundError(f"package {name} is not in the game folder")
            p = self._pk[k] = Package(os.path.join(self.cooked, self.files[k]))
            shared = {s.lower() for s in SHARED}
            while len(self._pk) > self._limit:
                old = next((n for n in self._pk if n not in shared and n != k), None)
                if old is None:
                    break
                del self._pk[old]
                self._index.pop(old, None)
                self._props = {a: v for a, v in self._props.items() if a[0] != old}
            return p

    def _paths(self, p: Package) -> dict:
        k = p.name.lower()
        idx = self._index.get(k)
        if idx is None:
            idx = {}
            for e in p.exports:
                path = p.object_path(e.index + 1).lower()
                idx.setdefault(path, e)
                idx.setdefault(f"{k}.{path}", e)
            self._index[k] = idx
        return idx

    def find(self, path: str, near: Package | None = None) -> Ref | None:
        low = path.lower()
        with self._lock:
            order = [near.name] if near else []
            root = low.split(".")[0]
            order += [s for s in SHARED] + [root, root + "_sf"]
            for name in order:
                if near is not None and name == near.name:
                    p = near
                elif self.has(name):
                    try:
                        p = self.package(name)
                    except ParseError:
                        continue
                else:
                    continue
                e = self._paths(p).get(low)
                if e is not None:
                    return Ref(p, e)
        return None

    def resolve(self, pkg: Package, ref) -> Ref | None:
        i = ref.index if isinstance(ref, ObjRef) else ref
        if not i:
            return None
        if i > 0:
            return Ref(pkg, pkg.exports[i - 1])
        return self.find(pkg.object_path(i), None)

    def own_props(self, ref: Ref) -> dict:
        with self._lock:
            if ref.key not in self._props:
                self._props[ref.key] = object_props(ref.pkg, ref.export)[0]
            return self._props[ref.key]

    def parent_of(self, ref: Ref) -> Ref | None:
        """The object this one inherits unset properties from."""
        e = ref.export
        if e.archetype:
            return self.resolve(ref.pkg, e.archetype)
        if e.name.startswith("Default__"):
            return None
        d = self.find(f"Default__{e.class_name}")
        return d if d and d.key != ref.key else None

    def props(self, ref: Ref) -> "Props":
        return Props(self, ref)


class Props:
    """Property view that falls back to archetypes and class defaults and keeps
    each value paired with the package its object references belong to."""

    def __init__(self, lib: Library, ref: Ref):
        self.lib, self.ref = lib, ref
        self.chain = []
        cur, seen = ref, set()
        while cur is not None and cur.key not in seen and len(self.chain) < 12:
            seen.add(cur.key)
            try:
                self.chain.append((cur.pkg, lib.own_props(cur)))
            except ParseError:
                break
            cur = lib.parent_of(cur)

    def get(self, name: str, default=None):
        for _, d in self.chain:
            if name in d:
                return d[name]
        return default

    def own(self, name: str, default=None):
        return self.chain[0][1].get(name, default) if self.chain else default

    def struct(self, name: str) -> dict:
        """Merge a struct property field by field through the chain."""
        out: dict = {}
        for _, d in reversed(self.chain):
            v = d.get(name)
            if isinstance(v, dict):
                out.update(v)
        return out

    def obj(self, name: str) -> Ref | None:
        for pkg, d in self.chain:
            if name in d:
                v = d[name]
                return self.lib.resolve(pkg, v) if isinstance(v, ObjRef) else None
        return None

    def objs(self, name: str) -> list:
        for pkg, d in self.chain:
            if name in d:
                v = d[name]
                return [self.lib.resolve(pkg, x) if isinstance(x, ObjRef) else None for x in v] if isinstance(v, list) else []
        return []
