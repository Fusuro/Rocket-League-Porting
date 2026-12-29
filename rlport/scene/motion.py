"""Things that move by themselves in an arena: matinee tracks that start with
the level, constantly rotating actors and looping skeletal animations."""
from __future__ import annotations

import collections
import math
import struct

import numpy as np

from ..core.library import Library, Ref
from ..core.reader import ParseError
from .effects import refs
from .transform import compose, to_blender

FPS = 30
MAX_KEYS = 3600


def _curve(points: list, t: np.ndarray, dim: int = 3) -> np.ndarray:
    """FInterpCurve evaluation."""
    if not points:
        return np.zeros((len(t), dim))
    vec = lambda p, k: np.resize(np.atleast_1d(np.asarray(p.get(k, 0.0), float)), dim)
    T = np.array([p.get("InVal", 0.0) for p in points], float)
    V, A, L = (np.array([vec(p, k) for p in points]) for k in ("OutVal", "ArriveTangent", "LeaveTangent"))
    if len(points) == 1:
        return np.repeat(V, len(t), 0)
    i = np.clip(np.searchsorted(T, t, "right") - 1, 0, len(T) - 2)
    d = T[i + 1] - T[i]
    a = np.clip((t - T[i]) / np.maximum(d, 1e-9), 0, 1)
    out = np.empty((len(t), dim))
    for k, seg in enumerate(i):
        mode, x, h = str(points[seg].get("InterpMode", "CIM_Linear")), a[k], d[k]
        if x >= 1:
            out[k] = V[seg + 1]
        elif mode == "CIM_Constant":
            out[k] = V[seg]
        elif mode == "CIM_Linear":
            out[k] = V[seg] + (V[seg + 1] - V[seg]) * x
        else:
            x2, x3 = x * x, x * x * x
            out[k] = (2 * x3 - 3 * x2 + 1) * V[seg] + (x3 - 2 * x2 + x) * L[seg] * h + (x3 - x2) * A[seg + 1] * h + (3 * x2 - 2 * x3) * V[seg + 1]
    return out


class Movers:
    """Finds the movement of a level's actors before they are placed."""

    def __init__(self, lib: Library):
        self.lib = lib
        self.out: dict = {}                 # id -> description
        self.notes = collections.Counter()

    # -- script graph ------------------------------------------------------
    def level(self, pkg) -> None:
        ops = {e.index + 1: Ref(pkg, e) for e in pkg.exports if e.class_name.startswith("Seq") and e.class_name not in ("Sequence", "SequenceFrame", "SequenceFrameWrapped")}
        if not any(r.cls == "SeqAct_Interp" for r in ops.values()):
            return
        links = {}
        for i, r in ops.items():
            links[i] = []
            for k in self.lib.props(r).get("OutputLinks") or []:
                if isinstance(k, dict):
                    links[i].append((str(k.get("LinkDesc", "")), float(k.get("ActivateDelay", 0.0)),
                                     [(x["LinkedOp"].index, x.get("InputLinkIdx", 0)) for x in k.get("Links") or [] if isinstance(x, dict) and x.get("LinkedOp")]))
        remote = collections.defaultdict(list)
        for i, r in ops.items():
            if r.cls == "SeqEvent_RemoteEvent":
                remote[str(self.lib.props(r).get("EventName"))].append(i)
        queue = [(i, 0.0, 0) for i, r in ops.items() if r.cls == "SeqEvent_LevelLoaded"]
        started: dict = {}
        seen = set()
        while queue:
            i, t, inp = queue.pop(0)
            if (i, inp) in seen or t > 600:
                continue
            seen.add((i, inp))
            r, p = ops.get(i), None
            if r is None:
                continue
            p, only = self.lib.props(r), None
            if r.cls == "SeqAct_Interp":
                if inp in (0, 1):
                    started.setdefault(i, (t, inp == 1))
                    data = self._data(pkg, p)
                    if p.get("bLooping") or data is None:
                        continue
                    t += self.lib.props(data).get("InterpLength", 5.0) / max(p.get("PlayRate", 1.0), 1e-3)
                    only = ("Completed", "Reversed")
                else:
                    continue
            elif r.cls == "SeqAct_Delay":
                t += p.get("Duration", 1.0)
                only = ("Finished",)
            elif r.cls == "SeqAct_GetDetailMode_TA":
                only = ("DM_High",)
            elif r.cls == "SeqAct_ActivateRemoteEvent":
                queue += [(j, t, 0) for j in remote.get(str(p.get("EventName")), [])]
            elif r.cls == "SeqAct_GetWeatherEnabled_TA":
                only = tuple(d for d, _, _ in links[i] if "not" not in d.lower() and "dis" not in d.lower())
            for desc, delay, to in links[i]:
                if only is None or desc in only:
                    queue += [(j, t + delay, k) for j, k in to]
        for i, (t, reverse) in started.items():
            try:
                self._interp(pkg, ops[i], t, reverse)
            except (ParseError, struct.error, KeyError, IndexError, ValueError) as ex:
                self.notes[f"movement not readable: {ex}"] += 1
        silent = sum(r.cls == "SeqAct_Interp" for r in ops.values()) - len(started)
        if silent:
            self.notes["scripted sequences that only play on goals or kick-off"] += silent

    def _data(self, pkg, p):
        for v in p.get("VariableLinks") or []:
            if isinstance(v, dict) and v.get("LinkDesc") == "Data":
                for i in refs(v.get("LinkedVariables")):
                    r = self.lib.resolve(pkg, i)
                    if r and r.cls == "InterpData":
                        return r
        return None

    def _interp(self, pkg, op, start, reverse) -> None:
        p = self.lib.props(op)
        data = self._data(pkg, p)
        if data is None:
            return
        targets = {}
        for v in p.get("VariableLinks") or []:
            if isinstance(v, dict) and v.get("LinkDesc") != "Data":
                for i in refs(v.get("LinkedVariables")):
                    r = self.lib.resolve(pkg, i)
                    if r is None:
                        continue
                    q = self.lib.props(r)
                    got = [q.obj("ObjValue")] if r.cls == "SeqVar_Object" else [self.lib.resolve(pkg, k) for k in refs(q.get("ObjList"))] if r.cls == "SeqVar_ObjectList" else []
                    targets.setdefault(str(v.get("LinkDesc")), []).extend(x for x in got if x)
        dp = self.lib.props(data)
        length, rate = float(dp.get("InterpLength", 5.0)), max(float(p.get("PlayRate", 1.0)), 1e-3)
        timing = {"start": round(start, 3), "length": length / rate, "loop": bool(p.get("bLooping")), "reverse": reverse}
        for gi in refs(dp.get("InterpGroups")):
            g = self.lib.resolve(pkg, gi)
            if g is None:
                continue
            gp = self.lib.props(g)
            actors = targets.get(str(gp.get("GroupName", "InterpGroup")), [])
            for ti in refs(gp.get("InterpTracks")):
                tr = self.lib.resolve(pkg, ti)
                if tr is None or self.lib.props(tr).get("bDisableTrack"):
                    continue
                for a in actors:
                    if tr.cls == "InterpTrackMove":
                        self._move(a, tr, length, rate, timing)
                    elif tr.cls == "InterpTrackAnimControl":
                        self._anim(a, g, tr, length, rate, timing)
                    elif tr.cls not in ("InterpTrackEvent", "InterpTrackDirector", "InterpTrackFade", "InterpTrackAkEvent", "InterpTrackSlomo"):
                        self.notes[f"{tr.cls} (animated property)"] += 1

    @staticmethod
    def name(actor: Ref) -> str:
        return f"{actor.pkg.name}.{actor.export.name}"

    def _move(self, actor: Ref, track: Ref, length, rate, timing) -> None:
        p, ap = self.lib.props(track), self.lib.props(actor)
        n = int(min(max(math.ceil(length / rate * FPS), 1), MAX_KEYS)) + 1
        t = np.linspace(0, length, n)
        pos = _curve(p.struct("PosTrack").get("Points") or [], t)
        rot = _curve(p.struct("EulerTrack").get("Points") or [], t)
        if not (p.struct("PosTrack").get("Points") or []):
            for si in refs(p.get("SubTracks")):         # one curve per axis
                s = self.lib.resolve(track.pkg, si)
                if s is None:
                    continue
                q = self.lib.props(s)
                axis = str(q.get("MoveAxis", "AXIS_TranslationX"))
                v = _curve(q.struct("FloatTrack").get("Points") or [], t, 1)[:, 0]
                (pos if "Translation" in axis else rot)[:, "XYZ".index(axis[-1])] = v
        rest = compose(ap.get("Location", (0, 0, 0)), ap.get("Rotation", (0, 0, 0)))
        relative = str(p.get("MoveFrame", "IMF_World")) == "IMF_RelativeToInitial"
        ignore = str(p.get("RotMode", "IMR_Keyframed")) != "IMR_Keyframed"
        k = 65536 / 360
        mats = []
        for a, b in zip(pos, rot):
            m = compose(a, (b[1] * k, b[2] * k, b[0] * k))
            if relative:
                m = m @ rest
            if ignore:
                m[:3, :3] = rest[:3, :3]
            mats.append(m)
        self._add(actor, {**timing, "type": "track", "matrices": mats[::-1] if timing["reverse"] else mats})

    def _anim(self, actor, group, track, length, rate, timing) -> None:
        seqs = [x for x in self.lib.props(track).get("AnimSeqs") or [] if isinstance(x, dict)]
        if seqs:
            sets = [self.lib.resolve(group.pkg, i) for i in refs(self.lib.props(group).get("GroupAnimSets"))]
            self.out.setdefault(self.name(actor), {})["anim"] = {**timing, "rate": rate, "span": length, "sets": [s for s in sets if s], "clips": [
                {"name": str(x.get("AnimSeqName")), "at": x.get("StartTime", 0.0), "from": x.get("AnimStartOffset", 0.0), "to": x.get("AnimEndOffset", 0.0),
                 "rate": x.get("AnimPlayRate", 1.0) or 1.0, "loop": bool(x.get("bLooping"))} for x in seqs]}

    def _add(self, actor: Ref, d: dict) -> None:
        ap = self.lib.props(actor)
        self.out.setdefault(self.name(actor), {}).setdefault("move", {
            **d, "rest": compose(ap.get("Location", (0, 0, 0)), ap.get("Rotation", (0, 0, 0)))})

    def track(self, name: str, fn, length: float, rest=None, fps: int = 60) -> str:
        """Movement given as a function of time instead of read from a level."""
        n = max(int(round(length * fps)), 1) + 1
        m = [fn(t) for t in np.linspace(0, length, n)]
        self.out[name] = {"move": {"type": "track", "matrices": m, "start": 0.0, "length": length, "loop": False, "rest": m[0] if rest is None else rest}}
        return name

    def spinning(self, actor: Ref, p) -> None:
        """Actors whose physics is a constant turn."""
        rate = p.get("RotationRate", (0, 0, 0))
        if str(p.get("Physics")) == "PHYS_Rotating" and any(rate):
            self._add(actor, {"type": "spin", "rate": [float(x) for x in rate], "euler": [float(x) for x in p.get("Rotation", (0, 0, 0))]})

    # -- result ------------------------------------------------------------
    def describe(self, used: dict) -> tuple[dict, dict]:
        """JSON entries and arrays for the movers in ``used`` (name -> parent name or None)."""
        doc, arrays = {}, {}
        for i, (name, parent) in enumerate(used.items()):
            m = self.out[name]["move"]
            d = {"parent": parent, "rest": to_blender(m["rest"]), "type": m["type"]}
            if m["type"] == "spin":
                k = math.pi / 32768
                (p, y, r), (dp, dy, dr) = m["euler"], m["rate"]
                # game rotator to Blender XYZ Euler angles, Y mirrored
                d["euler"], d["rate"] = [r * k, -p * k, -y * k], [dr * k, -dp * k, -dy * k]
            else:
                d.update({k: m[k] for k in ("start", "length", "loop")}, key=f"m{i}")
                arrays[f"m{i}"] = np.array([to_blender(x)[:12] for x in m["matrices"]], np.float32)
            doc[name] = d
        return doc, arrays
