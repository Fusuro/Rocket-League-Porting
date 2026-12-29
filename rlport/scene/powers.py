"""Rumble power-ups, played once with the game's meshes, effects and curves.

Every power lives in ``GameInfo_Items_SF`` as a SpecialPickup archetype. What a
match decides (who is aimed at, where the ball flies) is staged here: one car, an
opponent or the ball, and forces divided by the masses the game uses."""
from __future__ import annotations

import math

import numpy as np

from ..core.library import Library, Ref
from ..core.reader import ParseError
from .balls import field
from .extract import Scene
from .motion import _curve
from .transform import compose, rotation

PACKAGE = "GameInfo_Items_SF"
POWERS = {            # archetype: (name shown by the game, what it does)
    "SpecialPickup_BallFreeze": ("Freezer", "Freezes the ball in place"),
    "SpecialPickup_BallGrapplingHook": ("Grappling Hook", "Pulls your car to the ball"),
    "SpecialPickup_BallLasso": ("Plunger", "Pulls the ball to your car"),
    "SpecialPickup_BallSpring": ("Haymaker", "Punches the ball away"),
    "SpecialPickup_BallVelcro": ("Spikes", "The ball sticks to your car"),
    "SpecialPickup_BoostOverride": ("Disruptor", "Forces an opponent to boost"),
    "SpecialPickup_CarSpring": ("The Boot", "Kicks an opponent away"),
    "SpecialPickup_GravityWell": ("Magnetizer", "Attracts the ball"),
    "SpecialPickup_StrongHit": ("Power Hitter", "Hits the ball and opponents harder"),
    "SpecialPickup_Swapper": ("Swapper", "Trades places with an opponent"),
    "SpecialPickup_Tornado": ("Tornado", "Sweeps up cars and the ball"),
    "SpecialPickup_Batarang": ("Batarang", "Pulls the ball to the Batmobile"),
}
BALL_RADIUS, CAR_MASS, GRAVITY = 92.75, 180.0, -650.0
LEAD = 0.4            # seconds before the power is used


def _archetype(lib: Library, name: str) -> Ref:
    p = lib.package(PACKAGE)
    for e in p.exports if p else ():
        if e.name == name and e.class_name.startswith("SpecialPickup_"):
            return Ref(p, e)
    raise ParseError(f"{name} was not found in {PACKAGE}")


def listing(lib: Library) -> list:
    out = []
    for n, (t, what) in POWERS.items():
        try:
            icon = lib.props(_archetype(lib, n)).obj("ActiveIcon")
        except ParseError:
            continue
        out.append({"name": n, "title": t, "about": what, "icon": [icon.pkg.name, icon.path] if icon else None, "kind": "power", "state": "ok"})
    return out


def icon(lib: Library, name: str):
    from ..ue3.texture import load_pixels, read_texture
    r = lib.props(_archetype(lib, name)).obj("ActiveIcon")
    return load_pixels(read_texture(r.pkg, r.export), lib.tfc)


def _aim(d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    k = 32768 / math.pi
    return rotation((math.atan2(d[2], math.hypot(d[0], d[1])) * k, math.atan2(d[1], d[0]) * k, 0))


class Stage:
    def __init__(self, builder, name: str):
        self.b, self.lib = builder, builder.lib
        self.ref = _archetype(self.lib, name)
        self.p = self.lib.props(self.ref)
        self.sc: Scene = builder.scene(name)
        builder.sc = self.sc
        self.length = 3.0
        self.fns = {}

    # -- values ------------------------------------------------------------
    def curve(self, key):
        pts = (self.p.get(key) or {}).get("Points") or []
        return lambda t: float(_curve(pts, np.array([float(t)]), 1)[0, 0])

    def keys(self, key, start=0.0, span=1.0):
        """A curve of the power as animated material values."""
        pts = (self.p.get(key) or {}).get("Points") or []
        return [[start + p.get("InVal", 0.0) * span, float(p.get("OutVal", 0.0))] for p in pts]

    def rot(self, key):
        return self.p.get(key, (0, 0, 0))

    # -- actors ------------------------------------------------------------
    def car(self, team: int, at, name: str, path=None):
        """An Octane that stands in for a player; ``path(t)`` moves it."""
        m = compose(at)
        n = None
        if path is not None:
            n = self.sc.movers.track(name, lambda t: compose(path(t)), self.length)
        old = len(self.sc.objects), len(self.sc.effects)
        self.b.car({"body": "Body_Octane", "team": team}, into=self.sc, at=m, mover=n)
        for o in self.sc.objects[old[0]:]:
            o.group, o.category, o.name = f"ref{team}", "Reference cars", f"{('Player', 'Opponent')[team]} {o.name}"
        for e in self.sc.effects[old[1]:]:
            e["group"], e["category"] = f"ref{team}", "Reference cars"
        return self.b.socket, n

    def ball(self, at, path=None, overlay=None, scalars=None):
        r = self.lib.find("Ball_Default.Meshes.Ball_DefaultBall00", self.ref.pkg)
        n = self.sc.movers.track("ball", lambda t: compose(path(t)), self.length) if path else None
        o = self.b._place(self.sc, r, field(self.b, self.b.slots(r)), compose(at if path is None else path(0.0)), "Ball", "Ball", mover=n)
        if overlay is not None:              # drawn over the ball, a hair larger so both show
            m = self.b.variant(overlay, scalars)
            x = self.b._place(self.sc, r, [m] * max(len(o.materials), 1), compose(scale=1.004) @ compose(at if path is None else path(0.0)), "Ball overlay", "Power", mover=n)
            x.cast_shadow, x.sort = False, 1
        return n

    def mesh(self, ref: Ref, name: str, fn, scalars=None, materials=None, show=None, pose=None):
        n = self.sc.movers.track(name, fn, self.length, np.eye(4))
        mats = [self.b.variant(m, {k: v for k, v in (scalars or {}).items()}) for m in (materials or self.b.slots(ref))]
        o = self.b._place(self.sc, ref, mats, np.eye(4), name, "Power", mover=n)
        o.show, o.pose = show, pose
        return o

    def fx(self, key, matrix, delay=0.0, stop=None, mover=None, socket=None, params=None):
        ref = self.p.obj(key)
        if ref is None:
            return
        n = len(self.sc.effects), len(self.sc.objects)
        at = {}
        self.b.actor(self.sc, ref, socket or (lambda _: (compose(matrix) if np.ndim(matrix) == 1 else matrix, None)), "Power", None, params, "power", at)
        for e in self.sc.effects[n[0]:]:
            e["delay"] = e.get("delay", 0.0) + delay
            if stop is not None:
                e["stop"] = min(e.get("stop", 1e9), stop - delay)
            elif "stop" in e:
                e["stop"] = e["stop"]
            e["mover"] = mover
            e.pop("attach", None)
        for o in self.sc.objects[n[1]:]:
            o.mover = mover
            if delay:
                a, b = o.show or [0.0, 1e6]
                o.show = [a + delay, b + delay]

    def beam(self, key, start, target, delay, stop):
        ref = self.p.obj(key)
        if ref is None:
            return
        self.sc.effects.append({"name": ref.export.name, "system": self.sc.fx.system(ref), "actor": self.ref.export.name, "level": self.sc.name, "category": "Power", "matrix": compose(start),
                                "params": {"@target": {"v": [float(b - a) for a, b in zip(start, target)]}, str(self.p.get("BeamPSParam", "Alpha")).lower(): {"v": [1.0]}},
                                "mover": None, "delay": delay, "stop": stop - delay, "group": "power"})

    def staged(self, text):
        self.notes = [*getattr(self, "notes", []), text]


def _flight(p0, v, t0):
    """Ball or car thrown at ``t0``: gravity and a bounce on the floor."""
    p0, v = np.asarray(p0, float), np.asarray(v, float)
    floor = p0[2]

    def at(t):
        t = max(t - t0, 0.0)
        z, vz = floor, v[2]
        left = t
        for _ in range(6):
            fall = 2 * vz / -GRAVITY if vz > 1 else 0.0
            if left < fall:
                z = floor + vz * left + 0.5 * GRAVITY * left * left
                break
            left, vz = left - fall, vz * 0.6
            if fall == 0:
                break
        return p0[0] + v[0] * t, p0[1] + v[1] * t, z
    return at


BALL = (1100.0, 0.0, BALL_RADIUS)


def _spring(s: Stage, target_car=False, rope=False):
    """Something on a spring or rope shot at a target, then drawn back or fading."""
    p, g = s.p, s.p.get
    start = np.array([0.0, 0.0, 45.0])
    aim = np.array([BALL[0], 0.0, 45.0 if target_car else BALL_RADIUS])
    d = aim - start
    dist = float(np.linalg.norm(d))
    d, R = d / dist, np.eye(4)
    R[:3, :3] = _aim(d)[:3, :3]
    reach, grow, after = dist - float(g("HitDistanceOffset", 100)), s.curve("SpringLengthCurve"), s.curve("AfterHitLengthCurve")
    hit = next(t for t in np.arange(0, 3, 1 / 240) if grow(t) >= reach)
    fade, wobble = float(g("AfterSpringDuration", 1.0)), bool((g("AfterHitLengthCurve") or {}).get("Points"))
    th = LEAD + hit
    end = th + fade
    s.length = end + (0.6 if rope else 1.6)
    if rope:                      # the target follows the rope home
        home = 230.0

        def ball(t):
            x = min(max((t - th) / fade, 0.0), 1.0)
            return (BALL[0] - (BALL[0] - home) * x * x * (3 - 2 * x), 0.0, BALL[2])
        s.staged("how fast the ball is pulled depends on the match; it is drawn home while the rope lasts")

        def length(t):
            return min(grow(max(t - LEAD, 0)), reach) if t < th else max(np.linalg.norm(np.array(ball(t)) - start) - float(g("HitDistanceOffset", 100)), 1.0)
    else:
        mass = CAR_MASS if target_car else 30.0
        v = d * float(g("Force", 0)) / mass + np.array([0, 0, float(g("VerticalForce", 0)) / mass])
        ball = _flight(aim if target_car else BALL, v * min(1.0, 6000 / max(np.linalg.norm(v), 1)), th)
        s.staged("the flight after the hit uses the power's force and the game's masses, without other cars or walls")

        def length(t):
            return min(grow(max(t - LEAD, 0)), reach) if t < th else reach * (after(t - th) if wobble else 1.0)
    scalars = {str(g("FadeOutParam", "Transition")): [[0.0, 1.0], *s.keys("FadeOutCurve", th)]}
    show = [LEAD, end]
    spring, tip = p.obj("SpringMesh"), p.obj("HittingMesh")
    from ..ue3.staticmesh import read_static_mesh
    lo, hi = (f(read_static_mesh(spring.pkg, spring.export).lods[0].positions, 0) for f in (np.min, np.max))
    axis = int(np.argmax(hi - lo))                # the long side of the spring or rope
    size = np.array(g("SpringMeshScale", (1, 1, 1)), float)

    def stretch(t):
        k = size.copy()
        k[axis] = max(length(t), 1.0) / hi[axis]
        return compose(rot=s.rot("SpringRotationOffset"), scale3=tuple(k)) @ R @ compose(tuple(start))
    turn = float(g("SpinSpeed", 0))

    def head(t):
        spin = compose(rot=(0, turn * max(min(t, th) - LEAD, 0), 0)) if turn else np.eye(4)
        return compose(scale3=tuple(g("HittingMeshScale", (1, 1, 1)))) @ spin @ compose(rot=s.rot("HittingRotationOffset")) @ R @ compose(tuple(start + d * length(t)))
    s.mesh(spring, "Rope" if rope else "Spring", stretch, scalars, show=show)
    s.mesh(tip, tip.export.name, head, scalars, show=show)
    s.car(0, (0, 0, 0), "player")
    if target_car:
        s.car(1, (BALL[0], 0, 0), "opponent", lambda t: tuple(np.array(ball(t)) - (0, 0, 45.0)))
    else:
        s.ball(BALL, ball)
    s.fx("ShootFXArchetype", tuple(start), LEAD)
    s.fx("HitFXArchetype", tuple(start + d * reach), th)


def _grapple(s: Stage):
    p, g = s.p, s.p.get
    start, aim = np.array([0.0, 0.0, 45.0]), np.array(BALL)
    grow, off = s.curve("RopeLengthCurve"), float(g("HitDistanceOffset", 35)) + BALL_RADIUS
    dist = float(np.linalg.norm(aim - start))
    d = (aim - start) / dist
    hit = next(t for t in np.arange(0, 3, 1 / 240) if grow(t) >= dist - off)
    th, acc = LEAD + hit, float(g("Force", 9e5)) / CAR_MASS
    far = dist - 260.0                     # the hook lets go when the car touches the ball
    end = th + math.sqrt(2 * far / acc)
    s.length = end + 1.0
    s.staged("the car is pulled with the hook's force and the game's car mass")
    car = lambda t: (min(0.5 * acc * max(t - th, 0.0) ** 2, far), 0.0, 0.0)
    show = [LEAD, end]
    R = np.eye(4)
    R[:3, :3] = _aim(d)[:3, :3]

    def tip(t):
        return start + d * min(grow(max(t - LEAD, 0)), dist - off)

    def rope(t):
        a = start + d * car(t)[0]
        return compose(scale3=(max(np.linalg.norm(tip(t) - a), 1.0) / float(g("RopeMeshInitialSize", 1024)), *g("RopeMeshScale", (1, 1, 1))[1:])) @ R @ compose(tuple(a))
    s.mesh(p.obj("RopeMesh"), "Rope", rope, show=show)
    clip = lambda k, at, n: {"name": str(g(k)), "at": at, "from": 0.0, "to": 0.0, "rate": 1.0, "loop": False}
    s.mesh(p.obj("HookMesh"), "Hook", lambda t: compose(scale3=tuple(g("HookMeshScale", (1, 1, 1)))) @ compose(rot=s.rot("HookRotationOffset")) @ R @ compose(tuple(tip(t))), show=show,
           pose={"start": 0.0, "length": s.length, "loop": False, "rate": 1.0, "sets": [p.obj("HookAnimSet")], "clips": [clip("HookClosedAnim", 0.0, 0), clip("HookOpenAnim", th, 1)]})
    s.car(0, (0, 0, 0), "player", car)
    s.ball(BALL)


def _freeze(s: Stage):
    hold, stop = float(s.p.get("ActivationDuration", 4.0)), float(s.p.get("TimeToStop", 0.5))
    s.length = LEAD + hold + 1.8
    at = (900.0, 0.0, 260.0)
    v = 1400.0

    def path(t):                          # still moving when hit, stopped after TimeToStop
        t = min(t - LEAD, stop)
        y = v * t if t < 0 else v * (t - t * t / (2 * stop))
        return at[0], y - v * stop / 2, at[2]
    end = path(9)
    name = str(s.p.get("FreezeMaterialParam", "IceTransition"))
    s.ball(at, path, s.p.obj("FreezeMIC"), {name: [[0.0, 0.0], *s.keys("FreezeInterpTime", LEAD, hold)]})
    s.car(0, (0, 0, 0), "player")
    s.fx("FreezeFXArchetype", end, LEAD, LEAD + hold)
    s.fx("FreezeBreakFXArchetype", end, LEAD + hold)


def _magnet(s: Stage):
    hold = float(s.p.get("ActivationDuration", 6.0))
    s.length = LEAD + hold + 1.0
    at = (720.0, 0.0, 200.0)
    c = [[t, v] for t, v in s.keys("BallMICCurve", LEAD, 1.0)]
    end = LEAD + hold
    s.ball(at, None, s.p.obj("BallMIC"), {str(s.p.get("BallMICParam", "MagnetTransition")): [[0.0, 0.0], [LEAD, 0.0], *c[1:], [end - 0.2, 1.0], [end, 0.0]]})
    s.car(0, (0, 0, 0), "player")
    s.fx("PickupFXArchetype", (0, 0, 40.0), LEAD, end)
    s.fx("BallFXArchetype", at, LEAD, end)
    s.beam("BeamPSArchetype", (60.0, 0.0, 45.0), at, LEAD, end)
    s.staged("the ball is held still; in a match it drifts towards the car")


def _spikes(s: Stage):
    g = s.p.get
    stick = 1.4
    tail = float(g("AfterHitDuration", 4.5))
    s.length = LEAD + stick + tail + 1.0
    grow, held = s.curve("MeshScaleCurve"), s.curve("HitMeshScaleCurve")
    off = np.array(g("BallOffset", (180, 0, 105)), float) + (0, 0, 17)
    hit = LEAD + stick

    def scale(t):
        k = grow(t - LEAD) if t < hit else held(t - hit)
        return compose(scale=max(k if t >= LEAD else 0.0, 1e-3)) @ compose((0, 0, 35.0))
    away = _flight(off, (900.0, 0, 250.0), hit + tail)

    def ball(t):
        if t < hit:
            x = t / hit
            return tuple(np.array([1000.0, 0.0, BALL_RADIUS]) * (1 - x) + off * x)
        return away(t)
    m = s.p.obj("Mesh")
    s.mesh(m, "Spikes", scale, show=[LEAD, hit + tail])
    s.car(0, (0, 0, 0), "player")
    s.ball(BALL, ball)
    s.staged("the ball rolls onto the spikes and drops off when they run out")


def _disrupt(s: Stage):
    hold = float(s.p.get("ActivationDuration", 5.0))
    s.length = LEAD + hold + 1.0
    s.car(0, (0, 0, 0), "player")
    socket, _ = s.car(1, (1100.0, 0, 0), "opponent")
    s.beam("BeamPS", (60.0, 0.0, 45.0), (1100.0, 0.0, 45.0), LEAD, LEAD + 1.4)
    ex = s.b.exhausts
    s.fx("OtherCarFXArchetype", None, LEAD, LEAD + hold, socket=lambda n: (socket(ex[0] if n == "RocketBoost" and ex else n)[0], None))


def _hitter(s: Stage):
    speed, x = 1410.0, 900.0
    hit = LEAD + 1.0 + (x - 60 - BALL_RADIUS) / speed
    s.length = hit + 1.8
    car = lambda t: (speed * min(max(t - LEAD - 1.0, 0), hit - LEAD - 1.0 + 0.35), 0.0, 0.0)
    v = np.array([speed * float(s.p.get("BallHitForce", 1.5)) * 1.6, 0.0, 700.0])
    s.ball((x, 0, BALL_RADIUS), _flight((x, 0, BALL_RADIUS), v, hit))
    socket, n = s.car(0, (0, 0, 0), "player", car)
    s.fx("PickupFXArchetype", None, LEAD, s.length - 0.4, mover=n, socket=lambda k: (compose((0, 0, 17.0)) if k == "None" else socket(k)[0], None))
    s.fx("BallHitFXArchetype", (x - BALL_RADIUS, 0.0, BALL_RADIUS), hit)
    s.staged("the hit is staged: a car at full driving speed against a resting ball")


def _swap(s: Stage):
    far = 1100.0
    keys = [e for e in ("OwnCarFX",)]
    ref = s.p.obj(keys[0])
    sysm = next((x["system"] for x in s.sc.fx.actor(ref) if x["kind"] == "particles"), None) if ref else None
    late = max([e["required"]["delay"] for e in s.sc.fx.systems[sysm]["emitters"]] + [0.0]) if sysm else 0.0
    at = LEAD + (late or 1.0)
    s.length = at + 2.0
    s.car(0, (0, 0, 0), "player", lambda t: (0.0 if t < at else far, 0, 0))
    s.car(1, (far, 0, 0), "opponent", lambda t: (far if t < at else 0.0, 0, 0))
    s.fx("OwnCarFX", (0, 0, 35.0), LEAD)
    s.fx("OtherCarFX", (far, 0, 35.0), LEAD)
    s.staged("the cars trade places when the last burst of the effect starts")


def _tornado(s: Stage):
    g = s.p.get
    hold = float(g("ActivationDuration", 8.0))
    s.length = LEAD + hold + 1.0
    off = np.array(g("Offset", (0, 0, 0)), float) + (0, 0, 17)
    mats = [s.p.obj(f"TornadoMIC{i}") for i in range(4)]
    fade = {"Opacity": [[0.0, 0.0], *s.keys("OpacityCurve", LEAD, hold)]}
    s.mesh(s.p.obj("TornadoMesh"), "Tornado", lambda t: compose(scale3=tuple(g("MeshScale", (1, 1, 1)))) @ compose(tuple(off)), fade, mats, show=[LEAD, LEAD + hold])
    s.car(0, (0, 0, 0), "player")
    s.fx("PickupFXArchetype", (0.0, 0.0, 17.0), LEAD, LEAD + hold)
    s.staged("the storm is drawn at rest over the car")


STAGES = {
    "SpecialPickup_BallSpring": _spring, "SpecialPickup_CarSpring": lambda s: _spring(s, True), "SpecialPickup_BallLasso": lambda s: _spring(s, rope=True),
    "SpecialPickup_Batarang": lambda s: _spring(s, rope=True), "SpecialPickup_BallGrapplingHook": _grapple, "SpecialPickup_BallFreeze": _freeze, "SpecialPickup_GravityWell": _magnet,
    "SpecialPickup_BallVelcro": _spikes, "SpecialPickup_BoostOverride": _disrupt, "SpecialPickup_StrongHit": _hitter, "SpecialPickup_Swapper": _swap, "SpecialPickup_Tornado": _tornado,
}


def build(builder, name: str) -> Scene:
    if name not in STAGES:
        raise ParseError(f"unknown power {name}")
    s = Stage(builder, name)
    STAGES[name](s)
    s.sc.one_shot, s.sc.timeline = True, round(s.length, 3)
    s.sc.notes = [f"{POWERS[name][0]}: {n}" for n in getattr(s, "notes", [])]
    builder.studio(s.sc)
    return s.sc
