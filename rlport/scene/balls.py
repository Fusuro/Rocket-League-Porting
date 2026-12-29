"""The balls of the game: the standard one and those of mutators and limited time modes.

Each is an archetype with a mesh, its own materials and an effect actor. The names
players see are in a text file with a key of its own, so the ones here are written by hand. Archetypes
that only differ in how they bounce or score are left out."""
from __future__ import annotations

import numpy as np

from ..core.library import Library, Ref
from ..core.reader import ParseError
from ..ue3.staticmesh import read_static_mesh
from .transform import compose

BALLS = {             # archetype: (package, name, where it is played)
    "Ball_Default": ("GameInfo_Soccar_SF", "Default Ball", "Soccar and most other modes"),
    "Ball_Puck": ("Mutators_Balls_SF", "Puck", "Snow Day"),
    "Ball_BasketBall_Mutator": ("Mutators_Balls_SF", "Basketball", "Hoops"),
    "Ball_Breakout": ("Mutators_Balls_SF", "Dropshot Ball", "Dropshot"),
    "CubeBall": ("Mutators_Balls_SF", "Cube", "Mutator"),
    "Ball_Beachball": ("Mutators_Balls_SF", "Beach Ball", "Beach Ball"),
    "Ball_Anniversary": ("Mutators_Balls_SF", "Anniversary Ball", "Mutator"),
    "Ball_Football": ("Mutators_Balls_SF", "Football", "Gridiron"),
    "Ball_Haunted": ("Mutators_Balls_SF", "Haunted Ball", "Ghost Hunt"),
    "Ball_Fire": ("Mutators_Balls_SF", "Heatseeker Ball", "Heatseeker"),
    "Ball_SpookyCube": ("Mutators_Balls_SF", "Pumpkin Cube", "Halloween modes"),
    "Ball_Egg": ("Mutators_Balls_SF", "Egg", "Easter modes"),
    "Ball_Ekin": ("Mutators_Balls_SF", "Nike Ball", "Nike FC Showdown"),
    "Ball_PizzaPuck": ("Mutators_Balls_SF", "Pizza Puck", "Limited time mode"),
    "Ball_Shoe": ("Mutators_Balls_SF", "Stars and Stripes Ball", "Limited time mode"),
    "Ball_Strike": ("Mutators_Balls_SF", "Soccer Ball", "Limited time mode"),
    "ball_luminousairplane": ("Mutators_Balls_SF", "Jordan Ball", "Limited time mode"),
    "Ball_WorldCup": ("Mutators_Balls_SF", "World Cup Ball", "Limited time mode"),
    "Ball_Fire_Obstacle": ("Mutators_SF", "Fireball", "Limited time mode"),
}
GROUND = {"GroundLinePSC", "GroundDecal"}          # the marker under a flying ball belongs to the match display


def _archetype(lib: Library, name: str) -> Ref:
    if name not in BALLS:
        raise ParseError(f"unknown ball: {name}")
    p = lib.package(BALLS[name][0])
    for e in p.exports:
        if e.name == name and e.class_name.startswith("Ball_") and e.class_name.endswith("_TA"):
            return Ref(p, e)
    raise ParseError(f"{name} was not found in {BALLS[name][0]}")


def listing(lib: Library) -> list:
    out = []
    for n, (package, title, about) in BALLS.items():
        try:
            _archetype(lib, n)
        except (ParseError, OSError):
            continue
        out.append({"name": n, "title": title, "about": about, "kind": "ball", "state": "ok"})
    return out


def field(b, mats: list) -> list:
    """Ball materials light up behind the goal line, a plane the match keeps up to date; put it far away."""
    return [b.variant(m, None, {"GoalPlaneLocation": (-1e6, 0.0, 0.0, 1.0)}) for m in mats]


def build(b, name: str, title: str = ""):
    """The ball resting on the ground, with what it always shows and its trail at high speed."""
    lib, ref = b.lib, _archetype(b.lib, name)
    p = lib.props(ref)
    sc = b.sc = b.scene(title or BALLS[name][1])
    c = p.obj("StaticMesh")
    q = lib.props(c) if c else None
    mesh = q.obj("StaticMesh") if q else None
    if mesh is None:
        raise ParseError(f"{name} has no mesh")
    own = [lib.resolve(c.pkg, i) for i in q.get("Materials") or ()]
    local = b.ex._local(q)
    at = read_static_mesh(mesh.pkg, mesh.export).lods[0].positions
    low = float((np.c_[at, np.ones(len(at))] @ local)[:, 2].min())
    base = compose((0.0, 0.0, -low))
    b._place(sc, mesh, field(b, b.slots(mesh, own)), local @ base, BALLS[name][1], "Ball")
    fx = p.obj("FXActorArchetype")
    if fx is not None:
        states = {"Spawned": "idle", "BreakoutStrength0": "idle"}
        n = len(sc.effects)
        b.actor(sc, fx, lambda _: (base, None), "Ball effect", states, {"trailopacity": {"v": [1.0]}, "trailintensity": {"v": [1.0]}}, "ball", drop=GROUND)
        for e in sc.effects[n:]:
            if "trail" in e["name"].lower():         # the game fades it in with the speed of the ball
                e["state"], e["speed"] = "supersonic", [2300.0, 0.0, 0.0]      # cm/s
    b.studio(sc)
    return sc
