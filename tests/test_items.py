"""Vehicles, boosts, goal explosions and Rumble powers, with the installed game. Skipped when it is missing."""
import collections
import json
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from rlport import paths
from rlport.blender import bridge

from tests import test_game

GAME, run_cli = test_game.GAME, test_game.Arena.run_cli
CAR = {"body": "Body_Octane", "wheels": "WHEEL_Atlantis", "boost": "Boost_Flamethrower", "hat": "Hat_Crown", "antenna": "Antenna_8Ball", "paints": {"wheels": 3}, "team": 0}
RIG = r'''
import json, sys
sys.path.insert(0, "blender_addon")
import bpy, rl_porting
from rl_porting import vehicle
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
rl_porting.run_import(sys.argv[-1], {})
sc, root = bpy.context.scene, next(iter(vehicle.roots()))
rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
def pose(**v):
    for k, x in v.items():
        root[k.replace("_", " ")] = x
    root.update_tag()
    bpy.context.view_layer.update()
    e = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return {b.name: [list(r) for r in e.matrix_world @ b.matrix] for b in e.pose.bones}
far = lambda a, b: max(abs(p - q) for n in a for r, s in zip(a[n], b[n]) for p, q in zip(r, s))
rest = pose()
out = {"steer": far(rest, pose(Steering=0.5)), "drop": far(pose(Steering=0.0), pose(Suspension_Front_Left=1.0))}
pose(Suspension_Front_Left=0.0)
out["back"] = far(rest, pose())
sc.frame_end = 60
root["Boosting"] = True
vehicle.new_path(root)
vehicle.update(root)
out["baked"] = sum("rl_baked" in o for o in bpy.data.objects)
place = lambda f: (sc.frame_set(f), root.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation.copy())[1]
out["moved"] = (place(40) - place(1)).length
print("RESULT " + json.dumps(out))
'''


SPRING = r'''
import json, sys
sys.path.insert(0, "blender_addon")
import bpy, rl_porting
rl_porting.run_import(sys.argv[-1], {})
bpy.context.scene.frame_set(1 + round(bpy.context.scene.render.fps * 0.9))
e = bpy.data.objects["Spring"].evaluated_get(bpy.context.evaluated_depsgraph_get())
x = [(e.matrix_world @ v.co).x for v in e.data.vertices]
print("RESULT " + json.dumps({"length": max(x) - min(x)}))
'''

HORSE = r'''
import json, os, sys
sys.path.insert(0, "blender_addon")
import bpy, numpy as np, rl_porting
from rl_porting import motion
rl_porting.run_import(sys.argv[-1], {})
d, here = json.load(open(sys.argv[-1], encoding="utf-8")), os.path.dirname(sys.argv[-1])
o = next(o for o in d["objects"] if o.get("pose"))
a = dict(np.load(os.path.join(here, d["meshes"][o["mesh"]]["lods"][0])))
keys = np.load(os.path.join(here, "lighting", "motion.npz"))[o["pose"]["key"]]
sc = bpy.context.scene
f = 1 + sc.render.fps * 24 / o["pose"]["fps"]
sc.frame_set(int(f), subframe=f - int(f))
me = next(x for x in bpy.data.objects if x.get("rl_mesh") == o["mesh"]).evaluated_get(bpy.context.evaluated_depsgraph_get()).data
co, no, ta = motion.skin(a, keys[24])
got = np.empty(len(me.vertices) * 3, np.float32)
me.attributes["rl_normal"].data.foreach_get("vector", got)
got = got.reshape(-1, 3)
print("RESULT " + json.dumps({"vertices": len(got) - len(co), "normals": float((got * no).sum(1).min())}))
'''


@unittest.skipUnless(GAME, "Rocket League is not installed")
class Items(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        jobs = {"car": ["car", "--spec", json.dumps(CAR), "--name", "Car"], "boost": ["boost", "Boost_Flamethrower"],
                "explosion": ["explosion", "explosion_Dragon"], "inky": ["boost", "boost_inky"], "atom": ["boost", "boost_singleatom"], "toon": ["explosion", "Explosion_toon"], "power": ["power", "SpecialPickup_Tornado"],
                "spring": ["power", "SpecialPickup_BallSpring"], "horse": ["explosion", "explosion_horse_hind_legs"]}
        run_cli("items")                                # builds the catalogue once, before the others need it
        with ThreadPoolExecutor(4) as pool:
            done = pool.map(lambda a: run_cli("item", *a, "--out", cls.tmp.name, "--max-texture", "128"), jobs.values())
        cls.scenes = {k: next(x for x in r if x["t"] == "item")["scene"] for k, r in zip(jobs, done)}
        cls.docs = {}
        for k, p in cls.scenes.items():
            with open(p, encoding="utf-8") as f:
                cls.docs[k] = json.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_effects_that_are_easy_to_miss(self):
        """One waits for all of its events, the other's effect has the same name as the product."""
        for k in ("inky", "toon"):
            with open(self.scenes[k], encoding="utf-8") as f:
                d = json.load(f)
            self.assertTrue(d["effects"] and all(d["systems"][e["system"]]["emitters"] for e in d["effects"]), k)

    def test_catalogue(self):
        kinds = collections.Counter(i["kind"] for i in run_cli("items")[-1]["data"]["items"])
        for k in ("body", "skin", "wheels", "boost", "explosion", "hat", "antenna", "finish"):
            self.assertGreater(kinds[k], 50, k)
        d = run_cli("items", "--kind", "boost")[-1]["data"]
        self.assertEqual({i["kind"] for i in d["items"]}, {"boost"})

    def test_everything_is_on_disk(self):
        for k, d in self.docs.items():
            root = os.path.dirname(self.scenes[k])
            self.assertEqual(d["kind"], {"inky": "boost", "atom": "boost", "toon": "explosion", "spring": "power", "horse": "explosion"}.get(k, k))
            for m in d["meshes"].values():
                self.assertTrue(os.path.isfile(os.path.join(root, m["lods"][0])), m["name"])
            for o in d["objects"]:
                self.assertIn(o["mesh"], d["meshes"])

    def test_rings_turn_around_their_own_axis(self):
        moved = {k: m["vertex"] for k, m in self.docs["atom"]["materials"].items() if "Rot" in k and m.get("vertex")}
        self.assertGreater(len(moved), 3)
        for k, v in moved.items():
            self.assertEqual(v["unknown"], [], k)
            self.assertNotIn("OBJECTBOUNDS", {n[1] for n in v["nodes"] if n[0] == "in"}, k)

    def test_car_has_its_parts(self):
        d = self.docs["car"]
        self.assertEqual(sum(o.get("wheel") is not None for o in d["objects"]) >= 4, True)
        self.assertEqual(len(d["car"]["wheels"]), 4)
        self.assertTrue(any("Crown" in o["mesh"] for o in d["objects"]))
        self.assertTrue(any(e.get("state") == "boost" for e in d["effects"]))

    def test_moving_items_move(self):
        self.assertTrue(self.docs["explosion"]["timeline"])
        self.assertTrue(self.docs["explosion"]["effects"])
        self.assertTrue(self.docs["power"]["timeline"])
        trail = [e for e in self.docs["boost"]["effects"] if e.get("state") == "boost" and "flare" not in e["system"].lower()]
        self.assertTrue(trail and all(e["speed"] for e in trail))

    @unittest.skipUnless(bridge.find_blenders(), "Blender is not installed")
    def test_spring_stretches(self):
        self.assertGreater(self._blender(SPRING, "spring")["length"], 5)

    @unittest.skipUnless(bridge.find_blenders(), "Blender is not installed")
    def test_bones_turn_the_normals(self):
        d = self._blender(HORSE, "horse")
        self.assertEqual(d["vertices"], 0)
        self.assertGreater(d["normals"], 0.99)

    def _blender(self, code, name):
        p = os.path.join(self.tmp.name, name + ".py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(code)
        r = subprocess.run([bridge.find_blenders()[0], "-b", "--factory-startup", "-P", p, "--", self.scenes[name]], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=paths.ROOT)
        line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
        self.assertIsNotNone(line, r.stdout[-1500:] + r.stderr[-1500:])
        return json.loads(line[7:])

    @unittest.skipUnless(bridge.find_blenders(), "Blender is not installed")
    def test_vehicle_controls(self):
        d = self._blender(RIG, "car")
        self.assertGreater(d["steer"], 0.1)
        self.assertGreater(d["drop"], 0.01)
        self.assertLess(d["back"], 1e-4)
        self.assertGreater(d["baked"], 0)
        self.assertGreater(d["moved"], 5)

    @unittest.skipUnless(bridge.find_blenders(), "Blender is not installed")
    def test_blend_files(self):
        def export(k):
            return [x for x in run_cli("export", self.scenes[k], "--formats", "blend,png") if x["t"] == "item"]
        with ThreadPoolExecutor(2) as pool:
            for items in pool.map(export, ("explosion", "power")):
                self.assertEqual({x["kind"] for x in items}, {"blend", "png"})


@unittest.skipUnless(GAME, "Rocket League is not installed")
class Pitch(unittest.TestCase):
    """What was asked for on every arena, checked on one with grass."""

    def test_boost_pads_and_grass(self):
        with tempfile.TemporaryDirectory() as t:
            run_cli("extract", "Stadium_P", "--out", t, "--max-texture", "32")
            with open(os.path.join(t, "DFH Stadium", "scene.json"), encoding="utf-8") as f:
                d = json.load(f)
        seen, shown = collections.Counter(), [o for o in d["objects"] if not o["hidden"]]
        for o in shown:
            if "boostpad" in o["mesh"].lower():
                for m in o.get("instances") or [o["matrix"]]:
                    seen[(o["mesh"], *(round(m[i], 1) for i in (3, 7, 11)))] += 1
        self.assertTrue(seen)
        self.assertEqual(max(seen.values()), 1)
        self.assertEqual(sum("boost" in e["system"].lower() for e in d["effects"]), 6)       # the orbs
        self.assertFalse([o["name"] for o in shown if "Floor_Thick" in o["mesh"]])
        self.assertTrue([o["name"] for o in d["objects"] if "Floor_Thick" in o["mesh"]])


if __name__ == "__main__":
    unittest.main()
