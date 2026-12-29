"""End-to-end tests with the installed game. Skipped when it is missing."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from rlport import paths
from rlport.blender import bridge
from rlport.core.install import detect

GAME = detect()
MAP = os.environ.get("RLPORT_TEST_MAP", "Labs_Octagon_P")


@unittest.skipUnless(GAME, "Rocket League is not installed")
class Arena(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_cli("extract", MAP, "--out", cls.tmp.name, "--max-texture", "256")
        cls.dir = os.path.join(cls.tmp.name, next(d for d in os.listdir(cls.tmp.name) if os.path.isfile(os.path.join(cls.tmp.name, d, "scene.json"))))
        cls.scene = os.path.join(cls.dir, "scene.json")
        with open(cls.scene, encoding="utf-8") as f:
            cls.doc = json.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def run_cli(*args):
        r = subprocess.run([sys.executable, "-m", "rlport", "--json", *args], capture_output=True, text=True, cwd=paths.ROOT)
        if r.returncode:
            raise AssertionError(r.stdout[-1500:] + r.stderr[-1500:])
        return [json.loads(x) for x in r.stdout.splitlines()]

    def test_everything_is_on_disk(self):
        d = self.doc
        self.assertEqual(d["report"]["problems"], [])
        self.assertTrue(d["objects"] and d["lights"])
        for t in d["textures"].values():
            if t.get("file"):
                self.assertTrue(os.path.isfile(os.path.join(self.dir, t["file"])), t["name"])
        for o in d["objects"]:
            self.assertIn(o["mesh"], d["meshes"])

    def test_faces_agree_with_normals(self):
        good = total = 0
        for m in self.doc["meshes"].values():
            with np.load(os.path.join(self.dir, m["file"])) as z:
                p, n = z["co"][z["ix"]], z["no"][z["ix"]].mean(1)
            f = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            good += ((f * n).sum(1) > 0).sum()
            total += (np.linalg.norm(f, axis=1) > 1e-9).sum()
        self.assertGreater(good / total, 0.97)

    def test_repeat_extraction_leaves_no_old_files(self):
        self.run_cli("extract", MAP, "--out", self.tmp.name, "--max-texture", "256")
        with open(self.scene, encoding="utf-8") as f:
            d = json.load(f)
        used = {os.path.basename(t["file"]) for t in d["textures"].values() if t.get("file")}
        self.assertEqual({n for n in os.listdir(os.path.join(self.dir, "textures")) if n != "baked" and n != "opengl_normals"}, used)

    def test_preview_draws(self):
        from rlport.gl.api import E, Offscreen
        from rlport.gl.renderer import Data, Renderer, camera
        off = Offscreen()
        g = off.gl
        r = Renderer(g)
        r.load(Data(self.scene))
        while r.step(0.1):
            pass
        self.assertEqual(r.errors, [])
        t = g.texture(None, E["RGBA8"], E["RGBA"], E["UBYTE"], (320, 180), mip=False)
        fb = g.gen("Framebuffers")
        g.BindFramebuffer(E["FB"], fb)
        g.FramebufferTexture2D(E["FB"], E["COLOR0"], E["TEX2D"], t, 0)
        r.render(camera(np.array([20.0, -20, 9]), np.array([-1.0, 1, -0.3]), np.array([0, 0, 1.0]), 1.4, 16 / 9), 320, 180, fb)
        g.BindFramebuffer(E["FB"], fb)
        self.assertGreater(g.read(0, 0, 320, 180, typ=E["UBYTE"])[..., :3].std(), 8)
        self.assertEqual(g.GetError(), 0)

    @unittest.skipUnless(bridge.find_blenders(), "Blender is not installed")
    def test_export_formats(self):
        out = os.path.join(self.tmp.name, "out")
        items = [x for x in self.run_cli("export", self.scene, "--formats", "blend,glb,gltf,fbx,obj,png", "--out", out) + self.run_cli("export", self.scene, "--target", "c4d", "--out", out) if x["t"] == "item"]
        self.assertEqual({x["kind"] for x in items}, set(bridge.FORMATS))
        for x in items:
            self.assertGreater(x["size"], 5000)


if __name__ == "__main__":
    unittest.main()
