"""Tests that need no game files."""
import collections
import json
import os
import struct
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from rlport.app.store import BUILTIN, EXPORT, EXTRACT
from rlport.blender import bridge
from rlport.core import package
from rlport.core.install import validate
from rlport.core.reader import ParseError
from rlport.export.images import cube_to_equirect, shrink, write_hdr
from rlport.gl import glsl, shared
from rlport.gl.textures import read_hdr
from rlport.shader.evaluate import evaluate


class Images(unittest.TestCase):
    def test_hdr_round_trip(self):
        a = np.random.default_rng(1).random((8, 16, 3)).astype(np.float32) * 20
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.hdr")
            write_hdr(p, a)
            b = read_hdr(p)
        self.assertLess(np.abs(a - b).max(), 0.2)

    def test_shrinking_ignores_alpha(self):
        a = np.zeros((8, 8, 4), np.uint8)
        a[..., 0] = 200                      # colour under a fully transparent alpha
        self.assertEqual(np.asarray(shrink(Image.fromarray(a), 2, 2))[0, 0].tolist(), [200, 0, 0, 0])

    def test_cube_axes(self):
        faces = [np.full((4, 4, 1), i, np.float32) for i in range(6)]
        pan = cube_to_equirect(faces, 64)[..., 0]
        self.assertEqual(pan[0, 0], 4)       # up
        self.assertEqual(pan[-1, 0], 5)      # down
        self.assertEqual(set(np.unique(pan[16])), {0, 1, 2, 3})


class Graphs(unittest.TestCase):
    def test_numpy(self):
        nodes = [["in", "TEXCOORD0", 0], ["c", 2.0], ["mul", 0, 1], ["frac", 2], ["ge", 0, 1], ["sel", 4, 1, 3]]
        v = evaluate(nodes, {"o": [5]}, lambda n, c: np.array([0.75, 3.0], np.float32), None)["o"][0]
        np.testing.assert_allclose(v, [0.5, 2.0])

    def test_glsl_text(self):
        nodes = [["in", "TEXCOORD0", 0], ["in", "TEXCOORD0", 1], ["tex", "A.b", 0, 0, 1], ["tex", "A.b", 1, 0, 1], ["add", 2, 3]]
        code, units = glsl.graph(nodes)
        self.assertEqual(units, ["A.b"])
        self.assertEqual(code.count("texture("), 1)      # one fetch for both channels
        self.assertIn("float n4=n2+n3;", code)


class Maths(unittest.TestCase):
    def test_tone_curve_is_continuous(self):
        x, y, z, _ = shared.curve()
        self.assertAlmostEqual(z / (z + x) * y, z ** (1 / 2.2), places=4)
        self.assertAlmostEqual(8 / (8 + x) * y, 1, places=5)

    def test_override_flag_decides(self):
        doc = {"world": {"post_process": {"Scene_MidTones": [9, 9, 9], "bOverride_Scene_MidTones": False}, "effects": [{"class": "UberPostProcessEffect", "SceneMidTones": [1.3] * 3}]}}
        self.assertEqual(shared.settings(doc)["midtones"], [1.3] * 3)
        doc["world"]["post_process"]["bOverride_Scene_MidTones"] = True
        self.assertEqual(shared.settings(doc)["midtones"], [9, 9, 9])


class Packages(unittest.TestCase):
    def test_garbage_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for name, data in (("a.upk", b"not a package" * 9), ("b.upk", b""), ("c.upk", struct.pack("<II", package.PACKAGE_TAG, 868 | 34 << 16) + b"\xff" * 200)):
                p = os.path.join(d, name)
                with open(p, "wb") as f:
                    f.write(data)
                with self.assertRaises((ParseError, struct.error)):
                    package.Package(p)

    def test_key_file(self):
        before = list(package.DEFAULT_KEYS)
        try:
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "k.txt")
                with open(p, "w") as f:
                    f.write("# comment\n0x" + "ab" * 32 + "\nshort\n" + "zz" * 32 + "\n")
                self.assertEqual(package.add_keys(p), 1)
                self.assertEqual(package.add_keys(p), 0)
        finally:
            package.DEFAULT_KEYS[:] = before

    def test_validate_wrong_folder(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(validate(d))


class Scenes(unittest.TestCase):
    def test_pads_placed_twice(self):
        from rlport.scene.extract import Extractor
        def pad(x, mesh="Pad", cat="Boost Pads"):
            m = [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            return SimpleNamespace(category=cat, hidden=False, mover=None, matrix=m, mesh=SimpleNamespace(path=mesh), materials=[None])
        o = [pad(0), pad(0.04), pad(5), pad(0, "Glow"), pad(0, "Wall", "Walls"), pad(0, "Wall", "Walls")]
        Extractor._repeated_pads(SimpleNamespace(objects=o, skipped=collections.Counter()))
        self.assertEqual([x.hidden for x in o], [False, True, False, False, False, False])

    def test_the_furthest_sky_is_drawn(self):
        import numpy as np
        from rlport.gl.renderer import camera
        c = camera(np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 1.2, 1.5)
        for far in (1.0, 5e3, 1e6):
            p = c["vp"] @ (0.0, far, 0.0, 1.0)
            self.assertLess(abs(p[2] / p[3]), 1.0)

    def test_a_shared_shader_gets_the_textures_of_each_material(self):
        from rlport.gl.renderer import Renderer

        class Fake:
            """Counts texture bindings, ignores every other OpenGL call."""
            def __init__(self):
                self.bound = []

            def __getattr__(self, name):
                return (lambda target, t: self.bound.append(t)) if name == "BindTexture" else lambda *a: -1
        r = Renderer.__new__(Renderer)
        r.g, r.programs, r.textures, r.black, r._uniforms = Fake(), {"a": (7, ["x"]), "b": (7, ["y"])}, {"x": 1, "y": 2}, 0, {}
        r.loading, r._globals, r._u = 1, lambda *a: None, lambda *a: -1
        r.data = SimpleNamespace(doc={"materials": {k: {"two_sided": False} for k in "ab"}})
        state = {"p": None}
        for m in "aab":
            r._draw(SimpleNamespace(mat=m, solid=True, lm=None, flip=False, vao=1, bounds=(0, 0, 0, 1), first=0, count=3, n=1, base=0), {}, state)
        self.assertEqual(r.g.bound, [1, 2])

    def test_ribbon_texture_runs_from_the_car(self):
        import sys
        folder = os.path.join(bridge.paths.ROOT, "blender_addon", "rl_porting")
        sys.path.insert(0, folder)
        try:
            import cascade
        finally:
            sys.path.remove(folder)
        n, z = 5, np.zeros
        p = {"trail": z(n), "birth": np.arange(n), "size": np.ones((n, 3))}
        e = SimpleNamespace(spec={"type": {"tiling": 100.0, "step": 15.0}}, p=p, trail_state={0: {"far": 400.0}})
        b = {"pos": np.stack([np.arange(n) * 100.0, z(n), z(n)], 1), "col": z((n, 4)), "dyn": z((n, 4))}
        r = cascade.Emitter._ribbon(e, 0, b, np.ones(3), np.eye(4))
        self.assertTrue(np.allclose(r["u"][[0, -1]], [[1, 0], [0, 4]]))       # newest particle last


class Unwrap(unittest.TestCase):
    def test_mirrored_halves_get_their_own_place(self):
        from rlport.export.unwrap import unwrap
        co = np.float32([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [-1, 0, 0], [-1, 1, 0]])
        uv = np.float32([[0, 0], [1, 0], [1, 1], [0, 1], [1, 0], [1, 1]])          # the left half mirrors the right one
        at = unwrap(co, uv, np.array([[0, 1, 2], [0, 2, 3], [0, 5, 4], [0, 3, 5]]), 256)
        self.assertTrue(at.min() >= 0 and at.max() <= 1)
        a, b = at[:2].reshape(-1, 2), at[2:].reshape(-1, 2)
        self.assertTrue(any(a[:, k].max() < b[:, k].min() or b[:, k].max() < a[:, k].min() for k in (0, 1)))


class App(unittest.TestCase):
    def test_presets_are_complete(self):
        for name, p in BUILTIN.items():
            self.assertEqual(set(p), {**EXTRACT, **EXPORT}.keys(), name)
            self.assertTrue(set(p["formats"]) <= set(bridge.FORMATS))

    def test_shop_names(self):
        from rlport.scene.names import BODIES
        self.assertEqual(BODIES[1568], "Octane ZSR")
        self.assertTrue(all(isinstance(k, int) and v.strip() for k, v in BODIES.items()))

    def test_versions_agree(self):
        import re
        from rlport import __version__, paths
        with open(os.path.join(paths.ADDON_DIR, "rl_porting", "blender_manifest.toml"), encoding="utf-8") as f:
            self.assertEqual(re.search(r'^version = "(.*)"', f.read(), re.M)[1], __version__)
        with open(os.path.join(paths.ADDON_DIR, "rl_porting", "__init__.py"), encoding="utf-8") as f:
            self.assertIn(str(tuple(int(x) for x in __version__.split("."))), f.read())

    def test_logo_from_the_assets_folder(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from rlport.app import window
        app, old = window.make_app(), window.paths.ROOT
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "assets"))
            Image.new("RGB", (64, 64), (255, 0, 0)).save(os.path.join(d, "assets", "logo.png"))
            window.paths.ROOT = d
            try:
                c = window.logo().pixmap(64, 64).toImage().pixelColor(32, 32)
            finally:
                window.paths.ROOT = old
        self.assertEqual((c.red(), c.green(), c.blue()), (255, 0, 0))
        del app

    def test_addon_zip(self):
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            p = bridge.build_addon(os.path.join(d, "a.zip"))
            with zipfile.ZipFile(p) as z:
                self.assertTrue({"__init__.py", "blender_manifest.toml", "importer.py", "nodes.py", "post.py", "shared.py", "link.py", "vehicle.py", "cascade.py", "particles.py", "rig.py"} <= set(z.namelist()))


if __name__ == "__main__":
    unittest.main()
