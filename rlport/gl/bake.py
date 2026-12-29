"""Bakes materials to flat images on the graphics card."""
from __future__ import annotations

import ctypes

import numpy as np

from . import glsl
from .api import E, GLError, Offscreen
from .mesh import instance, instance_attributes, interleave, mesh_attributes
from .textures import read_image, upload


class Baker:
    def __init__(self, folder: str, doc: dict, limit: int):
        import os
        self.join = lambda f: os.path.join(folder, f)
        self.off = Offscreen()
        self.g = self.off.gl
        self.doc, self.limit, self.tex, self.programs = doc, limit, {}, {}
        self.vao = self.g.gen("VertexArrays")
        self.black = self.g.texture(np.array([[[0, 0, 0, 255]]], np.uint8), E["RGBA8"], E["RGBA"], E["UBYTE"], mip=False)
        quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
        uv = quad[:, :2]
        self.quad = {"co": quad, "no": np.tile(np.float32([0, 0, 1]), (4, 1)), "ta": np.tile(np.float32([1, 0, 0, 1]), (4, 1)),
                     "uv0": uv, "uv1": uv, "uv2": uv, "uv3": uv, "ix": np.array([[0, 1, 2], [0, 2, 3]], np.uint32)}

    def texture(self, key: str) -> int:
        if key not in self.tex:
            info = self.doc["textures"].get(key, {})
            f = info.get("file")
            if not f:
                self.tex[key] = self.black
            else:
                a = read_image(self.join(f), self.limit)
                if info["kind"] == "cube":            # reflections become their average colour
                    m = a.reshape(-1, 4).astype(np.float32)
                    m = (((m / 255) ** 2.2).mean(0) ** (1 / 2.2) * 255 if a.dtype == np.uint8 and info.get("srgb") else m.mean(0)).astype(a.dtype)
                    a = np.broadcast_to(m, (1, 1, 4))
                self.tex[key] = upload(self.g, a, info)
        return self.tex[key]

    def _program(self, mat: dict):
        if mat["path"] not in self.programs:
            fs, units = glsl.bake_fragment(mat)
            self.programs[mat["path"]] = self.g.program(glsl.FLAT_VERTEX, fs), units
        return self.programs[mat["path"]]

    def draw(self, mat: dict, w: int, h: int, mesh=None, matrix=None, triangles=None, rect=None, own=False) -> dict:
        """``own``: the place in the picture is UV set 3. Returns {'color': rgba floats, 'emissive': …}; row 0 is V = 0."""
        g, a = self.g, mesh or self.quad
        p, units = self._program(mat)
        fb = g.gen("Framebuffers")
        g.BindFramebuffer(E["FB"], fb)
        images = [g.texture(None, E["RGBA16F"], E["RGBA"], E["FLOAT"], (w, h), mip=False) for _ in range(2)]
        for i, t in enumerate(images):
            g.FramebufferTexture2D(E["FB"], E["COLOR0"] + i, E["TEX2D"], t, 0)
        g.DrawBuffers(2, (ctypes.c_uint * 2)(E["COLOR0"], E["COLOR0"] + 1))
        if g.CheckFramebufferStatus(E["FB"]) != E["OK"]:
            raise GLError("the baking image could not be created")
        g.Viewport(0, 0, w, h)
        for s in ("BLEND", "DEPTHTEST", "CULL"):
            g.Disable(E[s])
        g.ClearColor(0, 0, 0, 0)
        g.Clear(E["COLORBIT"])
        g.BindVertexArray(self.vao)
        vb = g.buffer(E["ARRAY"], interleave(a))
        mesh_attributes(g)
        ident = [1e-3, 0, 0, 0, 0, 1e-3, 0, 0, 0, 0, 1e-3, 0, 0, 0, 0, 1]
        ib = g.buffer(E["ARRAY"], np.array(instance(matrix or ident), np.float32))
        instance_attributes(g)
        ix = a["ix"] if triangles is None else triangles
        eb = g.buffer(E["ELEMENT"], ix.astype(np.uint32))
        g.UseProgram(p)
        u = lambda n: g.GetUniformLocation(p, n.encode())
        r = rect or (0, 0, 1, 1)
        g.Uniform4f(u("uRect"), *r)
        g.Uniform1f(u("uOwn"), float(own))
        teams = [self.doc["team_colors"][t][k][:3] for k in (0, 1) for t in (0, 1)]
        g.Uniform3fv(u("uTeam"), 4, np.array(teams, np.float32).ctypes.data)
        g.Uniform1i(u("uSkyN"), 1)
        g.Uniform3fv(u("uSky"), 2, np.ones(6, np.float32).ctypes.data)
        for i, key in enumerate(units):
            g.ActiveTexture(E["TEX0"] + i)
            t = self.texture(key)
            g.BindTexture(E["TEX2D"], t)
            g.Uniform1i(u(f"uT{i}"), i)
        if mesh is not None:          # thick outlines first, so edges do not bleed
            g.PolygonMode(E["FRONTBACK"], E["LINE"])
            g.LineWidth(6.0)
            g.DrawElementsInstancedBaseInstance(E["TRIANGLES"], ix.size, E["UINT"], None, 1, 0)
            g.PolygonMode(E["FRONTBACK"], E["FILL"])
        g.DrawElementsInstancedBaseInstance(E["TRIANGLES"], ix.size, E["UINT"], None, 1, 0)
        out = {}
        for i, k in enumerate(("color", "emissive")):
            g.ReadBuffer(E["COLOR0"] + i)
            out[k] = np.nan_to_num(g.read(0, 0, w, h))
        drawn = out["emissive"][..., 3] > 0
        if mesh is not None and drawn.any() and not drawn.all():
            # Outside the mesh: its average colour, solid unless the surface itself is see-through.
            c = out["color"]
            c[~drawn, :3] = c[drawn, :3].mean(0)
            c[~drawn, 3] = 1.0 if c[drawn, 3].min() > 0.98 else 0.0
        g.drop("Framebuffers", fb)
        g.drop("Textures", *images)
        g.drop("Buffers", vb, ib, eb)
        if "diffuse" not in mat["outputs"]:
            del out["emissive"]
        return out
