"""Minimal OpenGL 4.3 core bindings through ctypes, loaded from the current Qt context."""
from __future__ import annotations

import ctypes as C
import sys

import numpy as np

_U, _I, _F, _P, _S, _B = C.c_uint, C.c_int, C.c_float, C.c_void_p, C.c_ssize_t, C.c_ubyte
_SIGS = {
    "glGetError": (_U,), "glGetString": (C.c_char_p, _U), "glEnable": (None, _U), "glDisable": (None, _U), "glClear": (None, _U),
    "glClearColor": (None, _F, _F, _F, _F), "glViewport": (None, _I, _I, _I, _I), "glDepthMask": (None, _B), "glDepthFunc": (None, _U),
    "glColorMask": (None, _B, _B, _B, _B), "glCullFace": (None, _U), "glFrontFace": (None, _U), "glPolygonMode": (None, _U, _U), "glLineWidth": (None, _F),
    "glPolygonOffset": (None, _F, _F), "glBlendFunc": (None, _U, _U), "glFinish": (None,), "glPixelStorei": (None, _U, _I), "glScissor": (None, _I, _I, _I, _I),
    "glReadPixels": (None, _I, _I, _I, _I, _U, _U, _P), "glReadBuffer": (None, _U), "glDrawBuffers": (None, _I, _P), "glGetIntegerv": (None, _U, _P), "glGetFloatv": (None, _U, _P),
    "glGenTextures": (None, _I, _P), "glDeleteTextures": (None, _I, _P), "glBindTexture": (None, _U, _U), "glActiveTexture": (None, _U),
    "glTexImage2D": (None, _U, _I, _I, _I, _I, _I, _U, _U, _P), "glTexParameteri": (None, _U, _U, _I), "glTexParameterf": (None, _U, _U, _F), "glGenerateMipmap": (None, _U),
    "glGetTexImage": (None, _U, _I, _U, _U, _P),
    "glGenBuffers": (None, _I, _P), "glDeleteBuffers": (None, _I, _P), "glBindBuffer": (None, _U, _U), "glBufferData": (None, _U, _S, _P, _U),
    "glBufferSubData": (None, _U, _S, _S, _P),
    "glGenVertexArrays": (None, _I, _P), "glDeleteVertexArrays": (None, _I, _P), "glBindVertexArray": (None, _U), "glEnableVertexAttribArray": (None, _U),
    "glVertexAttribPointer": (None, _U, _I, _U, _B, _I, _P), "glVertexAttribDivisor": (None, _U, _U), "glVertexAttrib4f": (None, _U, _F, _F, _F, _F),
    "glDrawElementsInstancedBaseInstance": (None, _U, _I, _U, _P, _I, _U), "glDrawArrays": (None, _U, _I, _I),
    "glCreateShader": (_U, _U), "glShaderSource": (None, _U, _I, _P, _P), "glCompileShader": (None, _U), "glGetShaderiv": (None, _U, _U, _P),
    "glGetShaderInfoLog": (None, _U, _I, _P, _P), "glDeleteShader": (None, _U), "glCreateProgram": (_U,), "glAttachShader": (None, _U, _U), "glLinkProgram": (None, _U),
    "glGetProgramiv": (None, _U, _U, _P), "glGetProgramInfoLog": (None, _U, _I, _P, _P), "glUseProgram": (None, _U), "glDeleteProgram": (None, _U),
    "glGetUniformLocation": (_I, _U, C.c_char_p), "glUniform1i": (None, _I, _I), "glUniform1ui": (None, _I, _U), "glUniform1f": (None, _I, _F), "glUniform2f": (None, _I, _F, _F),
    "glUniform3f": (None, _I, _F, _F, _F), "glUniform4f": (None, _I, _F, _F, _F, _F), "glUniform3fv": (None, _I, _I, _P), "glUniform4fv": (None, _I, _I, _P), "glUniformMatrix4fv": (None, _I, _I, _B, _P),
    "glGetUniformBlockIndex": (_U, _U, C.c_char_p), "glUniformBlockBinding": (None, _U, _U, _U), "glBindBufferBase": (None, _U, _U, _U),
    "glGenFramebuffers": (None, _I, _P), "glDeleteFramebuffers": (None, _I, _P), "glBindFramebuffer": (None, _U, _U), "glFramebufferTexture2D": (None, _U, _U, _U, _U, _I),
    "glGenRenderbuffers": (None, _I, _P), "glDeleteRenderbuffers": (None, _I, _P), "glBindRenderbuffer": (None, _U, _U), "glRenderbufferStorageMultisample": (None, _U, _I, _U, _I, _I),
    "glFramebufferRenderbuffer": (None, _U, _U, _U, _U), "glCheckFramebufferStatus": (_U, _U), "glBlitFramebuffer": (None, _I, _I, _I, _I, _I, _I, _I, _I, _U, _U),
}
E = dict(
    ARRAY=0x8892, ELEMENT=0x8893, UNIFORM=0x8A11, STATIC=0x88E4, DYNAMIC=0x88E8, FLOAT=0x1406, UINT=0x1405, UBYTE=0x1401, HALF=0x140B, INT=0x1404,
    TEX2D=0x0DE1, TEX0=0x84C0, MIN=0x2801, MAG=0x2800, WRAP_S=0x2802, WRAP_T=0x2803, NEAREST=0x2600, LINEAR=0x2601, MIPMAP=0x2703, REPEAT=0x2901, CLAMP=0x812F, MIRROR=0x8370,
    ANISO=0x84FE, RGBA=0x1908, RGB=0x1907, RED=0x1903, REDINT=0x8D94, R32UI=0x8236, RGBA8=0x8058, SRGB8A8=0x8C43, RGBA16F=0x881A, DEPTH=0x81A6, DEPTH32F=0x8CAC,
    FB=0x8D40, READFB=0x8CA8, DRAWFB=0x8CA9, RB=0x8D41, COLOR0=0x8CE0, DEPTHATT=0x8D00, OK=0x8CD5, COLORBIT=0x4000, DEPTHBIT=0x100,
    BLEND=0x0BE2, DEPTHTEST=0x0B71, CULL=0x0B44, FRONTBACK=0x0408, BACK=0x0405, FRONT=0x0404, LINE=0x1B01, FILL=0x1B02, CCW=0x0901, CW=0x0900, OFFLINE=0x2A02, OFFFILL=0x8037, MSAA=0x809D, SCISSOR=0x0C11,
    ONE=1, ZERO=0, SRC1COLOR=0x88F9, LEQUAL=0x0203, LESS=0x0201, TRIANGLES=4, VS=0x8B31, FS=0x8B30, COMPILED=0x8B81, LINKED=0x8B82, LOGLEN=0x8B84, VERSION=0x1F02, RENDERER=0x1F01,
)


class GLError(RuntimeError):
    pass


class Api:
    """Functions as attributes without the ``gl`` prefix: ``g.Clear(...)``."""

    def __init__(self, context):
        lib = C.WinDLL("opengl32") if sys.platform == "win32" else None
        make = C.WINFUNCTYPE if sys.platform == "win32" else C.CFUNCTYPE
        for name, (ret, *args) in _SIGS.items():
            addr = int(context.getProcAddress(name.encode()) or 0)
            if addr in (0, 1, 2, 3) and lib is not None and hasattr(lib, name):
                addr = C.cast(getattr(lib, name), C.c_void_p).value
            if not addr:
                raise GLError(f"OpenGL function {name} is not available; OpenGL 4.3 is needed")
            setattr(self, name[2:], make(ret, *args)(addr))
        self.renderer = (self.GetString(E["RENDERER"]) or b"").decode(errors="replace")

    def gen(self, what: str) -> int:
        v = _U()
        getattr(self, "Gen" + what)(1, C.byref(v))
        return v.value

    def drop(self, what: str, *ids) -> None:
        for i in ids:
            if i:
                getattr(self, "Delete" + what)(1, C.byref(_U(i)))

    def program(self, vs: str, fs: str) -> int:
        p = self.CreateProgram()
        for kind, src in ((E["VS"], vs), (E["FS"], fs)):
            s = self.CreateShader(kind)
            b = src.encode()
            self.ShaderSource(s, 1, C.byref(C.c_char_p(b)), None)
            self.CompileShader(s)
            ok = _I()
            self.GetShaderiv(s, E["COMPILED"], C.byref(ok))
            if not ok.value:
                buf = C.create_string_buffer(4096)
                self.GetShaderInfoLog(s, 4096, None, buf)
                self.DeleteShader(s)
                self.DeleteProgram(p)
                raise GLError(buf.value.decode(errors="replace"))
            self.AttachShader(p, s)
            self.DeleteShader(s)
        self.LinkProgram(p)
        ok = _I()
        self.GetProgramiv(p, E["LINKED"], C.byref(ok))
        if not ok.value:
            buf = C.create_string_buffer(4096)
            self.GetProgramInfoLog(p, 4096, None, buf)
            self.DeleteProgram(p)
            raise GLError(buf.value.decode(errors="replace"))
        return p

    def buffer(self, target: int, a: np.ndarray, usage: int = E["STATIC"]) -> int:
        a = np.ascontiguousarray(a)
        b = self.gen("Buffers")
        self.BindBuffer(target, b)
        self.BufferData(target, a.nbytes, a.ctypes.data_as(_P), usage)
        return b

    def texture(self, a, internal: int, fmt: int, typ: int, size=None, mip=True, wrap=("repeat", "repeat"), nearest=False) -> int:
        w, h = size or (a.shape[1], a.shape[0])
        t = self.gen("Textures")
        self.BindTexture(E["TEX2D"], t)
        self.PixelStorei(0x0CF5, 1)
        self.TexImage2D(E["TEX2D"], 0, internal, w, h, 0, fmt, typ, None if a is None else np.ascontiguousarray(a).ctypes.data_as(_P))
        if mip:
            self.GenerateMipmap(E["TEX2D"])
            self.TexParameterf(E["TEX2D"], E["ANISO"], 8.0)
        self.TexParameteri(E["TEX2D"], E["MIN"], E["NEAREST"] if nearest else E["MIPMAP"] if mip else E["LINEAR"])
        self.TexParameteri(E["TEX2D"], E["MAG"], E["NEAREST"] if nearest else E["LINEAR"])
        for axis, mode in zip((E["WRAP_S"], E["WRAP_T"]), wrap):
            self.TexParameteri(E["TEX2D"], axis, {"clamp": E["CLAMP"], "mirror": E["MIRROR"]}.get(mode, E["REPEAT"]))
        return t

    def read(self, x, y, w, h, fmt=E["RGBA"], typ=E["FLOAT"], channels=4) -> np.ndarray:
        a = np.empty((h, w, channels), {E["FLOAT"]: np.float32, E["UBYTE"]: np.uint8, E["UINT"]: np.uint32}[typ])
        self.PixelStorei(0x0D05, 1)
        self.ReadPixels(x, y, w, h, fmt, typ, a.ctypes.data_as(_P))
        return a


def surface_format():
    from PyQt6.QtGui import QSurfaceFormat
    f = QSurfaceFormat()
    f.setVersion(4, 3)
    f.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    f.setDepthBufferSize(0)
    f.setSwapInterval(1)
    return f


class Offscreen:
    """A context without a window, for baking and automated tests."""

    def __init__(self):
        from PyQt6.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext
        self.app = QGuiApplication.instance() or QGuiApplication(["rlport"])
        self.ctx = QOpenGLContext()
        self.ctx.setFormat(surface_format())
        if not self.ctx.create():
            raise GLError("no OpenGL 4.3 context")
        self.surface = QOffscreenSurface()
        self.surface.setFormat(self.ctx.format())
        self.surface.create()
        if not self.ctx.makeCurrent(self.surface):
            raise GLError("the OpenGL context cannot be used")
        self.gl = Api(self.ctx)
