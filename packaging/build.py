"""Builds "Rocket League Porting Tool.exe", its runtime folder and the ZIP to hand out.

    python packaging/build.py            the .exe and the runtime folder
    python packaging/build.py --exe      only the .exe (after changing assets/logo.png)
    python packaging/build.py --zip      everything, and the ZIP with the example in "exports/DFH Stadium"

Nothing is downloaded: the runtime is a trimmed copy of the Python that runs this script, with the packages in
requirements.txt, and the .exe is compiled with the C# compiler that comes with Windows.
"""
import glob
import io
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
NAME = "Rocket League Porting Tool"
EXE = os.path.join(ROOT, NAME + ".exe")
RUNTIME = os.path.join(ROOT, "runtime")
MARK = "made_by_build_py.txt"
CSC = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), r"Microsoft.NET\Framework64\v4.0.30319\csc.exe")
QT = ("Core", "Gui", "Widgets", "OpenGL", "OpenGLWidgets", "Svg", "Network")
PLUGINS = ("platforms", "styles", "iconengines", "imageformats")
LIB_SKIP = {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "venv", "pydoc_data", "__pycache__"}
DLL_SKIP = ("_tkinter", "tcl", "tk", "_test", "_ctypes_test", "zlib1")


def icon(path):
    """The logo as an .ico with every size Windows asks for."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PIL import Image
    from PyQt6.QtCore import QBuffer
    from rlport.app import window
    app = window.make_app()
    data = QBuffer()
    data.open(QBuffer.OpenModeFlag.ReadWrite)
    window.logo().pixmap(256, 256).save(data, "PNG")
    im = Image.open(io.BytesIO(bytes(data.data()))).convert("RGBA")
    im = im.crop(im.getbbox() or (0, 0, *im.size))
    side = max(im.size)
    sq = Image.new("RGBA", (side, side))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    sq.resize((256, 256), Image.LANCZOS).save(path, sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
    del app


def exe():
    from rlport import __version__
    with tempfile.TemporaryDirectory() as t:
        ico, src = os.path.join(t, "logo.ico"), os.path.join(t, "launcher.cs")
        icon(ico)
        with open(os.path.join(ROOT, "packaging", "launcher.cs"), encoding="utf-8") as f:
            text = f.read().replace("@VERSION@", __version__)
        with open(src, "w", encoding="utf-8-sig") as f:
            f.write(text)
        out = os.path.join(t, "out.exe")
        subprocess.run([CSC, "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/win32icon:" + ico,
                        "/reference:System.Windows.Forms.dll", "/out:" + out, src], check=True)
        shutil.copyfile(out, EXE)
    print("made", EXE, os.path.getsize(EXE) // 1024, "KB")


def runtime():
    if os.path.isdir(RUNTIME):
        if not os.path.isfile(os.path.join(RUNTIME, MARK)):
            raise SystemExit(f"{RUNTIME} was not made by this script; move it away first")
        shutil.rmtree(RUNTIME)
    base, site = sys.base_prefix, sysconfig.get_paths()["purelib"]
    packs = os.path.join(RUNTIME, "Lib", "site-packages")
    os.makedirs(packs)
    with open(os.path.join(RUNTIME, MARK), "w") as f:
        f.write("This folder is written again by packaging/build.py.\n")
    for f in ("python.exe", "pythonw.exe", "python3.dll", f"python{sys.version_info[0]}{sys.version_info[1]}.dll", "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
        shutil.copy2(os.path.join(base, f), RUNTIME)
    pyc = shutil.ignore_patterns("__pycache__", "*.pyi", "*.pdb")
    for e in os.scandir(os.path.join(base, "Lib")):
        if e.name in LIB_SKIP:
            continue
        to = os.path.join(RUNTIME, "Lib", e.name)
        shutil.copytree(e.path, to, ignore=pyc) if e.is_dir() else shutil.copy2(e.path, to)
    os.makedirs(os.path.join(RUNTIME, "DLLs"))
    for e in os.scandir(os.path.join(base, "DLLs")):
        if e.is_file() and not e.name.lower().startswith(DLL_SKIP) and e.name.lower().endswith((".pyd", ".dll")):
            shutil.copy2(e.path, os.path.join(RUNTIME, "DLLs"))
    skip = shutil.ignore_patterns("__pycache__", "*.pyi", "*.pdb", "tests", "*.lib", "*.h")
    for n in ("numpy", "numpy.libs", "PIL", "pillow.libs", "cryptography", "cffi"):
        if os.path.isdir(os.path.join(site, n)):
            shutil.copytree(os.path.join(site, n), os.path.join(packs, n), ignore=skip)
    for p in glob.glob(os.path.join(site, "_cffi_backend*.pyd")):
        shutil.copy2(p, packs)
    q, to = os.path.join(site, "PyQt6"), os.path.join(packs, "PyQt6")
    os.makedirs(os.path.join(to, "Qt6", "bin"))
    for p in [os.path.join(q, "__init__.py"), *glob.glob(os.path.join(q, "sip*.pyd")), *(os.path.join(q, f"Qt{n}.pyd") for n in QT)]:
        shutil.copy2(p, to)
    for p in [*(os.path.join(q, "Qt6", "bin", f"Qt6{n}.dll") for n in QT), *glob.glob(os.path.join(q, "Qt6", "bin", "*140*.dll"))]:
        shutil.copy2(p, os.path.join(to, "Qt6", "bin"))
    for n in PLUGINS:
        shutil.copytree(os.path.join(q, "Qt6", "plugins", n), os.path.join(to, "Qt6", "plugins", n), ignore=shutil.ignore_patterns("*pdf*"))
    for pat in ("numpy", "pillow", "cryptography", "cffi", "PyQt6", "PyQt6_Qt6", "PyQt6_sip"):      # their licences
        for d in glob.glob(os.path.join(site, pat + "-*.dist-info")):
            shutil.copytree(d, os.path.join(packs, os.path.basename(d)))
    # Only these folders are searched, so another Python on the same computer cannot interfere.
    with open(os.path.join(RUNTIME, f"python{sys.version_info[0]}{sys.version_info[1]}._pth"), "w") as f:
        f.write("Lib\nDLLs\nLib\\site-packages\n..\n")
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(RUNTIME) for f in fs)
    print("made", RUNTIME, size // 2 ** 20, "MB")
    subprocess.run([os.path.join(RUNTIME, "python.exe"), "-c",
                    "import numpy, PIL.Image, cryptography.hazmat.primitives.ciphers, rlport.cli, rlport.app.window, sys; print('runtime works', sys.version)"], check=True, cwd=tempfile.gettempdir())


def package():
    from rlport import __version__
    out = os.path.join(ROOT, f"{NAME} {__version__}.zip")
    top = [NAME + ".exe", "LEEME.txt", "README.md", "requirements.txt"]
    dirs = ["runtime", "rlport", "blender_addon", "docs", "tests", "packaging", "assets", os.path.join("exports", "DFH Stadium")]
    private = os.path.join(ROOT, "assets", "fonts")           # a trial font: its licence does not allow handing it on
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in top:
            z.write(os.path.join(ROOT, f), f"{NAME}/{f}")
        for d in dirs:
            for base, sub, files in os.walk(os.path.join(ROOT, d)):
                sub[:] = [s for s in sub if s != "__pycache__" and os.path.join(base, s) != private]
                for f in files:
                    if not f.endswith((".pyc", ".blend1")):
                        p = os.path.join(base, f)
                        z.write(p, f"{NAME}/" + os.path.relpath(p, ROOT).replace("\\", "/"))
    print("made", out, os.path.getsize(out) // 2 ** 20, "MB")


if __name__ == "__main__":
    if "--exe" not in sys.argv:
        runtime()
    exe()
    if "--zip" in sys.argv:
        package()
