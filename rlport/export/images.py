"""Image writers and cube map resampling."""
from __future__ import annotations

import numpy as np
from PIL import Image


def shrink(im: Image.Image, width: int, height: int) -> Image.Image:
    """Average down with every channel on its own. Pillow would weight colour by
    alpha, but the game keeps unrelated data there."""
    im = im.convert("RGBA")
    return Image.merge("RGBA", [c.resize((max(1, width), max(1, height)), Image.BOX) for c in im.split()])


def write_png(path: str, a: np.ndarray, level: int = 1) -> None:
    opaque = a.shape[2] == 4 and bool((a[..., 3] == 255).all())
    Image.fromarray(a[..., :3] if opaque else a, "RGB" if opaque else "RGBA").save(path, compress_level=level)


def write_hdr(path: str, a: np.ndarray) -> None:
    """Radiance RGBE, uncompressed."""
    rgb = np.maximum(np.asarray(a[..., :3], np.float32), 0)
    m = rgb.max(axis=2)
    man, exp = np.frexp(m)
    scale = np.where(m > 1e-32, man * 256.0 / np.maximum(m, 1e-32), 0)
    out = np.zeros((*m.shape, 4), np.uint8)
    out[..., :3] = np.clip(rgb * scale[..., None], 0, 255)
    out[..., 3] = np.where(m > 1e-32, np.clip(exp + 128, 0, 255), 0)
    h, w = m.shape
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {h} +X {w}\n".encode())
        f.write(out.tobytes())


def cube_to_equirect(faces: list, width: int = 1024) -> np.ndarray:
    """Faces in D3D order (+X -X +Y -Y +Z -Z), Unreal axes. Output follows
    Blender's equirectangular convention, with Unreal's Y mirrored."""
    h = width // 2
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(width) + 0.5) / width, indexing="ij")
    phi, theta = (u - 0.5) * 2 * np.pi, (0.5 - v) * np.pi
    # Blender: u = atan2(y, -x) / 2pi + 0.5
    x, y, z = -np.cos(theta) * np.cos(phi), -np.cos(theta) * np.sin(phi), np.sin(theta)
    y = -y      # to Unreal
    out = np.zeros((h, width, faces[0].shape[2]), np.float32)
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    sel = [
        ((ax >= ay) & (ax >= az) & (x > 0), -z, -y, ax), ((ax >= ay) & (ax >= az) & (x <= 0), z, -y, ax),
        ((ay > ax) & (ay >= az) & (y > 0), x, z, ay), ((ay > ax) & (ay >= az) & (y <= 0), x, -z, ay),
        ((az > ax) & (az > ay) & (z > 0), x, -y, az), ((az > ax) & (az > ay) & (z <= 0), -x, -y, az),
    ]
    for f, (mask, s, t, m) in zip(faces, sel):
        n = f.shape[0]
        i = np.clip(((t[mask] / m[mask]) * 0.5 + 0.5) * n, 0, n - 1).astype(int)
        j = np.clip(((s[mask] / m[mask]) * 0.5 + 0.5) * f.shape[1], 0, f.shape[1] - 1).astype(int)
        out[mask] = f[i, j]
    return out
