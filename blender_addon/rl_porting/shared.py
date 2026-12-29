"""Scene maths shared by the Blender add-on and the desktop preview. No Blender imports here."""
import math

import numpy as np


def curve(scale=1.0, rng=8.0):
    """Constants of the game's 'Customizable' tone curve.

    The curve is ``c / (c + x) * y`` above a threshold and a plain gamma curve
    below it. The engine derives x, y and the threshold on the CPU, so they are
    not in any file; these come from requiring white at ``rng`` and a smooth
    join between both parts."""
    x = 0.2
    for _ in range(50):
        y = (rng + x) / rng
        z = (0.5454545 * y) ** 2.2
        x = z * (1 / 0.5454545 - 1)
    return x, y, z, scale


def settings(doc):
    pp = doc["world"].get("post_process", {})
    uber = next((e for e in doc["world"].get("effects", []) if "Uber" in e["class"]), {})

    def pick(world, effect, default):
        # The arena's own value only counts when its override flag is set;
        # otherwise the effect chain decides.
        v = pp.get(world) if pp.get("bOverride_" + world) else uber.get(effect)
        return default if v is None else v
    return {
        "shadows": pick("Scene_Shadows", "SceneShadows", [0, 0, 0]), "highlights": pick("Scene_HighLights", "SceneHighLights", [1, 1, 1]),
        "midtones": pick("Scene_MidTones", "SceneMidTones", [1, 1, 1]), "desaturation": pick("Scene_Desaturation", "SceneDesaturation", 0.0),
        "colorize": pick("Scene_Colorize", "SceneColorize", [1, 1, 1]), "scale": pick("Scene_TonemapperScale", "TonemapperScale", 1.0),
        "bloom": pick("Bloom_Scale", "BloomScale", 1.0) if pp.get("bEnableBloom", True) else 0.0,
        "threshold": pick("Bloom_Threshold", "BloomThreshold", 1.0), "tint": pick("Bloom_Tint", "BloomTint", [255, 255, 255, 0]),
        "screen": pick("Bloom_ScreenBlendThreshold", "BloomScreenBlendThreshold", 10.0),
        "type": uber.get("TonemapperType", "Tonemapper_Filmic"), "range": uber.get("TonemapperRange", 8.0), "toe": uber.get("TonemapperToeFactor", 1.0),
        "weights": [uber.get("BloomWeight" + k, d) for k, d in (("Small", 0.0), ("Medium", 1.0), ("Large", 0.0))],
        "sizes": [uber.get("BloomSizeScale" + k, d) for k, d in (("Small", 0.25), ("Medium", 1.0), ("Large", 3.0))],
        "kernel": uber.get("BlurBloomKernelSize", 16.0),
    }


def sun_direction(light):
    """Travel direction of a light in Unreal space."""
    m = light["matrix"]
    v = (m[0], -m[4], m[8])
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return tuple(x / n for x in v)


def fog(doc):
    """Constants of the arena's height fog, or None."""
    fogs = [f for f in doc["fogs"] if f["enabled"] and f["density"] > 0]
    if not fogs:
        return None
    f = fogs[0]
    suns = sorted((k for k in doc["lights"] if k["type"] == "SUN" and k["enabled"] and k["baked"]), key=lambda k: -k["brightness"])
    half = min(max(0.5 + 0.5 * math.cos(math.radians(min(max(f["terminator"], 0.01), 179.0))), 1e-6), 1 - 1e-6)
    return {
        "density": f["density"] / 1000.0, "falloff": f["falloff"] / 1000.0, "height": f["height"], "start": f["start"],
        "min_factor": 1.0 - f["max_opacity"], "power": math.log(0.5) / math.log(half),
        "sun": sun_direction(suns[0]) if suns else (0.0, 0.0, -1.0),
        "away": tuple(c * f["opposite_brightness"] for c in f["opposite"]), "toward": tuple(c * f["inscatter_brightness"] for c in f["inscatter"]),
    }


def dynamic_lights(doc):
    """(sky lights, suns) that reach objects without baked lighting."""
    sky = [(tuple(c * k["upper_brightness"] for c in k["upper"]), tuple(c * k["lower_brightness"] for c in k["lower"]))
           for k in doc["sky"] if k["enabled"] and (k["channels"].get("Dynamic") or k["channels"].get("Static"))]
    suns = [(tuple(-x for x in sun_direction(k)), tuple(c * k["brightness"] for c in k["color"]))
            for k in doc["lights"] if k["type"] == "SUN" and k["enabled"] and k["channels"].get("Dynamic")]
    return sky, suns


def blur_panorama(a, radius):
    """Gaussian blur over an equirectangular image; ``radius`` in radians."""
    h, w = a.shape[:2]
    fx = np.fft.fftfreq(w) * w
    out = np.empty_like(a)
    for y in range(h):          # rows cover less of the sphere towards the poles
        s = radius / max(math.sin((y + 0.5) / h * math.pi), 0.02) * w / (2 * math.pi)
        g = np.exp(-2 * (np.pi * fx / w * min(s, w)) ** 2)[:, None]
        out[y] = np.fft.ifft(np.fft.fft(a[y], axis=0) * g, axis=0).real
    s = radius * h / math.pi
    pad = np.concatenate([out[::-1], out, out[::-1]])
    fy = np.fft.fftfreq(3 * h)
    g = np.exp(-2 * (np.pi * fy * s) ** 2)[:, None, None]
    return np.fft.ifft(np.fft.fft(pad, axis=0) * g, axis=0).real[h:2 * h]
