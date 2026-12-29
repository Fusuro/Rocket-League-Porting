"""Brings an export of the Rocket League Porting Tool into Cinema 4D.

In Cinema 4D: Extensions > User Scripts > Run Script..., then choose this file.
Keep it next to the .fbx, .abc and .json files and the textures folder of the same name."""
import json
import os
import re

import c4d

HERE = os.path.dirname(os.path.abspath(__file__))


def tree(op):
    while op:
        yield op
        for x in tree(op.GetDown()):
            yield x
        op = op.GetNext()


def plain(name):
    """Names as they come back from FBX and Alembic."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def bitmap(mat, k, grey_alpha=False):
    sh = c4d.BaseShader(c4d.Xbitmap)
    sh[c4d.BITMAPSHADER_FILENAME] = os.path.join(HERE, "textures", k["file"])
    mat.InsertShader(sh)
    return sh


def tinted(mat, sh, tag):
    """The picture times the colour of every particle."""
    if not hasattr(c4d, "SLA_DIRTY_VMAP_OBJECT"):
        return sh
    v = c4d.BaseShader(getattr(c4d, "Xvertexmap", 1011137))
    v[c4d.SLA_DIRTY_VMAP_OBJECT] = tag
    f = c4d.BaseShader(c4d.Xfusion)
    f[c4d.SLA_FUSION_MODE] = c4d.SLA_FUSION_MODE_MULTIPLY
    f[c4d.SLA_FUSION_BASE_CHANNEL], f[c4d.SLA_FUSION_BLEND_CHANNEL] = sh, v
    sh.Remove()
    f.InsertShader(sh)
    f.InsertShader(v)
    mat.InsertShader(f)
    return f


def material(name, d, tag=None):
    m = c4d.BaseMaterial(c4d.Mmaterial)
    m.SetName(name)
    use, unlit = m.__setitem__, d["unlit"]
    use(c4d.MATERIAL_USE_COLOR, not unlit)
    use(c4d.MATERIAL_USE_REFLECTION, False)
    use(c4d.MATERIAL_COLOR_COLOR, c4d.Vector(*[max(0.0, min(1.0, x)) ** (1 / 2.2) for x in d["tint"]]))
    glow = d["color"] if unlit else d["glow"]
    if d["color"] and not unlit:
        use(c4d.MATERIAL_COLOR_SHADER, bitmap(m, d["color"]))
    if glow:
        use(c4d.MATERIAL_USE_LUMINANCE, True)
        sh = bitmap(m, glow)
        use(c4d.MATERIAL_LUMINANCE_SHADER, tinted(m, sh, tag) if tag else sh)
        use(c4d.MATERIAL_LUMINANCE_BRIGHTNESS, float(glow["strength"]))
    if d["color"] and (d["color"].get("alpha") or d["blend"] == "masked"):
        use(c4d.MATERIAL_USE_ALPHA, True)
        use(c4d.MATERIAL_ALPHA_SHADER, bitmap(m, d["color"]))
        use(c4d.MATERIAL_ALPHA_IMAGEALPHA, True)
        use(c4d.MATERIAL_ALPHA_SOFT, d["blend"] != "masked")
    if d["normal"]:
        use(c4d.MATERIAL_USE_NORMAL, True)
        use(c4d.MATERIAL_NORMAL_SHADER, bitmap(m, d["normal"]))
    m.Message(c4d.MSG_UPDATE)
    m.Update(True, True)
    return m


def assign(doc, op, made, looks):
    """Our materials in place of the ones the file brought, then by polygon selection."""
    done = False
    for t in op.GetTags():
        if t.CheckType(c4d.Ttexture):
            old = t.GetMaterial()
            key = plain(old.GetName()) if old else ""
            if key in looks:
                t.SetMaterial(get(doc, made, looks, key, op))
                done = True
    if done:
        return
    for s in op.GetTags():
        key = plain(s.GetName())
        if s.CheckType(c4d.Tpolygonselection) and key in looks:
            t = op.MakeTag(c4d.Ttexture)
            t.SetMaterial(get(doc, made, looks, key, op))
            t[c4d.TEXTURETAG_PROJECTION] = c4d.TEXTURETAG_PROJECTION_UVW
            t[c4d.TEXTURETAG_RESTRICTION] = s.GetName()


def get(doc, made, looks, key, op):
    name, d = looks[key]
    tag = op.GetTag(c4d.Tvertexcolor) if d.get("particle") else None        # a tinted material belongs to one object
    k = (key, op.GetName() if tag else "")
    if k not in made:
        made[k] = material(name, d, tag)
        doc.InsertMaterial(made[k])
    return made[k]


def main():
    with open(os.path.splitext(os.path.abspath(__file__))[0] + ".json", "rb") as f:
        info = json.loads(f.read().decode("utf-8"))
    looks = {plain(n): (n, d) for n, d in info["materials"].items()}
    doc = c4d.documents.GetActiveDocument()
    before = {op.GetGUID() for op in tree(doc.GetFirstObject())}
    old = {m.GetGUID() for m in doc.GetMaterials()} if hasattr(c4d.BaseMaterial, "GetGUID") else set()
    for k in ("model", "animation"):
        if info.get(k) and not c4d.documents.MergeDocument(doc, os.path.join(HERE, info[k]), c4d.SCENEFILTER_OBJECTS | c4d.SCENEFILTER_MATERIALS):
            c4d.gui.MessageDialog("Cinema 4D could not read " + info[k])
            return
    new = [op for op in tree(doc.GetFirstObject()) if op.GetGUID() not in before]
    made = {}
    for op in new:
        assign(doc, op, made, looks)
    top = [op for op in new if op.GetUp() is None]
    root = c4d.BaseObject(c4d.Onull)
    root.SetName(info["name"])
    doc.InsertObject(root)
    for op in reversed(top):
        op.Remove()
        op.InsertUnder(root)
    if info.get("frames"):
        fps = info["fps"]
        doc.SetFps(fps)
        doc.SetMaxTime(c4d.BaseTime(max(info["frames"], 1), fps))
        doc.SetLoopMaxTime(c4d.BaseTime(max(info["frames"], 1), fps))
    c4d.EventAdd()
    c4d.gui.MessageDialog("%s is in the scene: %d objects, %d materials" % (info["name"], len(new), len(made)))


if __name__ == "__main__":
    main()
