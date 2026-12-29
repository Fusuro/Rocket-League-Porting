"""Turns exported shader graphs into GLSL. Mirrors ``nodes.py`` of the add-on.

Graph values are in Unreal space (left-handed, centimetres), geometry in metres
with Y mirrored, as exported."""
from __future__ import annotations

MATHS = """float sdiv(float a, float b) { return b == 0.0 ? 0.0 : a / b; }
float spow(float a, float b) { return a <= 0.0 ? (b == 0.0 ? 1.0 : 0.0) : pow(a, b); }
float smod(float a, float b) { return b == 0.0 ? 0.0 : a - b * trunc(a / b); }
"""
# mesh attributes 0-7, per-instance attributes 8-13
VERTEX = """#version 430 core
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aTan;
layout(location=3) in vec4 aUV01; layout(location=4) in vec4 aUV23; layout(location=5) in vec4 aCol;
layout(location=6) in vec3 aLmA; layout(location=7) in vec3 aLmD;
layout(location=8) in vec4 iM0; layout(location=9) in vec4 iM1; layout(location=10) in vec4 iM2;
layout(location=11) in vec4 iLmST; layout(location=12) in vec4 iS0; layout(location=13) in vec4 iS1;
%s
out vec3 vPos, vNor, vTan; centroid out vec4 vUV01, vUV23, vCol; centroid out vec3 vLmA, vLmD;
flat out vec4 vLmST, vS0, vS1; flat out vec3 vObj; flat out float vSign; flat out mat3 vL; flat out vec4 vBnd; uniform vec4 uBounds;
void main() {
  mat3 m = mat3(iM0.xyz, iM1.xyz, iM2.xyz);      // rows
  vPos = aPos * m + vec3(iM0.w, iM1.w, iM2.w);
  mat3 c = mat3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
  float mirror = determinant(m) < 0.0 ? -1.0 : 1.0;
  vNor = aNor * c * mirror; vTan = aTan.xyz * m; vSign = aTan.w * mirror;
  vUV01 = aUV01; vUV23 = aUV23; vCol = aCol; vLmA = aLmA; vLmD = aLmD; vLmST = iLmST; vS0 = iS0; vS1 = iS1;
  vObj = vec3(iM0.w, iM1.w, iM2.w); vec3 org = vObj;
  mat3 ax = transpose(m); vL = mat3(ax[0] * vec3(1,-1,1), ax[1] * vec3(-1,1,-1), ax[2] * vec3(1,-1,1));
  vBnd = vec4(uBounds.xyz * m + org, uBounds.w * max(length(ax[0]), max(length(ax[1]), length(ax[2]))));
  //MOVE
  %s
}"""
CAMERA_VERTEX = VERTEX % ("uniform mat4 uVP; uniform vec3 uCam; uniform float uTime;", "gl_Position = uVP * vec4(vPos, 1.0);")
# Particle meshes: instance matrix, then colour and dynamic parameter where the lightmap data sits.
FX_MESH_VERTEX = VERTEX.replace("mat3 m = mat3(iM0.xyz, iM1.xyz, iM2.xyz);", """mat3 m = mat3(iM0.xyz, iM1.xyz, iM2.xyz);
  vec3 at = (uXf * vec4(iM0.w, iM1.w, iM2.w, 1.0)).xyz, eye = normalize(uCam - at);
  if (iS1.x > 1.5) { vec3 k = normalize(mat3(uXf) * vec3(cos(iS1.w) * vec2(cos(iS1.z), sin(iS1.z)), sin(iS1.w))), s = cross(eye, k);
    s = length(s) < 1e-4 ? normalize(cross(vec3(0.3,0.5,0.8), k)) : normalize(s); m = m * transpose(mat3(k, s, cross(k, s))); }
  else if (iS1.x > 0.5) { vec3 s = normalize(cross(abs(eye.z) > 0.999 ? vec3(0,1,0) : vec3(0,0,1), eye)); m = m * transpose(mat3(eye, s, cross(eye, s))); }
  else m = m * transpose(mat3(uXf));
  at += eye * iS1.y;""").replace("aPos * m + vec3(iM0.w, iM1.w, iM2.w)", "aPos * m + at").replace("vObj = vec3(iM0.w, iM1.w, iM2.w)", "vObj = uXf[3].xyz").replace("vec3 org = vObj", "vec3 org = at") \
    % ("uniform mat4 uVP, uXf; uniform vec3 uCam; uniform float uTime;", "gl_Position = uVP * vec4(vPos, 1.0);")
_FX_OUT = """
out vec3 vPos, vNor, vTan; centroid out vec4 vUV01, vUV23, vCol; centroid out vec3 vLmA, vLmD;
%s out vec4 vLmST, vS0; flat out vec4 vS1; flat out vec3 vObj; flat out float vSign; flat out mat3 vL; flat out vec4 vBnd;
uniform mat4 uVP, uXf; uniform vec3 uCam, uRight, uUp; uniform float uTime;
void rest(vec3 col3) { vUV23 = vec4(0.0); vCol = vec4(1.0); vLmA = vLmD = vec3(0.0); vS1 = vec4(0.0); vSign = 1.0; vObj = uXf[3].xyz; vBnd = vec4(vObj, 1.0); vL = mat3(1.0); gl_Position = uVP * vec4(vPos, 1.0); }
"""
SPRITE_VERTEX = """#version 430 core
layout(location=0) in vec4 iPos; layout(location=1) in vec4 iSize; layout(location=2) in vec4 iRect; layout(location=3) in vec4 iCol;
layout(location=4) in vec4 iDyn; layout(location=5) in vec3 iA1; layout(location=6) in vec3 iA2;
""" + _FX_OUT % "flat" + """
void main() {
  vec2 c = vec2(gl_VertexID == 1 || gl_VertexID == 2, gl_VertexID >= 2);
  vec3 p = (uXf * vec4(iPos.xyz, 1.0)).xyz, eye = normalize(uCam - p), U, V; p += eye * iSize.z;
  mat3 R = mat3(uXf); float s = sin(iPos.w), k = cos(iPos.w); int face = int(iSize.w);
  if (face == 1) { vec3 d = R * iA1; U = cross(d, eye); U = length(U) < 1e-5 ? uRight : normalize(U); V = -d; }
  else if (face == 3) { vec3 a = R * iA1; U = cross(a, eye); U = length(U) < 1e-5 ? uRight : normalize(U); V = -a; }
  else { vec3 r = face == 2 ? R * iA1 : uRight, u = face == 2 ? R * iA2 : uUp; U = k * r - s * u; V = -k * u - s * r; }
  vPos = p + U * (c.x - 0.5) * iSize.x + V * (c.y - 0.5) * iSize.y;
  vNor = cross(V, U); vTan = U; vUV01 = vec4(iRect.xy + c * iRect.zw, iRect.xy + c * iRect.zw); vLmST = iCol; vS0 = iDyn; float spin = iPos.w;
  //MOVE
  rest(iCol.rgb);
}"""
TRAIL_VERTEX = """#version 430 core
layout(location=0) in vec4 iPos; layout(location=1) in vec4 iTan; layout(location=2) in vec4 iRect; layout(location=3) in vec4 iCol; layout(location=4) in vec4 iDyn;
uniform vec3 uTrailUp;
""" + _FX_OUT % "" + """
void main() {
  vec3 p = (uXf * vec4(iPos.xyz, 1.0)).xyz, t = normalize(mat3(uXf) * iTan.xyz), to = length(uTrailUp) > 0.5 ? uTrailUp : normalize(uCam - p);
  vec3 side = cross(t, to); side = length(side) < 1e-4 ? uRight : normalize(side); vec3 n = cross(side, t);
  side = side * cos(iTan.w) + n * sin(iTan.w);
  vPos = p + side * iPos.w; vNor = cross(side, t); vTan = t; vUV01 = iRect; vLmST = iCol; vS0 = iDyn; float spin = 0.0;
  //MOVE
  rest(iCol.rgb);
}"""
# For baking: draws a mesh flattened to its own XY rectangle, first row = highest V.
FLAT_VERTEX = VERTEX % ("uniform vec4 uRect; uniform float uOwn;", "gl_Position = vec4((mix(aPos.xy, aUV23.zw, uOwn) - uRect.xy) / uRect.zw * 2.0 - 1.0, 0.0, 1.0);")

HEAD = """#version 430 core
in vec3 vPos, vNor, vTan; centroid in vec4 vUV01, vUV23, vCol; centroid in vec3 vLmA, vLmD;
flat in vec4 vLmST, vS0, vS1; flat in vec3 vObj; flat in float vSign; flat in mat3 vL; flat in vec4 vBnd;
layout(location=0, index=0) out vec4 oColor; layout(location=0, index=1) out vec4 oThrough;
uniform vec3 uCam, uFwd; uniform float uTime; uniform vec3 uTeam[4]; uniform int uMode; uniform int uFront;
uniform vec4 uFog0, uFog1; uniform vec3 uFogSun, uFogAway, uFogToward;   // density falloff height start | min power on
uniform int uSkyN, uSunN; uniform vec3 uSky[8]; uniform vec3 uSun[8];
uniform sampler2D uLmA, uLmD;
float sdiv(float a, float b) { return b == 0.0 ? 0.0 : a / b; }
float spow(float a, float b) { return a <= 0.0 ? (b == 0.0 ? 1.0 : 0.0) : pow(a, b); }
float smod(float a, float b) { return b == 0.0 ? 0.0 : a - b * trunc(a / b); }
vec4 pano(sampler2D t, float x, float y, float z) {
  vec3 d = vec3(x, -y, z); float l = length(d);
  if (l == 0.0) return vec4(0.0);
  d /= l;
  return textureLod(t, vec2(atan(d.y, -d.x) / 6.28318531 + 0.5, 0.5 - asin(clamp(d.z, -1.0, 1.0)) / 3.14159265), 0.0);
}
vec3 shine(vec3 n, vec3 v, float p) {                // Blinn-Phong with the game's exponent
  vec3 s = vec3(0.0);
  for (int i = 0; i < uSunN; i++) { float k = dot(n, normalize(uSun[2*i] + v)); if (k > 0.0) s += uSun[2*i+1] * pow(k, max(p, 1.0)); }
  return s;
}
vec3 dynamicLight(vec3 n) {
  float up = n.z * 0.5 + 0.5, dn = 1.0 - up; vec3 s = vec3(0.0);
  for (int i = 0; i < uSkyN; i++) s += uSky[2*i] * up * up + uSky[2*i+1] * dn * dn;
  for (int i = 0; i < uSunN; i++) s += uSun[2*i+1] * max(dot(n, uSun[2*i]), 0.0);
  return s;
}
void lightmap(out vec3 a, out vec3 d) {
  int k = int(vS1.w);                              // 0 none, 1 vertex, 2 + uv set texture
  if (k == 1) { a = vLmA; d = vLmD; return; }
  vec2 uv = k == 2 ? vUV01.xy : k == 3 ? vUV01.zw : k == 4 ? vUV23.xy : vUV23.zw;
  uv = uv * vLmST.xy + vLmST.zw;
  a = texture(uLmA, uv).rgb * vS0.rgb; d = texture(uLmD, uv).rgb * vS1.rgb;
}
const vec3 B0 = vec3(0.0, 0.816497, 0.57735), B1 = vec3(-0.707107, -0.408248, 0.57735), B2 = vec3(0.707107, -0.408248, 0.57735);
const vec3 FLIP = vec3(1.0, -1.0, 1.0);
void fog(out vec3 col, out float f) {
  col = vec3(0.0); f = 1.0;
  if (uFog1.z == 0.0) return;
  vec3 r = vPos - uCam; float dist = length(r) * 100.0; r = normalize(r) * FLIP;
  float dz = r.z * dist, base = uFog0.x * exp2(-uFog0.y * (uCam.z * 100.0 - uFog0.z));
  if (abs(dz) < 0.01) dz = 0.01;
  float h = dz * uFog0.y, line = (1.0 - exp2(-h)) / h;
  f = max(min(exp2(-max(dist - uFog0.w, 0.0) * base * line), 1.0), uFog1.x);
  float l = pow(abs(dot(r, uFogSun) * -0.499 + 0.5), uFog1.y);
  col = mix(uFogAway, uFogToward, l) * (1.0 - f);
}
"""
_OPS = {
    "add": "{0}+{1}", "mul": "{0}*{1}", "div": "sdiv({0},{1})", "min": "min({0},{1})", "max": "max({0},{1})", "pow": "spow({0},{1})",
    "sqrt": "sqrt(max({0},0.0))", "exp2": "exp2({0})", "log2": "log2(max({0},1e-20))", "abs": "abs({0})", "frac": "fract({0})", "floor": "floor({0})",
    "ceil": "ceil({0})", "trunc": "trunc({0})", "round": "round({0})", "sin": "sin({0})", "cos": "cos({0})", "fmod": "smod({0},{1})", "atan": "atan({0})",
    "lt": "float({0}<{1})", "ge": "float({0}>={1})", "eq": "float({0}=={1})", "ne": "float({0}!={1})", "sel": "({0}!=0.0?{1}:{2})",
}
OPAQUE = ("BLEND_Opaque", "BLEND_Masked", "BLEND_SoftMasked", "BLEND_DitheredTranslucent")
MODES = {"final": 0, "color": 1, "light": 2, "normal": 3, "studio": 4}


def _input(name: str, c: int) -> str:
    x = "xyzw"[c]
    t = {
        "TEXCOORD0": f"vUV01.{x}", "TEXCOORD1": f"vUV23.{x}", "TEXCOORD10": ("T.x", "B.x", "N.x", "0.0")[c], "TEXCOORD11": ("T.z", "B.z", "N.z", "vSign")[c],
        "TEXCOORD7": ("T.z", "B.z", "N.z", "1.0")[c], "TEXCOORD4": f"fogIn.{x}", "COLOR0": f"vCol.{x}", "TIME": "uTime", "DEPTH": "depth",
        "SV_ISFRONTFACE0": "front",
    }
    if name in t:
        return t[name]
    if name == "OBJECTBOUNDS":
        return f"(vBnd * vec4(100.0, -100.0, 100.0, 100.0)).{x}"
    if name[:3] in ("LTW", "WTL") and c < 3:       # axes of the object and their inverse
        return f"{'vL' if name[0] == 'L' else 'inverse(vL)'}[{name[3]}].{x}"
    if name in ("PCOLOR", "PDYN"):                 # particle colour and dynamic parameter
        return f"{'vLmST' if name == 'PCOLOR' else 'vS0'}.{x}"
    v = {"TEXCOORD5": "wp", "TEXCOORD6": "cv", "RELPOS": "rel", "CAMERA": "cam", "CAMFWD": "fwd", "TEAM0_A": "uTeam[0]", "TEAM1_A": "uTeam[1]", "TEAM0_B": "uTeam[2]", "TEAM1_B": "uTeam[3]",
         "TEXCOORD2": "lmA", "TEXCOORD3": "lmD", "OBJECTPOS": "op"}.get(name)
    if v:
        return f"{v}.{x}" if c < 3 else "1.0"
    return "1e6" if name == "SCENE" else "0.0"


def _vertex_input(name: str, c: int) -> str:
    x, y = "xyzw"[c], "zyxw"[c]
    if name == "LTW3":
        return f"(org * vec3(100.0, -100.0, 100.0)).{x}"
    if name.startswith("TEXCOORD") and name[8:] in "0123" and c < 2:
        n = int(name[8:])
        return f"aUV{'01' if n < 2 else '23'}.{'xyzw'[n % 2 * 2 + c]}"
    t = {"POSITION0": f"(aPos * vec3(100.0, -100.0, 100.0)).{x}", "TANGENT0": f"(aTan.xyz * vec3(0.5, -0.5, 0.5) + 0.5).{x}", "NORMAL0": f"(aNor * vec3(0.5, -0.5, 0.5) + 0.5).{x}",
         "CAMERA": f"(uCam * vec3(100.0, -100.0, 100.0)).{x}", "OBJECTPOS": f"(vObj * vec3(100.0, -100.0, 100.0)).{x}"}
    if name in t:
        return t[name] if c < 3 else "(aTan.w * 0.5 + 0.5)" if name == "NORMAL0" else "1.0"
    if name == "COLOR1":
        return f"aCol.{y}"
    return "0.0" if name.startswith(("CB", "TEXCOORD")) else _input(name, c)


def _ribbon_input(name: str, c: int) -> str:
    x, game = "xyzw"[c], "* vec3(100.0, -100.0, 100.0))"
    t = {"POSITION0": f"(vPos {game}", "NORMAL0": f"((vPos - vTan) {game}", "CAMERA": f"(uCam {game}", "OBJECTPOS": f"(uXf[3].xyz {game}", "OBJECTBOUNDS": f"(uXf[3].xyz {game}",
         "CAMRIGHT": "(uRight * vec3(1.0, -1.0, 1.0))", "CAMUP": "(uUp * vec3(1.0, -1.0, 1.0))"}
    if name in t:
        return f"{t[name]}.{x}" if c < 3 else "1.0"
    t = {"TEXCOORD0": "vUV01", "TEXCOORD1": "iCol", "TEXCOORD2": "iDyn"}
    return f"{t[name]}.{x}" if name in t else "spin" if name == "BLENDWEIGHT0" else "uTime" if name == "TIME" else "0.0"


def moved(vs: str, mat: dict) -> str:
    """The vertex shader with the movement the material gives its vertices."""
    v = mat.get("vertex")
    if not v or "//MOVE" not in vs:
        return vs
    code, _ = graph(v["nodes"], _ribbon_input if "BeamTrail" in v["factory"] else _vertex_input)
    p = ", ".join(f"n{i}" for i in v["position"])
    return vs.replace("void main() {", MATHS + "void main() {").replace("//MOVE", f"{code}\n  vPos = vec3({p}) * vec3(0.01, -0.01, 0.01);")


def graph(nodes: list, _input=_input) -> tuple[str, list]:
    """GLSL statements defining n<i> for every node, and the textures in unit order."""
    lines, units, fetched = [], [], {}
    for i, n in enumerate(nodes):
        op = n[0]
        if op == "c":
            e = repr(float(n[1]))
            e = "0.0" if e in ("nan", "inf", "-inf") else e
        elif op == "in":
            e = _input(n[1], n[2])
        elif op in ("tex", "cube"):
            k = op, n[1], *n[3:]
            if k not in fetched:
                if n[1] not in units:
                    units.append(n[1])
                u, a = units.index(n[1]), [f"n{j}" for j in n[3:]]
                fetched[k] = f"t{len(fetched)}"
                lines.append(f"vec4 {fetched[k]}=" + (f"texture(uT{u},vec2({a[0]},{a[1]}));" if op == "tex" else f"pano(uT{u},{a[0]},{a[1]},{a[2]});"))
            e = f"{fetched[k]}.{'xyzw'[n[2]]}"
        else:
            e = _OPS[op].format(*(f"n{j}" for j in n[1:]))
        lines.append(f"float n{i}={e};")
    return "\n".join(lines), units


SURFACE = """
void main() {
  if (uFront == 1 && !gl_FrontFacing) discard;
  if (uFront == 2 && gl_FrontFacing) discard;
  vec3 N = normalize(vNor) * FLIP, T = normalize(vTan) * FLIP, B = cross(N, T) * vSign;
  vec3 wp = vPos * vec3(100.0, -100.0, 100.0), op = vObj * vec3(100.0, -100.0, 100.0);
  vec3 cam = uCam * vec3(100.0, -100.0, 100.0), rel = wp - cam, fwd = uFwd * FLIP;
  vec3 vv = normalize(uCam - vPos) * FLIP; float depth = dot(vPos - uCam, uFwd) * 100.0, front = SFACING;
  vec3 cv = vec3(dot(vv, T), dot(vv, B), dot(vv, N));
  vec3 fogC; float fogF; fog(fogC, fogF);
  vec4 fogIn = FOGIN;
  vec3 lmA, lmD; bool baked = vS1.w > 0.5;
  if (baked) lightmap(lmA, lmD); else { lmA = dynamicLight(N); lmD = vec3(1.0); }
"""


def program(mat: dict) -> tuple[str, str, list]:
    """Vertex and fragment shader of a material, and its texture keys."""
    kind = mat.get("kind", "surface")
    fs, units = fragment(mat)
    if kind == "trail":
        fs = fs.replace("flat in vec4 vLmST, vS0, vS1;", "in vec4 vLmST, vS0; flat in vec4 vS1;")
    return moved({"sprite": SPRITE_VERTEX, "trail": TRAIL_VERTEX, "mesh": FX_MESH_VERTEX}.get(kind, CAMERA_VERTEX), mat), fs, units


def fragment(mat: dict) -> tuple[str, list]:
    """Fragment shader for one exported material, and its texture keys by unit."""
    blend, unlit = mat["blend"], mat["lighting"] == "MLM_Unlit"
    solid = blend in OPAQUE
    if mat["source"] == "shader":
        code, units = graph(mat["nodes"])
        o = mat["outputs"]
        v3 = lambda k: "vec3(" + ",".join(f"n{i}" for i in o[k][:3]) + ")"
        emissive, lit = v3("emissive"), "diffuse" in o
        diffuse, normal = (v3("diffuse"), f"normalize({v3('normal')})") if lit else ("vec3(0.0)", "N")
        alpha = f"n{o['alpha'][0]}" if o.get("alpha") else "1.0"
        mask = f"n{o['mask'][0]}" if o.get("mask") else "1.0"
        behind = v3("behind") if "behind" in o else None
        spec = o.get("specular") if lit else None
        if spec and all(mat["nodes"][i] == ["c", 0.0] or mat["nodes"][i] == ["c", 0] for i in spec[:3]):
            spec = None
    else:
        s, units, code, spec = mat.get("simple", {}), [], "", None
        tint = s.get("tint", [1, 1, 1])
        base = f"vec3({tint[0]},{tint[1]},{tint[2]})*0.5"
        alpha = "1.0"
        if "base" in s:
            units.append(s["base"]["key"])
            code = f"vec4 t0=texture(uT0,vUV01.xy*vec2({s['base']['scale'][0]},{s['base']['scale'][1]}));"
            base, alpha = f"t0.rgb*vec3({tint[0]},{tint[1]},{tint[2]})", "t0.a"
        lit = not unlit
        emissive, diffuse, normal, mask, behind = ("vec3(0.0)", base, "N", alpha, None) if lit else (base, "vec3(0.0)", "N", alpha, None)
    fog_in = "vec4(0.0,0.0,0.0,1.0)" if solid or blend == "BLEND_Modulate" else "vec4(vec3(0.0),fogF)" if blend == "BLEND_Additive" else "vec4(fogC,fogF)"
    face = "gl_FrontFacing?1.0:0.0"
    body = [HEAD, *(f"uniform sampler2D uT{i};" for i in range(len(units))), SURFACE.replace("FOGIN", fog_in).replace("SFACING", face), code]
    body.append(f"vec3 E={emissive}, D={diffuse}, S={normal}; float A=clamp({alpha},0.0,1.0);")
    if blend in OPAQUE[1:]:
        body.append(f"if ({mask} < 0.5) discard;")
    if solid:
        body.append("""
  vec3 light;
  if (baked) { vec3 q = vec3(dot(S,T), dot(S,B), dot(S,N)); vec3 w = max(vec3(dot(q,B0), dot(q,B1), dot(q,B2)), 0.0); light = lmA * dot(lmD, w*w); }
  else light = dynamicLight(S);
  vec3 c, H = %s;
  if (uMode == 1) c = %s;
  else if (uMode == 2) c = %s;
  else if (uMode == 3) c = S * 0.5 + 0.5;
  else if (uMode == 4) { float k = max(dot(S, normalize(vec3(0.4, 0.5, 0.75))), 0.0) + 0.35 * max(dot(S, normalize(vec3(-0.7, -0.4, 0.2))), 0.0); c = D * (0.35 + k) + E; }
  else c = (D * light + H + E) * fogF + fogC;
  oColor = vec4(c, 1.0); oThrough = vec4(0.0);
}""" % (f"baked ? vec3(0.0) : {v3('specular')} * shine(S, normalize(uCam - vPos), n{o['gloss'][0]} * 64.0)" if spec else "vec3(0.0)", *(("D + E", "light * 0.5") if lit else ("E", "vec3(0.0)"))))
    else:
        # colour added to the picture, and how much of the picture behind stays
        body.append("vec3 c = E; vec3 keep;")
        if blend == "BLEND_Additive":
            body.append("keep = vec3(1.0);")
        elif blend in ("BLEND_Modulate", "BLEND_ModulateAndAdd"):
            body.append("keep = E; c = vec3(0.0);")
        elif blend == "BLEND_AlphaComposite":
            body.append("keep = vec3(1.0 - A);")
        else:
            body.append(f"keep = vec3(1.0 - A){f' + A * max({behind}, 0.0)' if behind else ''}; c *= A;")
        body.append("if (uMode == 2 || uMode == 3) { c = vec3(0.0); keep = vec3(1.0); }\n  oColor = vec4(max(c, 0.0), 1.0); oThrough = vec4(keep, 1.0);\n}")
    return "\n".join(body), units


def bake_fragment(mat: dict) -> tuple[str, list]:
    """Writes the surface colour (rgb, opacity) and the emission as two images."""
    code, units = graph(mat["nodes"])
    o = mat["outputs"]
    v3 = lambda k: "vec3(" + ",".join(f"n{i}" for i in o[k][:3]) + ")"
    lit = "diffuse" in o
    alpha = f"n{o['mask'][0]}" if o.get("mask") else f"n{o['alpha'][0]}" if mat["blend"] == "BLEND_Translucent" else "1.0"
    head = HEAD.replace("layout(location=0, index=0) out vec4 oColor; layout(location=0, index=1) out vec4 oThrough;",
                        "layout(location=0) out vec4 oColor; layout(location=1) out vec4 oGlow;")
    # A surface seen straight on, without fog.
    surf = SURFACE.replace("FOGIN", "vec4(0.0,0.0,0.0,1.0)").replace("SFACING", "1.0").replace("vec3 cv = vec3(dot(vv, T), dot(vv, B), dot(vv, N));", "vec3 cv = vec3(0.0, 0.0, 1.0);") \
        .replace("float depth = dot(vPos - uCam, uFwd) * 100.0", "float depth = 1000.0") \
        .replace("rel = wp - cam, fwd = uFwd * FLIP;", "fwd = vec3(0.0, 0.0, -1.0), rel = fwd * 1000.0;")
    tail = f"vec3 c = max({v3('diffuse') if lit else v3('emissive')}, 0.0), g = {v3('emissive') if lit else 'vec3(0.0)'}; float a = {alpha};"
    if mat["blend"] == "BLEND_Additive":
        tail += "a = clamp(max(c.r, max(c.g, c.b)), 0.0, 1.0); c /= max(a, 1e-4);"
    return "\n".join([head, *(f"uniform sampler2D uT{i};" for i in range(len(units))), surf, code, tail, "oColor = vec4(c, clamp(a, 0.0, 1.0)); oGlow = vec4(max(g, 0.0), 1.0);\n}"]), units
