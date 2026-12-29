# File format notes

Rocket League uses Unreal Engine 3 with changes by Psyonix. Everything here was checked
against the installed files. The packages are in `TAGame/CookedPCConsole`.

## Packages (`.upk`)

- File version 868. The summary is plain; the name, import and export tables that follow are
  AES-256-ECB. The table of compressed chunks is inside the encrypted part.
- Chunks are zlib. Offsets are 64-bit.
- Keys: the one published in the source code of UE Viewer, and the lists in
  [Toga-Files](https://github.com/ShinyEmii/Toga-Files), downloaded at most once a day to
  `data`. Only those files are requested; nothing about the user or the game is sent. Packages that
  do not decrypt with a known key are reported as locked, never guessed.

## Coordinates

The game is left-handed, Z up, in centimetres. Export mirrors Y and multiplies by 0.01. The
triangle order stays as stored; the tests check that faces agree with the stored normals. UV V is flipped on import in Blender.

`scene.json` holds metres in Blender space for matrices and meshes. Two things stay in game
space: mesh `bounds`, and positions inside shader graphs.

## Shaders

`RefShaderCache-PC-D3D-SM5.upk` holds one Oodle-compressed object per material. A scan
stores where each one is in `data/cache`; it takes seconds and is repeated after a game update.
A material is looked up by its id plus its static switches and masks. The base-pass pixel shader
(DXBC) is translated to scalar operations:

| Node | Meaning |
|---|---|
| `["c", v]` | constant |
| `["in", name, i]` | component of an input (UV, normal, view direction, world position, vertex colour, team colour) |
| `["tex", key, i, u, v]`, `["cube", key, i, x, y, z]` | texture read |
| `[op, a, b, …]` | arithmetic on earlier nodes |

`outputs` points to the nodes for emissive, diffuse, normal, specular, gloss, opacity, mask, and
the share of the background that shows through. Highlights are a separate output (`o3`) of the lit
shader, with their exponent. The same graph becomes Blender nodes, GLSL for the
preview, and NumPy for baking.

Inputs that the engine fills in, counted from its first register of the base pass: 26 camera position,
27 object position, 28 centre and radius of the object's bounds, 45 to 50 the object's axes, 56 the
direction the camera looks. The material's own values start at 57. `TEXCOORD5` is the position
relative to the camera. Materials that move their surface have their vertex shader translated too
(`vertex` in the material). In a vertex shader the constants after the material's own values are: an
offset that is zero here, then for ribbons the camera's position, right and up. The object's way up
sits among the engine's registers at a place that varies; it is told apart because it is multiplied
by positions, where a centre is added or subtracted.

A see-through material that covers everything in front of it, whatever its inputs, is marked `solid`.

Lit see-through particle materials have no forward shader in the cache. Their base shader is used,
without the light that falls on them.

## Items

`ProductAsset_*` objects name the parts of an item; the product list is in `TAGame`. An effect actor
(`FXActor_*`) lists its attachments with the events that start them: any of `AttachAny`, all of
`AttachAll`. Paints and team colours are applied as material and particle parameters.

A decal reads two UV sets. Bodies store them in either order; the shader says which is which. The sign of
the bitangent is the W of the stored tangent. Parts that stay hidden until something happens (flaps, wings,
trails) carry the state that shows them.

## Particles

Curves are stored as lookup tables. The simulation is one NumPy file,
`blender_addon/rl_porting/cascade.py`, shared by the preview and Blender. It runs in game units and
returns a table per emitter and frame. Blender turns the table into geometry with geometry nodes, so
sprites and ribbons face the camera that is used, and the 3D view while no camera is looked through.
A sprite can also be locked to an axis or to its movement; the lock is stored in the emitter.

A ribbon has two UV sets: the first runs from 0 at the newest end to 1 at the oldest, the second
repeats every `TilingDistance` along the way travelled.

## Light

Baked light is an average colour plus a dominant direction. The final colour of a lit surface is

    diffuse * average * dot(directional, saturate(basis . N)^2) + emissive

followed by height fog, bloom, grading and the tone curve. Post-process values count only when
their `bOverride_…` flag is set; otherwise the engine's effect chain supplies them.

Each copy of an instanced mesh has its own place in the lightmap, stored with its matrix (`biases`
in `lightmap`). The place stored for the group as a whole is not valid.

## An extracted arena or item

    scene.json            everything: objects, meshes, materials, textures, lights, fog, movers,
                          particle systems and where they are, report
    meshes/*.npz          co, no, ta, uv0…, col, ix (triangles), sec (first, count, slot)
    textures/*.png        original textures, .hdr for environment maps
    textures/baked/       flat colours for everything but Blender, made when first needed;
                          fx.npz: what colour and parameters do to each particle picture,
                          layout.npz: the new unwrap of surfaces that need one
    lighting/             lightmaps, vertex.npz for per-vertex light and colours
    export/               finished files
