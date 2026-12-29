# What is original, what is approximated, what is missing

Tested on 28 December 2026 with the installed version. With Emii's key lists all 116 arena
packages open. Of the 18,730 packages looked at, 656 are still locked and 1 could not be read.

For version 0.2, the 93 arenas that opened then were drawn in the preview and rendered in Blender
5.3.1 without errors. For 0.3, the 23 arenas that open since then were extracted and drawn in the preview
without errors; three arenas (DFH Stadium, Forbidden Temple Day, Farmstead Night) were rendered in Blender.
22 balls, 32 boosts and a sample of vehicles, decals, wheels and
goal explosions were drawn and looked at, not every item. Nothing was compared with the running game,
only with its own pictures.

**Octane and Cinema 4D were not installed on the test computer. Neither export has been opened in
the real program.** The Octane nodes were checked with stand-ins of the same names, the Cinema 4D
script with a stand-in for its Python module, and the FBX and Alembic files by loading them in Blender.

Skies are up to 4000 km away. Importing an arena raises the end of the scene camera and of
the 3D views to match. Give cameras you add later the same Clip End, and a Clip Start of
0.1 m, or the sky is cut off.

## Extracted from the files

- Static meshes: every vertex, triangle, normal, tangent, UV set and vertex colour, with
  original names. Lower levels of detail on request.
- Position, rotation, scale and mirroring of every placed object, including streamed levels
  and foliage instances. 1 Blender unit = 1 metre = 100 game units.
- Textures at full stored resolution, all channels, with their wrap modes.
- Materials: the game's own compiled pixel shader for each material, with the instance's
  values, turned into a node graph. About 99.7 % of the materials in the 93 arenas. The rest
  have no compiled shader in the cache and are rebuilt from their textures.
- Baked light, as lightmaps or per vertex, including its direction.
- Lights with colour, brightness, radius and cone; sky light; height fog.
- Bloom, tone curve, shadow, midtone and highlight grading, desaturation and tint.
- Skinned meshes with their looping animations, and objects moved by level scripts, matinees or
  their material (wheels, blades, flags, foliage).
- Particle systems: emitters, spawn rates, curves, sizes, colours, sub-images, orbits, attractors,
  ribbons, beams and mesh particles, with the values stored in the game.
- Vehicles: body, decal, wheels, topper, antenna, finishes, paints and team colours, with the game's
  own shaders and the attachment points stored in the body.
- Boost trails, goal explosions and the effects and props of the Rumble powers.
- Balls, with their high-speed trail.
- Lens flares placed on items, the lamps of vehicles, and specular light with the exponent of each material.

## Changed on purpose

- The flat, low-detail pitch that the game shows only far away is hidden in arenas that also have
  the detailed grass. It is kept as a hidden object.
- Boost pads that an arena places twice in the same spot are hidden. The small pads also have a
  separate mesh for their glow; that is not a copy.

## Approximated

| What | How |
|---|---|
| Reflections | the game stores no usable picture of its reflection captures, so they are rendered from the arena itself |
| Bloom | same weights and sizes, but Blender's blur is not the game's |
| Team colours | the default blue and orange palette |
| Engine values that exist only while playing | zero, or white where a surface asks for an engine buffer. This turns off snow sparkle |
| Particles | random numbers are ours, so no single spark is where the game puts it. The step is fixed at 60 per second |
| Lit smoke | drawn with its own colour, without the light that falls on it |
| Light on items | a neutral studio light and reflection of ours, or the light of an extracted arena when one is chosen as background |
| Lens flares | size and fading follow the stored values; the game also hides them behind objects, which is not done |
| Placeholders | textures the game fills in while playing (club logos, player pictures) show the picture stored in the file |
| How Rumble powers act | the props, effects and timings are the game's; the movement of the stand-in cars and ball is ours |
| Order of see-through surfaces | the game has a priority for each one. The preview follows it. Eevee sorts by object origin, so the origins of the far sky layers are moved to give the same order, and sky domes are cut into pieces for it; nothing changes place. Near surfaces with a priority are not corrected |
| Vehicle controls | the pivots come from the car; the limits of steering and suspension are ours |
| Refraction | glass and water do not bend what is behind them |
| Soft edges of fog sheets against geometry | not faded |
| Lights in *Blender Optimized* | Unreal fades a light to zero at its radius, Blender does not. Brightness is matched over the lit volume, so single spots differ |
| Octane, Cinema 4D | the game's shaders cannot run there. Colours, glow and opacity are baked to pictures, at one moment in time, so scrolling patterns stand still and reflections come from the renderer. Particles keep their movement, colour and fading; a pattern that changes over their life is stored in up to 64 steps |
| Cinema 4D sprites | face the camera that is in the export, not one added later. Alembic stores finished positions |
| Opacity that depends on the viewing angle | one average value in every baked format. The funnel of the Tornado looks more solid |
| FBX, OBJ, glTF colours | baked to plain textures as seen from the front. Decals, which mix two UV sets, get a picture of their own on a new unwrap; the original UV sets stay in FBX and glTF. Objects that cross the centre line get a mix of both team colours |

The app's fidelity report names the affected materials for each arena.

## Not recovered

- Spline meshes and projected decals.
- Screen effects of goal explosions (radial blur, camera shake, pictures that fill the screen), traced beams,
  materials an explosion puts on other objects, sounds, and particles that sit on the
  surface of a mesh.
- Score logic, moving screens and scoreboards: drawn by the game at run time, exported black.
- Items whose key is not in Emii's lists.
- The game's own table of names, which is encrypted with a key that is not public. Item and arena names come from
  Emii's lists. Ball names and some arena names were written by hand and may differ from the game.
- The marker on the ground below the ball.
- The dense fur-like grass layer; the ground under it is there.
- Ambient occlusion computed on screen, and screen-space effects in general.
- Fully dynamic level scripts. Levels loaded only by tutorials or menus are skipped unless
  `--scripted-levels` is given.

## Known differences from the official pictures

- DFH Stadium: the sky glow near the sun is stronger and more yellow.
- Salty Shores: slightly pink.
- Deadeye Canyon (Oasis): green aurora where the picture is purple.
- Mannfield: the sky next to the sun is very bright.
- Beckwith Park: grass less saturated.

The official pictures are promotional and partly retouched, and there was no side-by-side
check against the running game.
