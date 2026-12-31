# Rocket League Porting Tool

Reads the Rocket League files installed on this PC and rebuilds arenas, vehicles, boost
trails, balls, goal explosions and Rumble powers in Blender, as close to the in-game look as the
files allow, with a 3D preview of each. Exports for Octane in Blender and for Cinema 4D are included. The game folder is only read, never changed.

This program was **VIBECODED**, use with caution.

**IMPORTANT** 
Unfortunately Oodle library (`oo2core*.dll`) is proprietary and cannot be shared on GitHub but it is NECESSARY to read the games shaders correctly.

How to get the (`oo2core*.dll`) file
Easy way:
Join the Rocket League Skins Wiki discord to download the oodle file: https://discord.gg/CYb3Wdd
it can be found in the #rl-porting-master channel

Hard way:
The (`oo2core*.dll`) file can be obtained by downloading Unreal Engine and can be found in its install location:
C:\UE_5.9\Engine\Source\Programs\Shared\EpicGames.Oodle\2.9.10\runtimes\win-x64\native
^ this is the default installation route but it changes depending on where you install Unreal Engine

Once acquired, simply create a folder inside Rocket League Porting folder, name it "tools" and place (`oo2core*.dll`) file inside

## Requirements

| | |
|---|---|
| Windows 10 or 11, 64-bit | graphics driver with OpenGL 4.3 |
| Rocket League | Steam or Epic, found automatically or chosen by hand |
| Blender 5.x | needed for every export. Tested with 5.3.1. A copy in `tools/blender` is used when present |
| Internet, for the decryption keys | the key and name lists of [Toga-Files](https://github.com/ShinyEmii/Toga-Files) are downloaded at most once a day. Without a connection the last copy is used |
| Oodle library (`oo2core*.dll`) | needed to read the game's shaders.   

Without Oodle the program still works, but materials are guessed from texture
names instead of coming from the game's shaders, and look clearly worse.

## Start

Extract `Rocket League Porting.zip`.

Double-click `Rocket League Porting.exe`. It needs the folders next to it (`runtime`,
`rlport`, `blender_addon`), so keep them together. Python does not have to be installed.
The program is not signed, so Windows may ask before the first start: *More info*, *Run anyway*.

### Arenas

1. **Scan Game Files** lists the arenas.
2. Choose one (Ctrl or Shift for several) and press **Extract Map**. It takes 5 to 20 seconds.
   The very first extraction also indexes the shader library.
3. Look around in the preview. Click an object to select it.
4. Choose a fidelity mode and file types on the right, then **Export files**.

Extracted arenas go to `exports/<arena name>`, finished files to `exports/<arena name>/export`.
Both folders can be changed on the Game Installation page.

### Vehicles

Choose body, decal, wheels (one set for all four), boost, topper, antenna and paint finishes, paint each part, pick the
team and its colours, or press **Random**. The car in the preview changes at once. Designs can be
saved. Steering, suspension, body height, tilt and the boost can be tried in the preview.
**Export to Blender** writes the car with the same controls, ready to animate.

### Export to

The list at the top right chooses the program every export is made for.

| | |
|---|---|
| Blender | the game's shaders as nodes, with controls and animation |
| Octane Blender | a .blend whose materials also carry plain pictures. In a Blender where OctaneRender is active, press **Prepare for Octane** in the RL Porting tab to build the Octane nodes |
| Cinema 4D | FBX for still parts, Alembic for what moves, textures, and a script. In Cinema 4D choose *Extensions > User Scripts > Run Script* and open the .py file. Keep its folder together |

**Both Octane and Cinema 4D support are still a work in progress, they are most likely not going to work 100% of the time**

### Lists and background

**A to Z / Rarity** sorts every item list. Vehicles, balls, boosts, explosions and powers are shown inside an
extracted arena when there is one; choose another or **No arena** above the preview.

### Balls, boost trails, goal explosions, Rumble powers

Choose one and it plays in the preview. Goal explosions and powers are exported as animations, not
as a still. A power is shown the way it acts in a match, with stand-in cars and ball.

### Following a path in Blender

1. Import a boost or a vehicle and select it.
2. In the 3D view press N, open **RL Porting**, and under **Selected Item** press **New Path**.
3. Edit the curve like any Blender curve, or choose your own under **Path**.
4. Set **Speed** and **Start Frame** and press **Update Boost**. The trail is worked out again along
   the curve. Press it again after changing the curve or the speed.

The boost also follows an item moved with ordinary keyframes: press **Update Boost** after animating
it. **Turn Wheels from Movement** then turns the wheels to match. **Boosting** can be keyframed.

### Settings

**Settings > Customize** changes the theme, accent colour, font, text size, spacing, corners, the
side of the menu and the preview background.

To use your own logo, save it as `assets/logo.png` and run `python packaging/build.py --exe`.

### Preview

Drag orbits, right-drag looks around, middle-drag pans, the wheel zooms, W A S D flies.
Views: Final, Base colour, Lighting, Studio, Normals, Wireframe, and Edges on top of any of them.
**Compare** puts a second extracted arena, or the game's own picture, next to it.

## Fidelity modes

| Mode | Materials | Lighting | Use it for |
|---|---|---|---|
| Visual Reconstruction | the game's shaders as Blender nodes | the game's baked light, fog, bloom and tone curve | the closest match. Cannot be relit |
| Blender Optimized | the game's shaders as Blender nodes | the game's lights as Blender lights | relighting, animation |
| Original Assets | Principled BSDF with the untouched textures | the game's lights | your own materials. Packed textures hold data in their channels and show odd colours until you wire them yourself |

FBX, OBJ and glTF cannot store shaders. For these the colours are baked to plain
textures, so moving, reflective and view-dependent effects are lost. Painted vertex
colours are kept in glTF. FBX carries them as a colour layer that is not multiplied in,
and OBJ has none, so crowds are grey in those two.

## Blender add-on

Press **Install add-on in Blender** on the Game Installation page, or make a zip:

```powershell
python -m rlport addon --zip rl_porting.zip
```

In Blender, press N in the 3D view and open **RL Porting**. It imports, updates and removes
extracted arenas and items, with the same modes and choices as the app. **Selected Item** holds the
controls of a vehicle and the path of a boost. The add-on is needed to change a path or the boost
after import; steering, suspension and the animations work in the .blend without it. While it is enabled,
**Send to open Blender** in the app imports straight into the running Blender, over a
connection that only accepts this PC.

Set the 3D view to Rendered. EEVEE and Cycles both work.

## Command line

```powershell
python -m rlport maps
```
```powershell
python -m rlport extract Stadium_P Beach_P
```
```powershell
python -m rlport export "exports/DFH Stadium" --formats blend,glb,fbx,obj,png --mode VISUAL
```
```powershell
python -m rlport export "exports/DFH Stadium" --target c4d
```
```powershell
python -m rlport items --kind boost
```
```powershell
python -m rlport item boost boost_tornado
```

These use an installed Python 3.12 or newer with `python -m pip install -r requirements.txt`. Without
one, use `runtime/python.exe` in place of `python`.

`python -m rlport <command> --help` lists all options.

## What you get and what you do not

See [docs/FIDELITY.md](docs/FIDELITY.md) for what is extracted, approximated and missing.
Every extracted arena also has its own list in the app under **Fidelity report**.
How the files work is in [docs/FORMATS.md](docs/FORMATS.md).

**Encrypted files.** Shop items and some arenas are encrypted. The program uses the keys Emii publishes in
[Toga-Files](https://github.com/ShinyEmii/Toga-Files); **Update decryption keys** on the Game Installation page
asks for new ones. In the tested version all 116 arenas, 228 of 236 bodies, 453 of 466 boosts and 356 of 364 goal
explosions open. Tick **Encrypted** in a list to see the rest. You can also give a text file with keys of your
own, one 64-digit hex key per line.

**Names.** Item names come from Emii's lists. Ball names and some arena names were written by hand.

**Part of ….** 11 packages are pieces the game loads into another arena, and are labelled
so. Extract the parent to get everything together.

## Example

`exports/DFH Stadium` holds the arena, extracted, with `export/DFH Stadium.blend` and a
rendered picture. Open the .blend, or start the app and choose DFH Stadium.

## Tests

```powershell
python -m unittest discover -s tests -t .
```

The tests in `test_game.py` and `test_items.py` need the game and Blender, and are skipped without them.

## Folders

| | |
|---|---|
| `rlport/core` | finding the game, reading packages |
| `rlport/ue3` | meshes, textures, materials, baked light |
| `rlport/shader` | the shader cache, and translating shaders to graphs |
| `rlport/scene` | placing levels, objects, lights and effects; vehicles, boosts, explosions, powers |
| `rlport/export` | writing arenas, baking for exchange formats |
| `rlport/gl` | 3D preview |
| `rlport/app` | desktop program |
| `rlport/blender`, `blender_addon` | Blender export and add-on |
| `runtime` | the Python that the .exe uses |
| `packaging` | builds the .exe, `runtime` and the ZIP |
| `data` | settings, history, cache and logs. Safe to delete |

## Credits

Developed and tested by Fusuro2K. Decryption repositories by ShinyEmii https://github.com/ShinyEmii. This program is free of use. Any questions,
contact Fusuro2K on Discord.

The arenas and items are the work of Psyonix and its partners. Extract them for personal use, and check their terms
before publishing anything made with them.
