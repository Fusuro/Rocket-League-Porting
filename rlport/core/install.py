"""Locate Rocket League installations (Steam and Epic) and list map packages."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace

COOKED = os.path.join("TAGame", "CookedPCConsole")


@dataclass(frozen=True)
class Install:
    root: str
    store: str

    @property
    def cooked(self) -> str:
        return os.path.join(self.root, COOKED)


def validate(root: str) -> str | None:
    """Return the install root if ``root`` is, contains, or is inside one."""
    root = os.path.abspath(root)
    cand = [root, os.path.join(root, "rocketleague")]
    p = root
    for _ in range(3):
        p = os.path.dirname(p)
        cand.append(p)
    for c in cand:
        if os.path.isfile(os.path.join(c, COOKED, "Engine.upk")):
            return c
    return None


def _steam_roots():
    try:
        import winreg
    except ImportError:
        return
    paths = []
    for hive, key, val in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                           (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath")):
        try:
            with winreg.OpenKey(hive, key) as k:
                paths.append(os.path.normpath(winreg.QueryValueEx(k, val)[0]))
        except OSError:
            pass
    libs = {}
    for p in paths:
        libs[p.lower()] = p
        try:
            with open(os.path.join(p, "steamapps", "libraryfolders.vdf"), encoding="utf-8") as f:
                for m in re.finditer(r'"path"\s+"([^"]+)"', f.read()):
                    q = os.path.normpath(m.group(1).replace("\\\\", "\\"))
                    libs[q.lower()] = q
        except OSError:
            pass
    for p in libs.values():
        yield os.path.join(p, "steamapps", "common", "rocketleague")


def _epic_roots():
    d = os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), "Epic", "EpicGamesLauncher", "Data", "Manifests")
    try:
        names = os.listdir(d)
    except OSError:
        return
    for n in names:
        if n.endswith(".item"):
            try:
                with open(os.path.join(d, n), encoding="utf-8") as f:
                    j = json.load(f)
            except (OSError, ValueError):
                continue
            if j.get("AppName") == "Sugar" or "rocket league" in j.get("DisplayName", "").lower():
                yield j.get("InstallLocation", "")


def detect() -> list[Install]:
    out, seen = [], set()
    for store, roots in (("Steam", _steam_roots()), ("Epic Games", _epic_roots())):
        for root in roots:
            ok = validate(root) if root and os.path.isdir(root) else None
            if ok and ok.lower() not in seen:
                seen.add(ok.lower())
                out.append(Install(ok, store))
    return out


# Friendly arena names for package prefixes; unknown packages keep their own name.
NAMES = {
    "stadium": "DFH Stadium", "park": "Beckwith Park", "trainstation": "Urban Central",
    "eurostadium": "Mannfield", "utopiastadium": "Utopia Coliseum", "neotokyo": "Neo Tokyo",
    "underwater": "AquaDome", "wasteland": "Wasteland", "arc": "Starbase ARC", "beach": "Salty Shores",
    "farm": "Farmstead", "chn_stadium": "Forbidden Temple", "cs": "Champions Field", "music": "Neon Fields",
    "outlaw": "Deadeye Canyon", "street": "Sovereign Heights", "woods": "Drift Woods", "uf": "Futura Garden",
    "haunted_trainstation": "Urban Central (Haunted)", "hoopsstadium": "Dunk House", "hoopsstreet": "The Block",
    "throwbackstadium": "Throwback Stadium", "shattershot": "Core 707", "bb": "Champions Field (NFL)",
    "ff": "Estadio Vida", "fni_stadium": "FNI Stadium", "paname": "Parc de Paris", "ko_calavera": "Calavera",
    "ko_carbon": "Carbon", "ko_quadron": "Quadron", "mall": "Boostfield Mall", "outlaw_oasis": "Deadeye Canyon (Oasis)",
}


# Levels no list of names covers: pieces and backgrounds players never choose, and arenas that share a title.
OWN = {
    "menu_main_p": ("Main Menu", ""), "bg_mall_day_p": ("Boostfield Mall", "Menu background"), "bg_stadium_10a_p": ("DFH Stadium", "Menu background"),
    "bg_uf_day_p": ("Futura Garden", "Menu background"), "bg_uf_night_p": ("Futura Garden", "Menu background, night"), "bg_woods_day_p": ("Drift Woods", "Menu background"),
    "bg_woods_night_p": ("Drift Woods", "Menu background, night"), "mall_oob_p": ("Boostfield Mall", "Surroundings"), "outlaw_oasis_fx_p": ("Deadeye Canyon", "Oasis effects"),
    "neotokyo_hax_signs_p": ("Neo Tokyo", "Hacked, signs"), "neotokyo_hax_signs_off_p": ("Neo Tokyo", "Hacked, signs off"), "labs_underpass_v0_p": ("Underpass", ""),
    "park_bman_p": ("Beckwith Park", "Gotham Night"), "labs_cosmic_v4_p": ("Cosmic", "Version 2"), "labs_doublegoal_v2_p": ("Double Goal", "Version 2"), "labs_octagon_02_p": ("Octagon", "Version 2"),
}


@dataclass(frozen=True)
class MapEntry:
    package: str
    title: str
    variant: str
    size: int

    @property
    def name(self) -> str:
        """One line, also usable as a folder name."""
        return safe(f"{self.title} ({self.variant})" if self.variant else self.title)


def safe(name: str) -> str:
    return "".join("" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip(" .") or "Unnamed"


def list_maps(cooked: str) -> list[MapEntry]:
    from . import toga
    out, shop = [], toga.maps()
    with os.scandir(cooked) as it:
        for f in it:
            n = f.name
            if not n.lower().endswith("_p.upk"):
                continue
            base = n[:-6]
            low = base.lower()
            key = next((k for k in sorted(NAMES, key=len, reverse=True) if low == k or low.startswith(k + "_")), None)
            title = NAMES[key] if key else base.replace("_", " ")
            variant = base[len(key):].strip("_").replace("_", " ") if key else ""
            title, variant = OWN.get(n[:-4].lower()) or shop.get(n[:-4].lower(), (title, variant))
            out.append(MapEntry(n[:-4], title, variant, f.stat().st_size))
    out.sort(key=lambda m: (m.title, m.variant, m.package))
    seen: dict = {}
    for i, m in enumerate(out):                     # two arenas never share a name
        n = seen[m.name] = seen.get(m.name, 0) + 1
        if n > 1:
            out[i] = replace(m, variant=f"{m.variant} {n}".strip())
    return out


def map_name(cooked: str, package: str) -> str:
    return next((m.name for m in list_maps(cooked) if m.package.lower() == package.lower()), package)
