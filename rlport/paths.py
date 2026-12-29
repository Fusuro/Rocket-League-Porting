"""Folders used by the program."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDON_DIR = os.path.join(ROOT, "blender_addon")
# Everything the program creates stays inside its own folder unless overridden.
DATA_DIR = os.environ.get("RLPORT_DATA") or os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
DEFAULT_EXPORTS = os.path.join(ROOT, "exports")
