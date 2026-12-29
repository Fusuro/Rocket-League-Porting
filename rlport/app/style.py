"""Colours, style sheet and icons."""
import os
import zlib

from PyQt6.QtCore import QByteArray, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

from .. import paths

# Everything below is set by :func:`theme`; other modules read it when they draw.
BG = PANEL = RAISED = LINE = TEXT = MUTED = ACCENT = BLUE = GOOD = WARN = BAD = "#000000"
EDGE = FAINT = SELECT = ON_ACCENT = ACCENT_HOVER = ACCENT_DIM = "#000000"
FONT, RADIUS, PAD, FAMILY, STAGE = 13, 6, 6, "Segoe UI", "#0b1424"
GAME = "TT Lakes Neue"                  # as people know it; the files may call themselves "... Trial"

# background, panel, raised, line, text, muted, edge, faint
THEMES = {
    "Rocket League": ("#050d1c", "#0a1930", "#122a4c", "#1b3d6b", "#f3f8ff", "#92b2d8", "#2f6cae", "#5f83ad"),
    "Dark": ("#12151a", "#181c23", "#222831", "#2b323d", "#dce1ea", "#8d97a8", "#465163", "#5b6474"),
    "Midnight": ("#0a0f1f", "#0f1630", "#182143", "#232e57", "#dfe6fb", "#8b98c4", "#42518a", "#5a679a"),
    "Black": ("#000000", "#0a0a0b", "#17181a", "#26282b", "#e6e6e8", "#94969c", "#45484e", "#62656c"),
    "Warm": ("#191512", "#211c18", "#2d2721", "#3a322b", "#ece3d9", "#a89b8d", "#5c5147", "#756a5f"),
    "Forest": ("#0f1613", "#141e19", "#1d2b24", "#273a31", "#dbe8e0", "#8aa496", "#40604f", "#587364"),
    "Light": ("#f3f4f6", "#ffffff", "#e9ebef", "#d5d9e0", "#1d222b", "#5d6675", "#a9b1bf", "#8a93a1"),
}
ACCENTS = ("#0f9dff", "#ff8b2c", "#e5484d", "#30a46c", "#a56bff", "#ff5fa2", "#f2c230", "#23c2c2")
DEFAULT = {"theme": "Dark", "accent": "#0f9dff", "font": 12, "radius": 4, "density": 6, "family": GAME, "stage": "#0b1424", "side": "left", "nav_text": True, "version": 3}


def _mix(a: str, b: str, f: float) -> str:
    x, y = QColor(a), QColor(b)
    return "#" + "".join(f"{round(p + (q - p) * f):02x}" for p, q in zip(x.getRgb()[:3], y.getRgb()[:3]))


def upgrade(look: dict) -> dict:
    """The look of an older version keeps its sizes and layout and takes the new colours and font."""
    if not look or look.get("version") == DEFAULT["version"]:
        return look
    return {**{k: v for k, v in look.items() if k in ("font", "density", "side", "nav_text")}, "version": DEFAULT["version"]}


def fonts() -> None:
    """Load the fonts that lie in assets/fonts."""
    d = os.path.join(paths.ROOT, "assets", "fonts")
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else ():
        if n.lower().endswith((".ttf", ".otf")):
            QFontDatabase.addApplicationFont(os.path.join(d, n))


def family(name: str) -> str:
    """An installed font: the one asked for, a variant of it, or one of Windows that comes close."""
    if name != GAME:
        return name
    from PyQt6.QtGui import QGuiApplication
    have = QFontDatabase.families() if QGuiApplication.instance() else []
    return next((x for x in (GAME, GAME + " Trial", "Bahnschrift") if x in have), "Segoe UI")


def caps(w, spacing: float = 0.6):
    """Capitals with a little air, like the headings of the game."""
    f = w.font()
    f.setCapitalization(QFont.Capitalization.AllUppercase)
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    w.setFont(f)
    return w


def theme(look: dict | None = None) -> None:
    """Take over the user's choices."""
    global BG, PANEL, RAISED, LINE, TEXT, MUTED, EDGE, FAINT, ACCENT, BLUE, GOOD, WARN, BAD, SELECT, ON_ACCENT, ACCENT_HOVER, ACCENT_DIM, FONT, RADIUS, PAD, FAMILY, STAGE
    k = {**DEFAULT, **(look or {})}
    BG, PANEL, RAISED, LINE, TEXT, MUTED, EDGE, FAINT = THEMES.get(k["theme"], THEMES[DEFAULT["theme"]])
    light = QColor(BG).lightness() > 128
    ACCENT = k["accent"] if QColor(k["accent"]).isValid() else DEFAULT["accent"]
    r, g, b = (x / 255 for x in QColor(ACCENT).getRgb()[:3])
    ON_ACCENT = "#14100a" if 0.3 * r + 0.59 * g + 0.11 * b > 0.45 else "#ffffff"
    ACCENT_HOVER, ACCENT_DIM = _mix(ACCENT, "#ffffff", 0.18), _mix(ACCENT, PANEL, 0.72)
    BLUE, GOOD, WARN, BAD = ("#1f6fd0", "#1d8a55", "#a56a00", "#c93c37") if light else ("#4aa3ff", "#58c08a", "#e8b04a", "#ef6b62")
    SELECT = _mix(PANEL, ACCENT, 0.22)
    FONT, RADIUS, PAD, FAMILY, STAGE = int(k["font"]), int(k["radius"]), int(k["density"]), family(str(k["family"])), k["stage"]


def _across(*stops) -> str:
    n = len(stops) - 1
    return "qlineargradient(x1:0, y1:0, x2:1, y2:0, " + ", ".join(f"stop:{i / n:.2f} {c}" for i, c in enumerate(stops)) + ")"


def _down(a: str, b: str) -> str:
    return f"qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {a}, stop:1 {b})"


def _qss() -> str:
    return f"""
* {{ font-family: '{FAMILY}'; font-size: {FONT}px; color: {TEXT}; }}
QMainWindow, QDialog, #root {{ background: {BG}; }}
#panel, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {PANEL}; border: none; }}
#bar {{ background: transparent; }}
#viewbar {{ background: {PANEL}; border-bottom: 1px solid {LINE}; }}
#foot {{ background: {PANEL}; border-top: 1px solid {LINE}; }}
#nav {{ background: {_down(PANEL, BG)}; border: none; border-right: 1px solid {LINE}; outline: 0; padding: 8px 0; font-weight: 600; }}
#nav::item {{ height: {26 + 2 * PAD}px; padding-left: 14px; border: none; color: {MUTED}; }}
#nav::item:hover {{ background: {RAISED}; color: {TEXT}; }}
#nav2 {{ background: {BG}; border: none; border-right: 1px solid {LINE}; outline: 0; padding: 4px 6px 8px 6px; }}
#nav2::item {{ height: {14 + 2 * PAD}px; padding-left: 8px; border-radius: {RADIUS}px; color: {FAINT}; font-size: {FONT - 1}px; }}
#nav2::item:hover, #nav2::item:selected {{ background: {RAISED}; color: {TEXT}; }}
#navhead {{ background: {BG}; border-right: 1px solid {LINE}; color: {FAINT}; font-size: {FONT - 2}px; padding: 6px 14px 0 14px; }}
#side {{ background: {BG}; }}
#nav::item:selected {{ background: {_across(ACCENT, _mix(ACCENT, PANEL, 0.75))}; color: {ON_ACCENT if ON_ACCENT == "#ffffff" else TEXT}; }}
QLabel#title {{ font-size: {FONT + 4}px; font-weight: 700; }}
QLabel#brand {{ font-size: {FONT + 3}px; font-weight: 800; font-style: regular; }}
QLabel#big {{ font-size: {FONT + 13}px; font-weight: 800; font-style: regular; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#head {{ font-weight: 600; }}
QPushButton {{ background: {_down(_mix(RAISED, "#ffffff", 0.05), RAISED)}; border: 1px solid {LINE}; border-radius: {RADIUS}px; padding: {PAD}px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; background: {_mix(RAISED, ACCENT, 0.18)}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:disabled {{ color: {FAINT}; border-color: {RAISED}; }}
QPushButton:focus {{ border-color: {BLUE}; }}
QPushButton#primary {{ background: {_down(ACCENT_HOVER, _mix(ACCENT, "#000000", 0.12))}; border-color: {ACCENT_HOVER}; color: {ON_ACCENT}; font-weight: 700; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: {ACCENT_DIM}; border-color: {ACCENT_DIM}; color: {MUTED}; }}
QPushButton#flat {{ background: transparent; border: 1px solid transparent; padding: {PAD}px 10px; }}
QPushButton#flat:hover {{ background: {RAISED}; }}
QPushButton#flat:checked {{ background: {RAISED}; border-color: {LINE}; }}
QPushButton#flat:focus {{ border-color: {BLUE}; }}
QPushButton#section {{ background: {_across(_mix(PANEL, ACCENT, 0.16), PANEL)}; border: none; border-left: 3px solid {ACCENT}; border-top: 1px solid {BG}; border-radius: 0; text-align: left; font-weight: 700; padding: 10px 14px; }}
QPushButton#section:hover {{ background: {RAISED}; }}
QLineEdit, QComboBox, QSpinBox, QPlainTextEdit {{ background: {BG}; border: 1px solid {LINE}; border-radius: {RADIUS}px; padding: {PAD - 1}px 8px; selection-background-color: {BLUE}; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {BLUE}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {LINE}; selection-background-color: {SELECT}; outline: 0; }}
QListWidget, QListView, QTreeWidget {{ background: {PANEL}; border: none; outline: 0; }}
QListWidget::item, QTreeWidget::item {{ padding: 5px 6px; border-radius: 4px; }}
QListWidget::item:hover, QTreeWidget::item:hover {{ background: {RAISED}; }}
QListWidget::item:selected, QTreeWidget::item:selected {{ background: {SELECT}; color: {TEXT}; }}
QTreeWidget::branch {{ background: {PANEL}; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {LINE}; padding: 5px; }}
QCheckBox {{ spacing: 8px; }}
QProgressBar {{ background: {BG}; border: none; border-radius: 3px; height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {EDGE}; border-radius: 4px; min-height: 30px; margin: 1px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {EDGE}; border-radius: 4px; min-width: 30px; margin: 1px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; width: 0; height: 0; }}
QSplitter::handle {{ background: {LINE}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
QMenu {{ background: {RAISED}; border: 1px solid {LINE}; padding: 4px; }}
QMenu::item {{ padding: 5px 18px; border-radius: 4px; }}
QMenu::item:selected {{ background: {SELECT}; }}
QPushButton#slot {{ background: {BG}; border: 1px solid {LINE}; border-radius: {RADIUS}px; padding: 5px 6px; text-align: left; font-size: {FONT - 1}px; }}
QPushButton#slot:hover {{ border-color: {EDGE}; }}
QPushButton#slot:checked {{ border-color: {ACCENT}; background: {_across(_mix(PANEL, ACCENT, 0.45), _mix(PANEL, ACCENT, 0.12))}; }}
QPushButton#swatch {{ padding: 0; border-radius: 4px; border: 1px solid {LINE}; }}
QSlider::groove:horizontal {{ background: {BG}; height: 4px; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }}
QSlider::handle:horizontal:hover {{ background: {ACCENT}; }}
QSlider:disabled {{ color: {FAINT}; }}
QSlider::sub-page:horizontal:disabled {{ background: {LINE}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 12px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QTabWidget::pane {{ border: none; border-top: 1px solid {LINE}; }}
"""


_ICONS = {
    "game": "M3 12l9-8 9 8M6 10v10h12V10M10 20v-6h4v6", "maps": "M3 6l6-2 6 2 6-2v14l-6 2-6-2-6 2zM9 4v14M15 6v14",
    "mesh": "M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5", "texture": "M4 4h16v16H4zM4 15l4-4 4 4 3-3 5 5M15.5 8.5h.01",
    "material": "M12 3a9 9 0 100 18 9 9 0 000-18zM12 3c-4 4-4 14 0 18M4 9c5 3 11 3 16 0", "env": "M12 8a4 4 0 100 8 4 4 0 000-8zM12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2",
    "history": "M4 12a8 8 0 108-8 8 8 0 00-6 3L4 9M4 4v5h5M12 8v5l3 2", "scan": "M11 4a7 7 0 100 14 7 7 0 000-14zM16 16l5 5", "extract": "M12 3v11M7 9l5 5 5-5M4 17v4h16v-4",
    "export": "M12 15V4M7 9l5-5 5 5M4 17v4h16v-4", "settings": "M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4", "folder": "M3 6h6l2 2h10v11H3z", "close": "M6 6l12 12M18 6L6 18",
    "car": "M3 13l2-5q.6-1.5 2-1.5h10q1.4 0 2 1.5l2 5v5h-3v-2H6v2H3zM3 13h18M7 16h.01M17 16h.01", "boost": "M13 3s5 4 5 10a6 6 0 11-12 0c0-3 2-4 2-7 2 1 3 3 3 4 1-2 2-4 2-7z",
    "burst": "M12 3v5M12 16v5M3 12h5M16 12h5M5.6 5.6l3.5 3.5M14.9 14.9l3.5 3.5M18.4 5.6l-3.5 3.5M9.1 14.9l-3.5 3.5", "power": "M13 3L5 14h6l-1 7 8-11h-6z",
    "play": "M7 5l12 7-12 7z", "pause": "M8 5v14M16 5v14", "save": "M5 4h11l3 3v13H5zM8 4v5h7V4M8 20v-6h8v6", "dice": "M4 4h16v16H4zM8.5 8.5h.01M15.5 15.5h.01M12 12h.01M15.5 8.5h.01M8.5 15.5h.01",
    "compare": "M4 5h16v14H4zM12 5v14", "ball": "M12 3a9 9 0 100 18 9 9 0 000-18zM12 8l4 3-1.5 4.5h-5L8 11zM12 3v5M16 11l4.6-1.5M14.5 15.5l3 4M9.5 15.5l-3 4M8 11L3.4 9.5", "frame": "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
}


def _asset(name: str, body: str) -> str:
    """Style sheets can only show images from files."""
    d = os.path.join(paths.CACHE_DIR, "ui")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{name}_{zlib.crc32(body.encode()):08x}.svg")      # Qt caches pictures by file name
    with open(p, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')
    return p.replace("\\", "/")


def sheet() -> str:
    box = f'<rect x="1.5" y="1.5" width="13" height="13" rx="3" fill="{{}}" stroke="{{}}"/>'
    off, on = _asset("off", box.format(BG, EDGE)), _asset("on", box.format(ACCENT, ACCENT) + f'<path d="M4.5 8.2l2.4 2.4 4.6-5" stroke="{ON_ACCENT}" stroke-width="1.8"/>')
    dim = _asset("dim", box.format(PANEL, LINE))
    arrow = _asset("arrow", f'<path d="M4.5 6.5L8 10l3.5-3.5" stroke="{MUTED}" stroke-width="1.6"/>')
    shut = _asset("shut", f'<path d="M6.5 4.5L10 8l-3.5 3.5" stroke="{MUTED}" stroke-width="1.6"/>')
    return _qss() + f"""
QTreeWidget::branch:has-children:closed {{ image: url({shut}); }}
QTreeWidget::branch:has-children:open {{ image: url({arrow}); }}
QCheckBox::indicator {{ width: 16px; height: 16px; image: url({off}); }}
QCheckBox::indicator:checked {{ image: url({on}); }}
QCheckBox::indicator:disabled {{ image: url({dim}); }}
QCheckBox:disabled {{ color: {FAINT}; }}
QCheckBox:focus {{ color: {ACCENT}; }}
QComboBox::down-arrow {{ image: url({arrow}); width: 14px; height: 14px; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
"""


def pixmap(name: str, color: str = "", size: int = 18, scale: float = 2.0) -> QPixmap:
    color = color or TEXT
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="{_ICONS[name]}"/></svg>'
    p = QPixmap(round(size * scale), round(size * scale))
    p.fill(Qt.GlobalColor.transparent)
    q = QPainter(p)
    QSvgRenderer(QByteArray(svg.encode())).render(q, QRectF(p.rect()))
    q.end()
    p.setDevicePixelRatio(scale)
    return p


def icon(name: str, color: str = "") -> QIcon:
    i = QIcon(pixmap(name, color))
    i.addPixmap(pixmap(name, FAINT), QIcon.Mode.Disabled)
    return i


theme()
