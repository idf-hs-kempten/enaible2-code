"""Register the bundled UI fonts before creating any QML components."""

from pathlib import Path

from PySide6.QtGui import QFontDatabase

FONT_DIR = Path(__file__).parent / "ui" / "assets" / "fonts"


def register_fonts() -> None:
    """Load the required faces, failing explicitly if an asset is missing or invalid."""
    for directory, family in (("Inter", "Inter"), ("JetBrainsMono", "JetBrains Mono")):
        for weight in ("Regular", "SemiBold", "Bold"):
            path = FONT_DIR / directory / f"{directory}-{weight}.ttf"
            font_id = QFontDatabase.addApplicationFont(str(path))
            if font_id == -1 or family not in QFontDatabase.applicationFontFamilies(font_id):
                raise RuntimeError(f"Failed to load bundled font {family}: {path}")
