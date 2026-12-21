"""Shared by enaible2-export and enaible2-config; installed next to them.

Standard library only, so the tools also run when the GUI environment is broken.
"""

from __future__ import annotations

import re
from pathlib import Path

EXIT_USAGE = 1
DEFAULT_CONFIG = Path.home() / "enaible2" / "config" / "gui.toml"


class Abort(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def say(text: str = "") -> None:
    print(text, flush=True)


def server_url(explicit: str | None, config: Path) -> str:
    """``--url``, else ``[server] url`` from gui.toml (as the GUI does)."""
    if explicit:
        return explicit.rstrip("/")
    try:
        text = config.read_text(encoding="utf-8")
    except OSError as error:
        raise Abort(EXIT_USAGE, f"{config} not readable ({error}); pass --url") from error
    url = None
    try:
        import tomli  # present in the GUI venv

        url = tomli.loads(text).get("server", {}).get("url")
    except ImportError:
        section = re.search(r"^\[server\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
        found = section and re.search(r'^\s*url\s*=\s*"([^"]+)"', section.group(1), re.M)
        url = found.group(1) if found else None
    except ValueError as error:
        raise Abort(EXIT_USAGE, f"{config}: {error}") from error
    if not url:
        raise Abort(EXIT_USAGE, f"{config}: [server] url missing; pass --url")
    return str(url).rstrip("/")
