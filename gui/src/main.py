"""Entry point of the station UI (``uv run python src/main.py`` / ``just run``)."""

import sys

from enaible2_gui.app import run


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
