"""Check that no source file imports, and no installed distribution is, a forbidden package.

`timm` may be installed (the SAM3 checkout needs it) but not imported from `src/`.

    uv run python -m tools.dependency_floor
"""

from __future__ import annotations

import argparse
import ast
import sys
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

FORBIDDEN: dict[str, str] = {
    "timm": "heavy; model zoos belong in the training stack",
    "transformers": "heavy; model zoos belong in the training stack",
    "ultralytics": "AGPL-3.0 and heavy; not needed by the core",
    "scipy": "heavy build on aarch64; the core needs no numerics beyond numpy",
    "sklearn": "pulls scipy",
    "scikit_learn": "pulls scipy",
    "mlflow": "experiment tracking does not belong in the core",
    "hydra": "configuration composition is not needed in the core",
    "omegaconf": "arrives with hydra",
    "cv2": "OpenCV is heavy; torchvision covers what geometry needs",
    "pandas": "not needed below the analysis layer",
}

PERMITTED_AS_DISTRIBUTION: frozenset[str] = frozenset({"timm"})
"""May be installed (the SAM3 checkout needs it) but must not be imported from `src/`."""

PERMITTED_IN: dict[str, str] = {"cv2": "enaible2_core/assets/cutout.py"}
"""The one file that may import a forbidden package. Nothing in the core imports that file."""

# Distribution names differ from import names often enough to be worth spelling out.
FORBIDDEN_DISTRIBUTIONS: dict[str, str] = {
    "opencv-python": FORBIDDEN["cv2"],
    "opencv-python-headless": FORBIDDEN["cv2"],
    "opencv-contrib-python": FORBIDDEN["cv2"],
    "scikit-learn": FORBIDDEN["sklearn"],
    "hydra-core": FORBIDDEN["hydra"],
    **{
        name: reason
        for name, reason in FORBIDDEN.items()
        if name not in {"cv2", "sklearn", "scikit_learn"} | PERMITTED_AS_DISTRIBUTION
    },
}


def imported_modules(path: Path) -> set[tuple[str, int]]:
    """Top-level module names imported by one file, with their line numbers."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[tuple[str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update((alias.name.split(".")[0], node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add((node.module.split(".")[0], node.lineno))
    return found


def scan_imports(source: Path) -> list[str]:
    """Violations in the source tree, as reportable lines."""
    violations = []
    for file in sorted(source.rglob("*.py")):
        for module, line in sorted(imported_modules(file)):
            permitted = PERMITTED_IN.get(module)
            if permitted is not None and file.relative_to(source).as_posix() == permitted:
                continue
            if module in FORBIDDEN:
                relative = file.relative_to(source.parent)
                violations.append(f"{relative}:{line}  imports {module} ({FORBIDDEN[module]})")
    return violations


def installed_violations() -> list[str]:
    """Forbidden distributions present in the current environment."""
    installed = {dist.metadata["Name"].lower() for dist in metadata.distributions()}
    return [
        f"{name} is installed: {reason}"
        for name, reason in sorted(FORBIDDEN_DISTRIBUTIONS.items())
        if name.lower() in installed
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO / "src")
    parser.add_argument(
        "--imports-only",
        action="store_true",
        help="skip the environment check (for runs outside the core environment)",
    )
    args = parser.parse_args(argv)

    violations = scan_imports(args.source)
    if not args.imports_only:
        violations += installed_violations()

    if violations:
        print(f"Dependency floor violated ({len(violations)}):")
        for line in violations:
            print(f"  {line}")
        return 1
    print(
        f"Dependency floor satisfied ({len(FORBIDDEN)} packages checked, "
        f"{len(PERMITTED_AS_DISTRIBUTION)} of them installable but not importable)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
