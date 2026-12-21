"""The service does not load the ML pipeline; the image takes it from `train/`."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            found.add(node.module)
    return found


def test_only_the_internal_stages_import_the_pipeline_and_torch() -> None:
    sources = [*(ROOT / "training").rglob("*.py"), *(ROOT / "app").rglob("*.py")]
    assert len(sources) > 20
    offenders = [
        f"{path.relative_to(ROOT)}: {name}"
        for path in sources
        if "internal" not in path.relative_to(ROOT).parts
        for name in _imports(path)
        if name.split(".")[0] in {"enaible2_train", "torch", "cv2"}
    ]
    assert not offenders, offenders


def test_the_image_takes_the_pipeline_from_train() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (ROOT.parent / "compose.yaml").read_text(encoding="utf-8")
    assert "COPY --from=train src" in dockerfile and "COPY --from=train conf" in dockerfile
    assert "train: train" in compose and "core: core" in compose
