"""Locate the upstream SAM3 source and put it on `sys.path`.

The location is `ENAIBLE2_SAM3_SRC` or `third_party/sam3` (fetched by `scripts/fetch_sam3.sh`).
It is not installed because it pins `numpy<2`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_VAR = "ENAIBLE2_SAM3_SRC"
PINNED_COMMIT = "bfbed072a07a6a52c8d5fdc75a7a186251a835b1"

_HERE = Path(__file__).resolve()
_DEFAULT_CANDIDATES = (
    _HERE.parents[3] / "third_party" / "sam3",  # editable install / source checkout
    Path.cwd() / "third_party" / "sam3",
)


def source_dir() -> Path:
    """The SAM3 checkout to use. Raises if none is found."""
    configured = os.environ.get(ENV_VAR)
    candidates = (Path(configured),) if configured else _DEFAULT_CANDIDATES
    for candidate in candidates:
        if (candidate / "sam3" / "__init__.py").is_file():
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise ModuleNotFoundError(
        f"SAM3 source not found (tried {tried}). Run scripts/fetch_sam3.sh "
        f"or set {ENV_VAR} to a checkout of facebookresearch/sam3."
    )


def ensure_importable() -> Path:
    """Put the SAM3 checkout on `sys.path` and return its location."""
    root = source_dir()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def bpe_vocab_path() -> Path:
    """The BPE vocabulary shipped with the SAM3 checkout."""
    return source_dir() / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
