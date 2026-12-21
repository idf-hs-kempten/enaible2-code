"""SAM3 detection stage. Needs the `sam3` extra and the upstream source (see `source`).

`defaults` needs no torch. The detector loads on first access, so the training service,
which has no torch, can read the defaults through this package.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from enaible2_core.sam3.defaults import DEFAULT_CATEGORIES, DEFAULT_OPERATING_POINT

if TYPE_CHECKING:
    from enaible2_core.sam3.detector import Detection, Sam3Detector
    from enaible2_core.sam3.numerics import isolated

__all__ = [
    "DEFAULT_CATEGORIES",
    "DEFAULT_OPERATING_POINT",
    "Detection",
    "Sam3Detector",
    "isolated",
]


def __getattr__(name: str) -> Any:
    if name in {"Detection", "Sam3Detector"}:
        module = import_module(".detector", __name__)
    elif name == "isolated":
        module = import_module(".numerics", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value
