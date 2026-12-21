"""Model bundles and the registry that activates them and keeps earlier ones for rollback.

The GUI also imports the manifest on Windows. Load the Unix-only build and registry
helpers on demand so importing the shared data models does not require ``fcntl``.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from enaible2_core.bundle.manifest import (
    BundleInfo,
    ClassEntry,
    ClassTable,
    Manifest,
    Sam3Ref,
    SuperclassPoint,
    bundle_id_for,
)

if TYPE_CHECKING:
    from enaible2_core.bundle.build import build_bundle, core_version
    from enaible2_core.bundle.registry import Bundle, BundleError, Registry


def __getattr__(name: str) -> Any:
    if name in {"build_bundle", "core_version"}:
        module = import_module(".build", __name__)
    elif name in {"Bundle", "BundleError", "Registry"}:
        module = import_module(".registry", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "Bundle",
    "BundleError",
    "BundleInfo",
    "ClassEntry",
    "ClassTable",
    "Manifest",
    "Registry",
    "Sam3Ref",
    "SuperclassPoint",
    "build_bundle",
    "bundle_id_for",
    "core_version",
]
