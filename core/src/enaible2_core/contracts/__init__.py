"""Types that cross a stage boundary. Import from this package, not from its modules."""

from enaible2_core.contracts.bag import (
    BOM,
    BagObservation,
    BOMEntry,
)
from enaible2_core.contracts.enums import (
    BoxTransform,
    CropMode,
    HeadKind,
    MaskTransform,
    Superclass,
)
from enaible2_core.contracts.instances import (
    ClassifiedInstance,
    Crop,
    Image,
    Instance,
    PreprocSpec,
)
from enaible2_core.contracts.shapes import BBox, OrientedBox, RLEMask

__all__ = [
    "BOM",
    "BBox",
    "BOMEntry",
    "BagObservation",
    "BoxTransform",
    "ClassifiedInstance",
    "Crop",
    "CropMode",
    "HeadKind",
    "Image",
    "Instance",
    "MaskTransform",
    "OrientedBox",
    "PreprocSpec",
    "RLEMask",
    "Superclass",
]
