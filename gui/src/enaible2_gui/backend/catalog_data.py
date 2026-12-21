"""Load the initial parts catalog and bags from JSON (parts_master.json,
packages_bom.json). Read only when a new, empty catalog is created.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .models import Bag, BagPart, Part
from .text import clean_article_number, clean_text, part_number_key, valid_article_number

# Package data, so the default works from an installed wheel as well as from the tree.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class PartRow(BaseModel):
    class_number: int = Field(ge=0, strict=True)
    part_number: str = Field(min_length=1)
    description: str = ""


class ComponentRow(BaseModel):
    class_number: int = Field(ge=0, strict=True)
    quantity: int = Field(gt=0, strict=True)
    part_number: str | None = None
    """Optional cross-check: must match the part number of ``class_number`` in the parts file."""


class PackageRow(BaseModel):
    p_number: int = Field(gt=0, strict=True)
    article_number: str = Field(min_length=1)
    description: str = ""
    components: list[ComponentRow]


class PartsDocument(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_version: int
    updated_at: str
    parts: list[PartRow]


class PackagesDocument(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_version: int
    updated_at: str
    packages: list[PackageRow]


def load_catalog(directory: str | Path) -> tuple[list[Part], list[Bag]]:
    """Read and validate both files; raises ``ValueError`` before any database is touched."""
    directory = Path(directory)
    parts_doc = PartsDocument.model_validate(
        json.loads((directory / "parts_master.json").read_text(encoding="utf-8-sig"))
    )
    bags_doc = PackagesDocument.model_validate(
        json.loads((directory / "packages_bom.json").read_text(encoding="utf-8-sig"))
    )
    if parts_doc.schema_version != 1 or bags_doc.schema_version != 1:
        raise ValueError("Unsupported catalog schema_version (expected 1)")
    parts = [
        Part(
            class_number=p.class_number,
            part_number=clean_text(p.part_number),
            description=clean_text(p.description),
            updated=parts_doc.updated_at[:10],
        )
        for p in parts_doc.parts
    ]
    bags = [
        Bag(
            id=clean_article_number(b.article_number),
            p_number=b.p_number,
            description=clean_text(b.description),
            updated=bags_doc.updated_at[:10],
            parts=[BagPart(class_number=c.class_number, qty=c.quantity) for c in b.components],
        )
        for b in bags_doc.packages
    ]
    bad = [b.id for b in bags if not valid_article_number(b.id)]
    if bad:
        raise ValueError(f"Invalid article numbers in package catalog: {bad}")
    if len({p.class_number for p in parts}) != len(parts):
        raise ValueError("Duplicate class numbers in parts catalog")
    if len({part_number_key(p.part_number) for p in parts}) != len(parts):
        raise ValueError("Duplicate part numbers in parts catalog")
    if len({b.id for b in bags}) != len(bags):
        raise ValueError("Duplicate article numbers in package catalog")
    if len({b.p_number for b in bags}) != len(bags):
        raise ValueError("Duplicate P numbers in package catalog")
    numbers = {p.class_number: part_number_key(p.part_number) for p in parts}
    for source_bag, bag in zip(bags_doc.packages, bags, strict=True):
        if len({p.class_number for p in bag.parts}) != len(bag.parts):
            raise ValueError(f"Duplicate components in package {bag.id}")
        for component in source_bag.components:
            class_number = component.class_number
            if class_number not in numbers:
                raise ValueError(f"Package {bag.id} references unknown class {class_number}")
            expected = numbers[class_number]
            if component.part_number is not None and part_number_key(component.part_number) != expected:
                raise ValueError(f"Package {bag.id} has wrong part number for class {class_number}")
    return parts, bags
