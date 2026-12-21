"""Persistence interface of the local parts/bag catalog."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from .models import Bag, Part


class Repository(ABC):
    """Persistence of parts (keyed by class number) and bags (keyed by article number)."""

    @abstractmethod
    def list_parts(self) -> list[Part]: ...

    @abstractmethod
    def get_part(self, class_number: int) -> Part | None: ...

    @abstractmethod
    def upsert_part(self, part: Part, *, capture_session: str | None = None) -> None: ...

    @abstractmethod
    def create_part(self, part: Part, *, capture_session: str | None = None) -> Part:
        """Persist a new part under its (reserved) class number; refuses a class number
        or part number that is already taken."""
        ...

    @abstractmethod
    def reserve_class_number(self, taken: Iterable[int] = ()) -> int:
        """Take the next class number (monotonic, never reused, above every ``taken``)."""
        ...

    @abstractmethod
    def delete_part(self, class_number: int) -> None: ...

    @abstractmethod
    def has_pending_captures(self, endpoint: str) -> bool: ...

    @abstractmethod
    def list_bags(self) -> list[Bag]: ...

    @abstractmethod
    def get_bag(self, bag_id: str) -> Bag | None: ...

    @abstractmethod
    def upsert_bag(self, bag: Bag) -> None: ...

    @abstractmethod
    def delete_bag(self, bag_id: str) -> None: ...
