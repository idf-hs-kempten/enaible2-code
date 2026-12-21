"""Input rules for catalog fields.

Free text collapses whitespace runs to one space and is trimmed; article numbers keep
digits only.
"""

from __future__ import annotations

import re

PART_NUMBER_MAX_LENGTH = 24
"""Longest part number; still fits the count tiles on the home page in two lines."""

P_NUMBER_MAX = 2**31 - 1
"""P numbers must round-trip through Qt's signed integer properties."""


def parse_p_number(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and not re.fullmatch(r"[0-9]{1,10}", value):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    if not isinstance(value, int | str | float):
        return None
    number = int(value)
    return number if 0 < number <= P_NUMBER_MAX else None


_WHITESPACE = re.compile(r"\s+")
_ARTICLE_NUMBER = re.compile(r"[1-9][0-9]{0,7}")


def clean_text(value: str) -> str:
    """``"  M3 \\t washer\\n"`` → ``"M3 washer"``."""
    return _WHITESPACE.sub(" ", str(value or "")).strip()


def part_number_key(part_number: str) -> str:
    """Comparison form for uniqueness: ``"abc  1"`` and ``"ABC 1"`` are the same."""
    return clean_text(part_number).casefold()


def valid_part_number(part_number: str) -> bool:
    """Already cleaned part number: not empty, at most ``PART_NUMBER_MAX_LENGTH`` characters."""
    return 0 < len(part_number) <= PART_NUMBER_MAX_LENGTH and part_number == clean_text(part_number)


def clean_article_number(value: str) -> str:
    return _WHITESPACE.sub("", str(value or ""))


def valid_article_number(value: str) -> bool:
    """Already cleaned article number: digits, no leading zero, 1 to 8 digits."""
    return _ARTICLE_NUMBER.fullmatch(value) is not None
