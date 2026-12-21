from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest

FLOOR = (3, 10)
ROOTS = [Path(__file__).resolve().parents[1] / part for part in ("src", "tools", "tests")]

# Names that exist only from 3.11 on and are easy to reach for by habit.
TOO_NEW = {
    "StrEnum": "3.11: use `class X(str, Enum)`",
    "IntEnum.member": "3.11",
    "tomllib": "3.11: use `tomli` or read the value elsewhere",
    "ExceptionGroup": "3.11",
    "BaseExceptionGroup": "3.11",
    "TaskGroup": "3.11",
    "datetime.UTC": "3.11: use `timezone.utc`",
    "typing.Self": "3.11: use a string annotation of the class",
    "typing.Never": "3.11",
    "typing.assert_never": "3.11",
    "itertools.batched": "3.12",
    "typing.override": "3.12",
}


def _sources() -> list[Path]:
    return sorted(path for root in ROOTS for path in root.rglob("*.py"))


def _code_only(source: str) -> str:
    kept = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in (tokenize.COMMENT, tokenize.STRING):
            kept.append(token.string)
    return " ".join(kept)


@pytest.mark.parametrize("path", _sources(), ids=lambda p: p.name)
def test_parses_under_the_interpreter_floor(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    try:
        ast.parse(source, filename=str(path), feature_version=FLOOR)
    except SyntaxError as error:
        pytest.fail(f"{path} does not parse under Python {FLOOR[0]}.{FLOOR[1]}: {error}")


@pytest.mark.parametrize("path", _sources(), ids=lambda p: p.name)
def test_uses_no_symbol_newer_than_the_floor(path: Path) -> None:
    code = _code_only(path.read_text(encoding="utf-8"))
    for symbol, since in TOO_NEW.items():
        assert not re.search(rf"\b{re.escape(symbol)}\b", code), (
            f"{path} uses {symbol}, which is {since}"
        )


def test_the_floor_is_the_one_the_package_declares() -> None:
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    declared = re.search(r'requires-python = ">=(\d+)\.(\d+)"', pyproject)
    assert declared is not None
    assert (int(declared.group(1)), int(declared.group(2))) == FLOOR
