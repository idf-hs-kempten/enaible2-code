"""What the operator reads on the result screen, built from the server's answer."""

from __future__ import annotations

from collections.abc import Callable

from enaible2_core.station.api import CountLine, ShotResult

# class_id → (part_number, description) from the local catalog (fallback for empty fields).
LocalName = Callable[[int], "tuple[str, str] | None"]


def _name(line: CountLine, local: LocalName | None) -> tuple[str, str]:
    part_number, desc = line.part_number, line.description
    if (not part_number or not desc) and local is not None:
        found = local(line.class_id)
        if found:
            part_number = part_number or found[0]
            desc = desc or found[1]
    return part_number or f"Class {line.class_id}", desc


def part_label(part_number: str, description: str) -> str:
    """``part_number`` is the full display text (e.g. ``100-001``); nothing is prefixed."""
    return f"{part_number} {description}".strip()


def result_lines(result: ShotResult, local: LocalName | None = None) -> list[dict[str, str]]:
    """``[{kind: missing|extra|foreign|info, text}]``, e.g. "missing: 1× 100-001 M3x6 cylinder head screw"."""
    lines: list[dict[str, str]] = []
    for line in result.count_lines:
        missing = line.missing or max(0, line.expected - line.actual)
        extra = line.extra or max(0, line.actual - line.expected)
        part_number, desc = _name(line, local)
        if missing > 0:
            lines.append({"kind": "missing", "text": f"missing: {missing}× {part_label(part_number, desc)}"})
        if extra > 0:
            lines.append({"kind": "extra", "text": f"extra: {extra}× {part_label(part_number, desc)}"})
    if result.foreign > 0:
        n = result.foreign
        lines.append({"kind": "foreign", "text": f"{n} unknown part" if n == 1 else f"{n} unknown parts"})
    if result.decision == "reject" and not lines:
        lines.append({"kind": "info", "text": "Content not clearly recognized – please check the bag"})
    return lines


def count_rows(result: ShotResult, local: LocalName | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in result.count_lines:
        part_number, desc = _name(line, local)
        rows.append(
            {
                "part_number": part_number,
                "description": desc,
                "expected": line.expected,
                "actual": line.actual,
                "match": line.expected == line.actual and not line.missing and not line.extra,
            }
        )
    return rows
