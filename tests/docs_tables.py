"""Reads the tables of docs/delivery.md, so that the tests compare the page with the code."""

import pathlib
import re

DELIVERY = pathlib.Path(__file__).parent.parent / "docs" / "delivery.md"


def table(heading: str) -> list[list[str]]:
    """The rows of the first table under ``## heading``, as cells without backticks (the header row is left out)."""
    _, found, rest = DELIVERY.read_text(encoding="utf-8").partition(f"\n## {heading}\n")
    assert found, f"docs/delivery.md has no section {heading!r}"
    lines = rest.split("\n## ")[0].splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("|"))
    rows = []
    for line in lines[first + 2:]:  # after the header and the line under it
        if not line.startswith("|"):
            break
        rows.append([cell.strip().strip("`") for cell in line.strip("|").split("|")])
    return rows


def port_form(heading: str) -> tuple[list[str], dict[int, str]]:
    """The types of a port's values in order, and the letter of the batch (N, R, G) of those that are not one row."""
    rows = table(heading)
    assert [row[0] for row in rows] == [str(i) for i in range(len(rows))]
    return [row[1] for row in rows], {i: row[2] for i, row in enumerate(rows) if row[2] != "1"}


def message_bytes(port: str, **batch: int) -> int:
    """The size the page gives for one message of ``port``: ``76 + 4 R + 52 N`` with the lengths of the batches."""
    formula = dict(table("Message size"))[port]
    return sum(int(n) * (batch[letter] if letter else 1) for n, letter in re.findall(r"(\d+)(?: ([A-Z]))?", formula))
