"""Reading paired measurements from delimited text files."""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path
from typing import TextIO

import numpy as np

__all__ = ["read_pairs"]


def _read_text(path: str | Path | TextIO) -> str:
    if hasattr(path, "read"):
        return path.read()  # type: ignore[union-attr]
    if str(path) == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8-sig")


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _looks_numeric(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(_is_number(cell) for cell in cells)


def read_pairs(
    path: str | Path | TextIO,
    *,
    column_a: str | int | None = None,
    column_b: str | int | None = None,
    delimiter: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read two numeric columns from a delimited text file.

    Parameters
    ----------
    path:
        File path, ``"-"`` for standard input, or an open text stream.
    column_a, column_b:
        Column names or zero-based indices.  When omitted, the first two
        numeric columns are used.
    delimiter:
        Field delimiter.  When omitted it is inferred from the first line.

    Returns
    -------
    (method_a, method_b, headers)
    """
    text = _read_text(path)
    if not text.strip():
        raise ValueError("input file is empty")

    if delimiter is None:
        first_line = text.splitlines()[0]
        delimiter = "\t" if ("\t" in first_line and "," not in first_line) else ","

    raw_rows = [
        [cell.strip() for cell in row]
        for row in csv.reader(io.StringIO(text), delimiter=delimiter)
        if row and any(cell.strip() for cell in row)
    ]
    if not raw_rows:
        raise ValueError("input file contains no data rows")

    if _looks_numeric(raw_rows[0]):
        headers = [f"col{index}" for index in range(len(raw_rows[0]))]
        rows = raw_rows
    else:
        headers = raw_rows[0]
        rows = raw_rows[1:]

    if not rows:
        raise ValueError("input file contains a header but no data rows")
    n_columns = len(headers)
    for row in rows:
        n_columns = max(n_columns, len(row))

    def numeric_columns() -> list[int]:
        found: list[int] = []
        for index in range(n_columns):
            values = [row[index] for row in rows if index < len(row) and row[index]]
            if not values:
                continue
            parsed = sum(1 for value in values if _is_number(value))
            # Tolerate occasional non-numeric cells (notes, footers) while
            # still rejecting genuinely textual columns.
            if parsed * 2 >= len(values):
                found.append(index)
        return found

    numeric = numeric_columns()

    def resolve(column: str | int | None, default_index: int | None) -> int:
        if column is None:
            if default_index is None:
                raise ValueError("could not determine a numeric column; pass --col-a/--col-b")
            return default_index
        if isinstance(column, int) and not isinstance(column, bool):
            if not 0 <= column < n_columns:
                raise ValueError(f"column index {column} is out of range")
            return column
        try:
            return headers.index(str(column))
        except ValueError as exc:
            raise ValueError(f"column {column!r} not found in header {headers}") from exc

    default_a = numeric[0] if numeric else None
    default_b = numeric[1] if len(numeric) > 1 else None
    idx_a = resolve(column_a, default_a)
    idx_b = resolve(column_b, default_b)

    values_a: list[float] = []
    values_b: list[float] = []
    for row in rows:
        if idx_a >= len(row) or idx_b >= len(row):
            continue
        raw_a, raw_b = row[idx_a], row[idx_b]
        if not raw_a or not raw_b:
            continue
        try:
            values_a.append(float(raw_a))
            values_b.append(float(raw_b))
        except ValueError:
            continue

    if not values_a:
        raise ValueError("no complete numeric pairs were found")

    return np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float), headers
