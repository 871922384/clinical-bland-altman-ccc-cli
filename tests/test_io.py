"""Tests for reading paired measurements from text files."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from clinical_bland_altman.io import read_pairs

BASIC = """subject,method_a,method_b
S1,100.0,101.0
S2,110.0,112.0
S3,120.0,119.0
"""


def write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_reads_named_columns(tmp_path: Path):
    a, b, headers = read_pairs(write(tmp_path, "data.csv", BASIC), column_a="method_a", column_b="method_b")
    assert headers == ["subject", "method_a", "method_b"]
    assert list(a) == [100.0, 110.0, 120.0]
    assert list(b) == [101.0, 112.0, 119.0]


def test_reads_default_numeric_columns(tmp_path: Path):
    a, b, _ = read_pairs(write(tmp_path, "data.csv", BASIC))
    assert list(a) == [100.0, 110.0, 120.0]
    assert list(b) == [101.0, 112.0, 119.0]


def test_reads_columns_by_index(tmp_path: Path):
    a, b, _ = read_pairs(
        write(tmp_path, "data.csv", BASIC), column_a=1, column_b=2
    )
    assert list(a) == [100.0, 110.0, 120.0]
    assert list(b) == [101.0, 112.0, 119.0]


def test_reads_columns_in_swapped_order(tmp_path: Path):
    a, b, _ = read_pairs(
        write(tmp_path, "data.csv", BASIC), column_a=2, column_b=1
    )
    assert list(a) == [101.0, 112.0, 119.0]
    assert list(b) == [100.0, 110.0, 120.0]


def test_detects_tab_delimiter(tmp_path: Path):
    content = "a\tb\n1\t2\n3\t4\n"
    a, b, _ = read_pairs(write(tmp_path, "data.tsv", content))
    assert list(a) == [1.0, 3.0]
    assert list(b) == [2.0, 4.0]


def test_explicit_delimiter(tmp_path: Path):
    content = "a;b\n1;2\n3;4\n"
    a, b, _ = read_pairs(write(tmp_path, "data.txt", content), delimiter=";")
    assert list(a) == [1.0, 3.0]


def test_headerless_numeric_file(tmp_path: Path):
    content = "1,2\n3,4\n5,6\n"
    a, b, headers = read_pairs(write(tmp_path, "data.csv", content))
    assert headers == ["col0", "col1"]
    assert list(a) == [1.0, 3.0, 5.0]
    assert list(b) == [2.0, 4.0, 6.0]


def test_reads_from_stream():
    stream = io.StringIO(BASIC)
    a, _, _ = read_pairs(stream, column_a="method_a", column_b="method_b")
    assert a.shape == (3,)


def test_skips_blank_lines(tmp_path: Path):
    content = "a,b\n1,2\n\n3,4\n\n"
    a, _, _ = read_pairs(write(tmp_path, "data.csv", content))
    assert list(a) == [1.0, 3.0]


def test_skips_rows_with_missing_cells(tmp_path: Path):
    content = "a,b\n1,2\n3,\n,4\n5,6\n"
    a, b, _ = read_pairs(write(tmp_path, "data.csv", content))
    assert list(a) == [1.0, 5.0]
    assert list(b) == [2.0, 6.0]


def test_skips_non_numeric_rows(tmp_path: Path):
    content = "a,b\n1,2\nnot,a,row\n3,4\n"
    a, _, _ = read_pairs(write(tmp_path, "data.csv", content))
    assert list(a) == [1.0, 3.0]


def test_unknown_column_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="not found"):
        read_pairs(write(tmp_path, "data.csv", BASIC), column_a="missing")


def test_index_out_of_range_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="out of range"):
        read_pairs(write(tmp_path, "data.csv", BASIC), column_a=9)


def test_empty_file_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="empty"):
        read_pairs(write(tmp_path, "data.csv", ""))


def test_header_only_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="no data"):
        read_pairs(write(tmp_path, "data.csv", "a,b\n"))


def test_single_numeric_column_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="numeric column"):
        read_pairs(write(tmp_path, "data.csv", "id,value\nS1,1\nS2,2\n"), column_a="value")


def test_utf8_bom_is_stripped(tmp_path: Path):
    path = tmp_path / "bom.csv"
    path.write_text("\ufeffa,b\n1,2\n3,4\n", encoding="utf-8")
    a, _, headers = read_pairs(path)
    assert headers[0] == "a"
    assert list(a) == [1.0, 3.0]


def test_returns_numpy_arrays(tmp_path: Path):
    a, b, _ = read_pairs(write(tmp_path, "data.csv", BASIC))
    assert isinstance(a, np.ndarray)
    assert a.dtype == float


def test_quoted_values(tmp_path: Path):
    content = '"a","b"\n"1.5","2.5"\n'
    a, b, headers = read_pairs(write(tmp_path, "data.csv", content))
    assert headers == ["a", "b"]
    assert list(a) == [1.5]
    assert list(b) == [2.5]


def test_string_column_indices_from_cli_are_converted():
    # The CLI converts "1" to int 1; read_pairs must honour the integer.
    stream = io.StringIO(BASIC)
    a, _, _ = read_pairs(stream, column_a=1, column_b=2)
    assert a.shape == (3,)


def test_no_complete_pairs_raises(tmp_path: Path):
    content = "a,b\n,\n,\n"
    with pytest.raises(ValueError, match="empty|no data"):
        read_pairs(write(tmp_path, "data.csv", content))
