"""Tests for the command-line interface."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from clinical_bland_altman.cli import main

SAMPLE = """subject,method_a,method_b
S1,100.0,101.0
S2,110.0,112.0
S3,120.0,119.0
S4,130.0,133.0
S5,140.0,141.0
"""


@pytest.fixture
def sample_file(tmp_path: Path) -> Path:
    path = tmp_path / "sample.csv"
    path.write_text(SAMPLE, encoding="utf-8")
    return path


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "1.0.0" in capsys.readouterr().out


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "Bland-Altman" in capsys.readouterr().out


def test_missing_subcommand_exits_two():
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_analyse_json_default(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--col-a", "method_a", "--col-b", "method_b"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bland_altman"]["n"] == 5
    assert payload["concordance"]["n"] == 5


def test_analyse_reads_default_columns(sample_file, capsys):
    assert main(["analyse", str(sample_file)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bland_altman"]["n"] == 5


def test_analyse_markdown(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--format", "markdown"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("# Method comparison report")
    assert "Bland-Altman agreement" in text


def test_analyse_csv(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--format", "csv"]) == 0
    rows = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows[0] == ["method_a", "method_b", "mean", "difference"]
    assert len(rows) == 6


def test_analyse_svg(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--format", "svg"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("<svg")
    assert text.rstrip().endswith("</svg>")


def test_analyse_svg_dimensions(sample_file, capsys):
    assert main(
        ["analyse", str(sample_file), "--format", "svg", "--width", "600", "--height", "400"]
    ) == 0
    text = capsys.readouterr().out
    assert 'width="600"' in text


def test_analyse_from_stdin(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(SAMPLE))
    assert main(["analyse", "-"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bland_altman"]["n"] == 5


def test_analyse_output_file(sample_file, tmp_path, capsys):
    out = tmp_path / "result.json"
    assert main(["analyse", str(sample_file), "--output", str(out)]) == 0
    assert capsys.readouterr().out == ""
    assert json.loads(out.read_text(encoding="utf-8"))["bland_altman"]["n"] == 5


def test_analyse_percent_flag(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--percent"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bland_altman"]["percent"] is True


def test_analyse_regression_pb_by_default(sample_file, capsys):
    assert main(["analyse", str(sample_file)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["regression"]["method"] == "passing-bablok"


def test_analyse_regression_deming(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--regression", "deming"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["regression"]["method"] == "deming"


def test_analyse_regression_none(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--regression", "none"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "regression" not in payload


def test_analyse_no_ccc(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--no-ccc"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "concordance" not in payload


def test_analyse_no_proportional(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--no-proportional"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bland_altman"]["proportional_bias"] is None


def test_analyse_alpha_changes_ci(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--alpha", "0.1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bland_altman"]["ci_level"] == pytest.approx(0.9)


def test_analyse_column_indices(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--col-a", "1", "--col-b", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bland_altman"]["n"] == 5


def test_analyse_alias(sample_file, capsys):
    assert main(["analyze", str(sample_file)]) == 0
    assert json.loads(capsys.readouterr().out)["bland_altman"]["n"] == 5


def test_analyse_title(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--title", "Lab 7"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["title"] == "Lab 7"


def test_analyse_missing_file(tmp_path, capsys):
    assert main(["analyse", str(tmp_path / "absent.csv")]) == 1
    assert "error:" in capsys.readouterr().err


def test_analyse_unknown_column(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--col-a", "nope"]) == 1
    assert "error:" in capsys.readouterr().err


def test_analyse_invalid_alpha(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--alpha", "1.5"]) == 1
    assert "alpha" in capsys.readouterr().err


def test_analyse_tab_delimited(tmp_path, capsys):
    path = tmp_path / "data.tsv"
    path.write_text("a\tb\n1\t2\n3\t4\n5\t6\n", encoding="utf-8")
    assert main(["analyse", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["bland_altman"]["n"] == 3


def test_demo_stdout(capsys):
    assert main(["demo"]) == 0
    rows = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows[0] == ["subject_id", "method_a", "method_b"]
    assert len(rows) == 61


def test_demo_n_option(capsys):
    assert main(["demo", "--n", "10"]) == 0
    rows = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert len(rows) == 11


def test_demo_seed_is_reproducible(capsys):
    assert main(["demo", "--n", "5", "--seed", "3"]) == 0
    first = capsys.readouterr().out
    assert main(["demo", "--n", "5", "--seed", "3"]) == 0
    second = capsys.readouterr().out
    assert first == second


def test_demo_different_seed_differs(capsys):
    assert main(["demo", "--n", "5", "--seed", "3"]) == 0
    first = capsys.readouterr().out
    assert main(["demo", "--n", "5", "--seed", "4"]) == 0
    second = capsys.readouterr().out
    assert first != second


def test_demo_output_file(tmp_path, capsys):
    out = tmp_path / "demo.csv"
    assert main(["demo", "--n", "8", "--output", str(out)]) == 0
    assert capsys.readouterr().out == ""
    assert len(out.read_text(encoding="utf-8").splitlines()) == 9


def test_demo_rejects_small_n(capsys):
    assert main(["demo", "--n", "2"]) == 1
    assert "at least 3" in capsys.readouterr().err


def test_module_entry_point(sample_file):
    proc = subprocess.run(
        [sys.executable, "-m", "clinical_bland_altman", "analyse", str(sample_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["bland_altman"]["n"] == 5


def test_console_script_is_installed():
    proc = subprocess.run(
        [sys.executable, "-c", "import clinical_bland_altman.cli as c; print(c.main)"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0


def test_analyse_markdown_has_regression(sample_file, capsys):
    assert main(["analyse", str(sample_file), "--format", "markdown"]) == 0
    assert "## Regression (passing-bablok)" in capsys.readouterr().out


def test_analyse_explicit_delimiter(tmp_path, capsys):
    path = tmp_path / "data.txt"
    path.write_text("a;b\n1;2\n3;4\n5;6\n", encoding="utf-8")
    assert main(["analyse", str(path), "--delimiter", ";"]) == 0
    assert json.loads(capsys.readouterr().out)["bland_altman"]["n"] == 3
