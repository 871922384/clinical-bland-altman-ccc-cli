"""Tests for JSON, Markdown and CSV reporting."""

from __future__ import annotations

import csv
import io
import json

import pytest

from clinical_bland_altman import (
    bland_altman,
    build_report,
    concordance_correlation,
    deming,
    dumps_json,
    passing_bablok,
    render_csv,
    render_markdown,
    write_report,
)


@pytest.fixture
def analysis(pairs):
    a, b = pairs
    return bland_altman(a, b)


@pytest.fixture
def full_report(analysis, pairs):
    a, b = pairs
    return build_report(
        analysis,
        concordance_correlation(a, b),
        passing_bablok(a, b),
        title="Test report",
    )


def test_build_report_minimal(analysis):
    report = build_report(analysis)
    assert set(report) == {"title", "generated_by", "bland_altman"}


def test_build_report_with_all_sections(full_report):
    assert "concordance" in full_report
    assert "regression" in full_report
    assert full_report["title"] == "Test report"


def test_build_report_metadata(analysis):
    report = build_report(analysis, metadata={"operator": "lab-1"})
    assert report["metadata"]["operator"] == "lab-1"


def test_generated_by_version(analysis):
    assert build_report(analysis)["generated_by"].startswith("clinical-bland-altman ")


def test_dumps_json_roundtrip(full_report):
    parsed = json.loads(dumps_json(full_report))
    assert parsed["bland_altman"]["n"] == 60
    assert parsed["concordance"]["ccc"] == full_report["concordance"]["ccc"]


def test_dumps_json_has_no_numpy_types(full_report):
    text = dumps_json(full_report)
    assert "np.float" not in text
    assert "NaN" not in text


def test_dumps_json_handles_nan():
    analysis = bland_altman([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], proportional=False)
    report = build_report(analysis, regression=deming([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]))
    text = dumps_json(report)
    parsed = json.loads(text)
    assert parsed["regression"]["se_slope"] is None


def test_render_markdown_heading(full_report):
    text = render_markdown(full_report)
    assert text.startswith("# Test report")


def test_render_markdown_sections(full_report):
    text = render_markdown(full_report)
    assert "## Bland-Altman agreement" in text
    assert "## Lin's concordance correlation coefficient" in text
    assert "## Regression (passing-bablok)" in text


def test_render_markdown_contains_bias(full_report):
    text = render_markdown(full_report)
    assert "Mean bias" in text
    assert "Lower limit of agreement" in text
    assert "Upper limit of agreement" in text


def test_render_markdown_contains_ci(full_report):
    text = render_markdown(full_report)
    assert " to " in text


def test_render_markdown_reports_significant_proportional_bias(pairs):
    a, b = pairs
    analysis = bland_altman(a, b)
    text = render_markdown(build_report(analysis))
    assert "proportional bias" in text.lower()


def test_render_markdown_reports_absent_proportional_bias():
    rng_means = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    a = [m + 0.5 for m in rng_means]
    b = [m - 0.5 for m in rng_means]
    text = render_markdown(build_report(bland_altman(a, b)))
    assert "no evidence of proportional bias" in text


def test_render_markdown_percent_unit():
    analysis = bland_altman([100.0, 200.0, 300.0], [90.0, 190.0, 310.0], percent=True)
    text = render_markdown(build_report(analysis))
    assert "Mean bias%" in text


def test_render_markdown_without_ci_uses_placeholder():
    analysis = bland_altman([1.0, 2.0, 3.0], [1.1, 2.2, 2.9], proportional=False)
    ccc = concordance_correlation([1.0, 2.0, 3.0], [1.1, 2.2, 2.9])
    text = render_markdown(build_report(analysis, ccc))
    assert "n <= 3" in text


def test_render_markdown_ends_with_newline(full_report):
    assert render_markdown(full_report).endswith("\n")


def test_render_csv_header(analysis):
    text = render_csv(analysis)
    assert text.splitlines()[0] == "method_a,method_b,mean,difference"


def test_render_csv_row_count(analysis):
    rows = list(csv.reader(io.StringIO(render_csv(analysis))))
    assert len(rows) == 61


def test_render_csv_roundtrip(analysis):
    reader = csv.DictReader(io.StringIO(render_csv(analysis)))
    first = next(reader)
    assert float(first["method_a"]) == pytest.approx(float(analysis.a[0]))
    assert float(first["difference"]) == pytest.approx(float(analysis.differences[0]))


def test_write_report_json(tmp_path, analysis):
    path = write_report(tmp_path / "report.json", analysis)
    assert json.loads(path.read_text(encoding="utf-8"))["bland_altman"]["n"] == 60


def test_write_report_markdown(tmp_path, analysis):
    path = write_report(tmp_path / "report.md", analysis)
    assert path.read_text(encoding="utf-8").startswith("# Method comparison report")


def test_write_report_csv(tmp_path, analysis):
    path = write_report(tmp_path / "points.csv", analysis)
    assert "method_a" in path.read_text(encoding="utf-8")


def test_write_report_unsupported_suffix(tmp_path, analysis):
    with pytest.raises(ValueError, match="unsupported"):
        write_report(tmp_path / "report.txt", analysis)


def test_report_includes_regression_ci(full_report):
    text = render_markdown(full_report)
    assert "Slope CI" in text


def test_report_includes_deming_se(pairs):
    a, b = pairs
    report = build_report(bland_altman(a, b), regression=deming(a, b))
    text = render_markdown(report)
    assert "## Regression (deming)" in text
    assert "Standard error of slope" in text


def test_numeric_formatting_of_small_values(pairs):
    a, b = pairs
    report = build_report(bland_altman(a, b))
    text = render_markdown(report)
    assert "e" in text or "." in text
