"""Tests for the self-contained SVG plotter."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from clinical_bland_altman import bland_altman, render_bland_altman_svg
from clinical_bland_altman.plotting import _nice_ticks


def render(pairs, **kwargs) -> str:
    a, b = pairs
    result = bland_altman(a, b)
    return render_bland_altman_svg(
        result.means,
        result.differences,
        bias=result.bias,
        loa_lower=result.loa_lower,
        loa_upper=result.loa_upper,
        **kwargs,
    )


def test_output_is_svg_document(pairs):
    svg = render(pairs)
    assert svg.startswith("<svg")
    assert svg.endswith("</svg>")


def test_output_is_parseable_xml(pairs):
    root = ET.fromstring(render(pairs))
    assert root.tag.endswith("svg")


def test_declares_namespace(pairs):
    assert 'xmlns="http://www.w3.org/2000/svg"' in render(pairs)


@pytest.mark.parametrize("key", ["width", "height", "viewBox"])
def test_has_canvas_attributes(pairs, key: str):
    assert f"{key}=" in render(pairs)


def test_default_dimensions(pairs):
    svg = render(pairs)
    assert 'width="720"' in svg
    assert 'height="480"' in svg


def test_custom_dimensions(pairs):
    svg = render(pairs, width=1000, height=600)
    assert 'width="1000"' in svg
    assert 'height="600"' in svg


def test_one_circle_per_subject_plus_legend(pairs, demo):
    svg = render(pairs)
    # 60 points plus the legend marker.
    assert svg.count("<circle") == demo.method_a.size + 1


def test_no_legend_removes_marker(pairs, demo):
    svg = render(pairs, show_legend=False)
    assert svg.count("<circle") == demo.method_a.size


def test_title_is_rendered(pairs):
    assert "Agreement study" in render(pairs, title="Agreement study")


def test_title_is_escaped():
    svg = render_bland_altman_svg(
        [1.0, 2.0, 3.0],
        [0.1, 0.2, 0.3],
        bias=0.2,
        title="A < B & C",
    )
    assert "&lt;" in svg
    assert "&amp;" in svg
    assert "A < B" not in svg


def test_axis_labels(pairs):
    svg = render(pairs, x_label="Average", y_label="Delta")
    assert "Average" in svg
    assert "Delta" in svg


def test_lOA_lines_are_dashed(pairs):
    svg = render(pairs)
    assert "stroke-dasharray" in svg


def test_lower_loa_pixel_position(pairs):
    a, b = pairs
    result = bland_altman(a, b)
    svg = render_bland_altman_svg(
        result.means,
        result.differences,
        bias=result.bias,
        loa_lower=result.loa_lower,
        loa_upper=result.loa_upper,
    )
    root = ET.fromstring(svg)
    lines = [el for el in root if el.tag.endswith("line")]
    dashed = [el for el in lines if el.get("stroke-dasharray") == "7 5"]
    # Two limits of agreement plus the legend sample line.
    assert len(dashed) == 3


def test_trend_line_present(pairs):
    svg = render(pairs, trend=(0.5, 0.1))
    assert "2 3" in svg


def test_no_trend_line_by_default(pairs):
    svg = render(pairs)
    assert "2 3" not in svg


def test_empty_data_raises():
    with pytest.raises(ValueError):
        render_bland_altman_svg([], [])


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        render_bland_altman_svg([1.0, 2.0], [1.0])


def test_constant_data_is_supported():
    svg = render_bland_altman_svg([5.0, 5.0, 5.0], [0.0, 0.0, 0.0], bias=0.0, show_legend=False)
    assert svg.startswith("<svg")
    assert svg.count("<circle") == 3


def test_deterministic(pairs):
    assert render(pairs) == render(pairs)


def test_no_nan_in_output(pairs):
    assert "nan" not in render(pairs).lower()


def test_reference_lines_optional():
    svg = render_bland_altman_svg([1.0, 2.0], [0.5, 1.5])
    assert svg.startswith("<svg")


def test_negative_values_supported():
    svg = render_bland_altman_svg([-10.0, -5.0, 0.0], [1.0, -1.0, 0.5], bias=0.0)
    assert "-10" in svg or "-1e+01" in svg


@pytest.mark.parametrize(
    "lo,hi,expected",
    [
        (0.0, 10.0, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
        (0.0, 100.0, [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]),
        (-1.0, 1.0, [-1.0, -0.5, 0.0, 0.5, 1.0]),
    ],
)
def test_nice_ticks(lo: float, hi: float, expected: list[float]):
    assert _nice_ticks(lo, hi) == pytest.approx(expected)


def test_nice_ticks_degenerate_range():
    assert _nice_ticks(5.0, 5.0) == [5.0]


def test_svg_contains_background(pairs):
    assert "#ffffff" in render(pairs)


def test_svg_contains_grid(pairs):
    assert "#e2e8f0" in render(pairs)


def test_point_colour(pairs):
    assert "#2b6cb0" in render(pairs)


def test_lOA_colour(pairs):
    assert "#c53030" in render(pairs)


def test_plot_from_result_arrays(pairs, demo):
    result = bland_altman(*pairs)
    svg = render_bland_altman_svg(
        result.means, result.differences, bias=result.bias, title="n=60"
    )
    assert svg.count("<circle") == demo.method_a.size + 1
