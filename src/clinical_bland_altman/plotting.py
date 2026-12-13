"""A small self-contained SVG renderer for Bland-Altman plots.

No plotting library is required; the output is a plain SVG document that can
be embedded in HTML, a report or a notebook.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence
from xml.sax.saxutils import escape

__all__ = ["SvgPlot", "render_bland_altman_svg"]


@dataclass(frozen=True)
class _Scale:
    lo: float
    hi: float
    pixel_lo: float
    pixel_hi: float

    def map(self, value: float) -> float:
        if self.hi == self.lo:
            return 0.5 * (self.pixel_lo + self.pixel_hi)
        frac = (value - self.lo) / (self.hi - self.lo)
        return self.pixel_lo + frac * (self.pixel_hi - self.pixel_lo)


def _nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, target)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    norm = raw / magnitude
    if norm < 1.5:
        step = magnitude
    elif norm < 3.0:
        step = 2.0 * magnitude
    elif norm < 7.0:
        step = 5.0 * magnitude
    else:
        step = 10.0 * magnitude
    start = math.ceil(lo / step) * step
    ticks: list[float] = []
    value = start
    # A forgiving guard against pathological floating point accumulation.
    while value <= hi + step * 1e-9 and len(ticks) < 50:
        ticks.append(round(value, 12))
        value += step
    return ticks


def _fmt(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1000 or (abs(value) < 0.01 and value != 0):
        return f"{value:.2e}"
    text = f"{value:.4g}"
    return text


class SvgPlot:
    """Minimal SVG document builder."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self._parts: list[str] = []

    def add(self, markup: str) -> None:
        self._parts.append(markup)

    def line(self, x1: float, y1: float, x2: float, y2: float, **attrs: object) -> None:
        extra = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
        self.add(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" {extra}/>'
        )

    def rect(self, x: float, y: float, w: float, h: float, **attrs: object) -> None:
        extra = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" {extra}/>')

    def circle(self, cx: float, cy: float, r: float, **attrs: object) -> None:
        extra = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" {extra}/>')

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        anchor: str = "start",
        size: float = 12,
        fill: str = "#1a202c",
        weight: str = "normal",
        rotate: float | None = None,
    ) -> None:
        transform = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate else ""
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:.1f}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}"{transform}>{escape(content)}</text>'
        )

    def to_svg(self, title: str = "") -> str:
        header = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width:.0f}" '
            f'height="{self.height:.0f}" viewBox="0 0 {self.width:.0f} {self.height:.0f}" '
            'font-family="Helvetica, Arial, sans-serif">'
        )
        if title:
            header += f"<title>{escape(title)}</title>"
        return header + "".join(self._parts) + "</svg>"


def render_bland_altman_svg(
    means: Sequence[float],
    differences: Sequence[float],
    *,
    bias: float | None = None,
    loa_lower: float | None = None,
    loa_upper: float | None = None,
    trend: tuple[float, float] | None = None,
    title: str = "Bland-Altman plot",
    x_label: str = "Mean of methods",
    y_label: str = "Difference",
    width: float = 720.0,
    height: float = 480.0,
    show_legend: bool = True,
) -> str:
    """Render a Bland-Altman scatter plot as an SVG string.

    Parameters
    ----------
    means, differences:
        Coordinates of the plotted points.
    bias, loa_lower, loa_upper:
        Horizontal reference lines.  Omitted when ``None``.
    trend:
        Optional ``(intercept, slope)`` of a proportional-bias line.
    """
    xs = [float(v) for v in means]
    ys = [float(v) for v in differences]
    if len(xs) != len(ys):
        raise ValueError("means and differences must have the same length")
    if not xs:
        raise ValueError("at least one point is required")

    x_lo, x_hi = min(xs), max(xs)
    y_values = list(ys)
    for ref in (bias, loa_lower, loa_upper):
        if ref is not None:
            y_values.append(float(ref))
    y_lo, y_hi = min(y_values), max(y_values)

    x_pad = (x_hi - x_lo) * 0.08 or max(abs(x_lo) * 0.1, 1.0)
    y_pad = (y_hi - y_lo) * 0.12 or max(abs(y_lo) * 0.1, 1.0)
    x_lo -= x_pad
    x_hi += x_pad
    y_lo -= y_pad
    y_hi += y_pad

    left, right, top, bottom = 78.0, width - 28.0, 52.0, height - 62.0
    x_scale = _Scale(x_lo, x_hi, left, right)
    y_scale = _Scale(y_lo, y_hi, bottom, top)

    plot = SvgPlot(width, height)
    plot.rect(0, 0, width, height, fill="#ffffff")
    plot.text(width / 2.0, 28.0, title, anchor="middle", size=17, weight="bold")

    # Grid and axis ticks.
    for tick in _nice_ticks(x_lo, x_hi):
        px = x_scale.map(tick)
        plot.line(px, top, px, bottom, stroke="#e2e8f0", stroke_width="1")
        plot.text(px, bottom + 18.0, _fmt(tick), anchor="middle", size=11, fill="#4a5568")
    for tick in _nice_ticks(y_lo, y_hi):
        py = y_scale.map(tick)
        plot.line(left, py, right, py, stroke="#e2e8f0", stroke_width="1")
        plot.text(left - 10.0, py + 4.0, _fmt(tick), anchor="end", size=11, fill="#4a5568")

    plot.rect(left, top, right - left, bottom - top, fill="none", stroke="#4a5568", stroke_width="1.2")

    # Reference lines.
    if loa_lower is not None:
        py = y_scale.map(float(loa_lower))
        plot.line(left, py, right, py, stroke="#c53030", stroke_width="1.6", stroke_dasharray="7 5")
    if loa_upper is not None:
        py = y_scale.map(float(loa_upper))
        plot.line(left, py, right, py, stroke="#c53030", stroke_width="1.6", stroke_dasharray="7 5")
    if bias is not None:
        py = y_scale.map(float(bias))
        plot.line(left, py, right, py, stroke="#2d3748", stroke_width="1.8")

    if trend is not None:
        intercept, slope = float(trend[0]), float(trend[1])
        plot.line(
            x_scale.map(x_lo),
            y_scale.map(intercept + slope * x_lo),
            x_scale.map(x_hi),
            y_scale.map(intercept + slope * x_hi),
            stroke="#2b6cb0",
            stroke_width="1.4",
            stroke_dasharray="2 3",
        )

    # Points.
    for xv, yv in zip(xs, ys):
        plot.circle(
            x_scale.map(xv),
            y_scale.map(yv),
            3.6,
            fill="#2b6cb0",
            fill_opacity="0.72",
            stroke="#1a365d",
            stroke_width="0.6",
        )

    # Axis titles.
    plot.text((left + right) / 2.0, height - 22.0, x_label, anchor="middle", size=13)
    plot.text(
        18.0,
        (top + bottom) / 2.0,
        y_label,
        anchor="middle",
        size=13,
        rotate=-90.0,
    )

    if show_legend:
        entries = []
        if bias is not None:
            entries.append(("Mean bias", "#2d3748", None))
        if loa_lower is not None or loa_upper is not None:
            entries.append(("95% limits of agreement", "#c53030", "7 5"))
        if trend is not None:
            entries.append(("Proportional bias fit", "#2b6cb0", "2 3"))
        entries.append(("Subjects", "#2b6cb0", None))
        legend_x = left + 12.0
        legend_y = top + 16.0
        for index, (label, colour, dash) in enumerate(entries):
            oy = legend_y + index * 18.0
            if label == "Subjects":
                plot.circle(legend_x + 10.0, oy - 4.0, 3.6, fill=colour, fill_opacity="0.72")
            else:
                attrs: dict[str, object] = {"stroke": colour, "stroke_width": "1.8"}
                if dash:
                    attrs["stroke_dasharray"] = dash
                plot.line(legend_x, oy - 4.0, legend_x + 22.0, oy - 4.0, **attrs)
            plot.text(legend_x + 30.0, oy, label, size=11, fill="#4a5568")

    return plot.to_svg(title)
