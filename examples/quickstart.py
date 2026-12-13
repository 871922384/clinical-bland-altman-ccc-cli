"""End-to-end example for the clinical-bland-altman package.

Run with::

    python examples/quickstart.py
"""

from __future__ import annotations

from pathlib import Path

from clinical_bland_altman import (
    bland_altman,
    build_report,
    concordance_correlation,
    demo_data,
    deming,
    dumps_json,
    passing_bablok,
    render_bland_altman_svg,
    render_markdown,
)

OUTPUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    data = demo_data(n=80, seed=1234)
    a, b = data.method_a, data.method_b

    ba = bland_altman(a, b)
    ccc = concordance_correlation(a, b)
    pb = passing_bablok(a, b)
    dm = deming(a, b)

    print(f"Subjects: {ba.n}")
    print(f"Bias: {ba.bias:.3f} (95% CI {ba.bias_ci[0]:.3f} to {ba.bias_ci[1]:.3f})")
    print(f"Limits of agreement: {ba.loa_lower:.3f} to {ba.loa_upper:.3f}")
    print(
        f"  95% CI for lower LoA: {ba.loa_lower_ci[0]:.3f} to {ba.loa_lower_ci[1]:.3f}"
    )
    print(
        f"  95% CI for upper LoA: {ba.loa_upper_ci[0]:.3f} to {ba.loa_upper_ci[1]:.3f}"
    )

    if ba.proportional is not None:
        print(
            "Proportional bias: slope "
            f"{ba.proportional.slope:.4f}, p = {ba.proportional.p_value:.4g}"
        )

    print(f"Lin's CCC: {ccc.ccc:.3f} (95% CI {ccc.ci_lower:.3f} to {ccc.ci_upper:.3f})")
    print(
        "  precision r = "
        f"{ccc.precision:.4f}, accuracy C_b = {ccc.accuracy:.4f}"
    )
    print(
        f"Passing-Bablok: y = {pb.intercept:.3f} + {pb.slope:.3f} x "
        f"(slope 95% CI {pb.slope_ci_lower:.3f} to {pb.slope_ci_upper:.3f})"
    )
    print(f"Deming: y = {dm.intercept:.3f} + {dm.slope:.3f} x")

    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "report.json").write_text(
        dumps_json(build_report(ba, ccc, pb, title="Demo method comparison")) + "\n",
        encoding="utf-8",
    )
    (OUTPUT / "report.md").write_text(
        render_markdown(build_report(ba, ccc, pb, title="Demo method comparison")),
        encoding="utf-8",
    )
    svg = render_bland_altman_svg(
        ba.means,
        ba.differences,
        bias=ba.bias,
        loa_lower=ba.loa_lower,
        loa_upper=ba.loa_upper,
        trend=(
            (ba.proportional.intercept, ba.proportional.slope)
            if ba.proportional is not None
            else None
        ),
        title="Demo Bland-Altman plot",
    )
    (OUTPUT / "bland_altman.svg").write_text(svg, encoding="utf-8")
    print(f"Wrote report.json, report.md and bland_altman.svg to {OUTPUT}")


if __name__ == "__main__":
    main()
