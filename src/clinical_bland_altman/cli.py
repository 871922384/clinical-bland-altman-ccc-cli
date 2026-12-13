"""Command-line interface for clinical-bland-altman."""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

from . import __version__
from .bland_altman import bland_altman
from .ccc import concordance_correlation
from .demo import demo_data
from .io import read_pairs
from .plotting import render_bland_altman_svg
from .regression import deming, passing_bablok
from .report import build_report, dumps_json, render_csv, render_markdown

__all__ = ["main", "build_parser"]

_FORMATS = ("json", "markdown", "csv", "svg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-bland-altman",
        description=(
            "Bland-Altman agreement, Lin's concordance correlation and "
            "Passing-Bablok regression from the command line."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyse = subparsers.add_parser(
        "analyse",
        aliases=["analyze"],
        help="analyse a CSV file of paired measurements",
        description="Run Bland-Altman, CCC and regression analyses on paired measurements.",
    )
    analyse.add_argument(
        "input",
        nargs="?",
        default="-",
        help="input file with a header row ('-' for standard input)",
    )
    analyse.add_argument("--col-a", help="column name or index for method A (reference)")
    analyse.add_argument("--col-b", help="column name or index for method B (test)")
    analyse.add_argument("--delimiter", help="field delimiter (inferred by default)")
    analyse.add_argument(
        "--format",
        choices=_FORMATS,
        default="json",
        help="output format (default: json)",
    )
    analyse.add_argument("--output", help="write the output to this file instead of stdout")
    analyse.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="significance level used for confidence intervals (default: 0.05)",
    )
    analyse.add_argument(
        "--percent",
        action="store_true",
        help="use percentage differences instead of absolute differences",
    )
    analyse.add_argument(
        "--loa-multiplier",
        type=float,
        default=1.96,
        help="multiplier for the limits of agreement (default: 1.96)",
    )
    analyse.add_argument(
        "--no-proportional",
        action="store_true",
        help="skip the proportional-bias regression",
    )
    analyse.add_argument(
        "--regression",
        choices=("none", "pb", "deming"),
        default="pb",
        help="regression method (default: pb)",
    )
    analyse.add_argument("--no-ccc", action="store_true", help="skip Lin's CCC")
    analyse.add_argument("--title", default="Method comparison report")
    analyse.add_argument("--width", type=float, default=720.0, help="SVG width in pixels")
    analyse.add_argument("--height", type=float, default=480.0, help="SVG height in pixels")

    demo = subparsers.add_parser(
        "demo",
        help="write a synthetic demo dataset as CSV",
        description="Print a reproducible synthetic dataset of paired measurements.",
    )
    demo.add_argument("--n", type=int, default=60, help="number of subjects (default: 60)")
    demo.add_argument("--seed", type=int, default=20240601, help="random seed")
    demo.add_argument("--output", help="write the CSV to this file instead of stdout")

    return parser


def _column(value: str | None) -> str | int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def _demo_csv(n: int, seed: int) -> str:
    data = demo_data(n=n, seed=seed)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["subject_id", "method_a", "method_b"])
    for subject, a_value, b_value in zip(data.subject_ids, data.method_a, data.method_b):
        writer.writerow([subject, f"{a_value:.1f}", f"{b_value:.1f}"])
    return buffer.getvalue()


def _run_analyse(args: argparse.Namespace) -> str:
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("--alpha must lie strictly between 0 and 1")

    a, b, _headers = read_pairs(
        args.input,
        column_a=_column(args.col_a),
        column_b=_column(args.col_b),
        delimiter=args.delimiter,
    )

    ci = 1.0 - args.alpha
    ba = bland_altman(
        a,
        b,
        ci=ci,
        percent=args.percent,
        loa_multiplier=args.loa_multiplier,
        proportional=not args.no_proportional,
    )
    ccc = None if args.no_ccc else concordance_correlation(a, b, ci=ci)

    regression = None
    if args.regression == "pb":
        regression = passing_bablok(a, b, ci=ci)
    elif args.regression == "deming":
        regression = deming(a, b, ci=ci)

    report = build_report(ba, ccc, regression, title=args.title)

    if args.format == "json":
        return dumps_json(report) + "\n"
    if args.format == "markdown":
        return render_markdown(report)
    if args.format == "csv":
        return render_csv(ba)
    trend = None
    if ba.proportional is not None:
        trend = (ba.proportional.intercept, ba.proportional.slope)
    return (
        render_bland_altman_svg(
            ba.means,
            ba.differences,
            bias=ba.bias,
            loa_lower=ba.loa_lower,
            loa_upper=ba.loa_upper,
            trend=trend,
            title=args.title,
            width=args.width,
            height=args.height,
        )
        + "\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            if args.n < 3:
                raise ValueError("--n must be at least 3")
            text = _demo_csv(args.n, args.seed)
        else:
            text = _run_analyse(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "output", None):
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
