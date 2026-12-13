"""clinical-bland-altman: method-comparison statistics in pure Python."""

from __future__ import annotations

from ._version import __version__
from .bland_altman import BlandAltmanResult, ProportionalBias, bland_altman
from .ccc import CCCResult, concordance_correlation
from .demo import DemoDataset, demo_data, demo_pairs
from .plotting import render_bland_altman_svg
from .regression import DemingResult, PassingBablokResult, deming, passing_bablok
from .report import build_report, dumps_json, render_csv, render_markdown, write_report
from .stats import betainc, norm_ppf, t_cdf, t_ppf

__all__ = [
    "__version__",
    "BlandAltmanResult",
    "ProportionalBias",
    "bland_altman",
    "CCCResult",
    "concordance_correlation",
    "PassingBablokResult",
    "DemingResult",
    "passing_bablok",
    "deming",
    "render_bland_altman_svg",
    "build_report",
    "dumps_json",
    "render_csv",
    "render_markdown",
    "write_report",
    "DemoDataset",
    "demo_data",
    "demo_pairs",
    "betainc",
    "t_cdf",
    "t_ppf",
    "norm_ppf",
]
