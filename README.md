# clinical-bland-altman

[![CI](https://github.com/871922384/clinical-bland-altman-ccc-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-bland-altman-ccc-cli/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Method-comparison statistics for laboratory and clinical measurement studies,
implemented in pure Python with NumPy:

* **Bland-Altman agreement** — mean bias, SD of differences, 95% limits of
  agreement with exact *t*-based confidence intervals, percentage-difference
  mode, and proportional-bias regression of the difference on the mean.
* **Lin's concordance correlation coefficient** — ρ<sub>c</sub> with a Fisher-Z
  confidence interval, decomposed into precision (*r*) and accuracy (*C*<sub>b</sub>).
* **Passing-Bablok regression** — non-parametric slope and intercept with a
  confidence interval, plus **Deming regression** with a configurable error
  variance ratio.
* **Self-contained SVG plotting**, JSON / CSV / Markdown reports, and
  reproducible synthetic demo data.

No SciPy or Matplotlib dependency: the Student-*t* quantile function is
implemented directly from the regularised incomplete beta function, so results
are deterministic and verified against R 4.6.1.

## Installation

Wheels and source distributions are attached to each
[GitHub release](https://github.com/871922384/clinical-bland-altman-ccc-cli/releases).
Install the wheel directly, or install from a checkout:

```bash
# from a checkout
pip install .

# development install with the test tooling
pip install -e ".[dev]"
```

PyPI publication is planned for a future release. Requires Python 3.10+ and
NumPy 1.22+.

## Quick start

```python
from clinical_bland_altman import bland_altman, concordance_correlation, passing_bablok

method_a = [100.2, 118.4, 92.7, 131.0, 87.5, 105.3]
method_b = [102.1, 121.0, 95.4, 133.8, 90.2, 108.1]

ba = bland_altman(method_a, method_b)
print(f"bias = {ba.bias:.3f}, SD = {ba.sd:.3f}")
print(f"95% LoA = {ba.loa_lower:.3f} to {ba.loa_upper:.3f}")
print(f"95% CI for lower LoA = {ba.loa_lower_ci[0]:.3f} to {ba.loa_lower_ci[1]:.3f}")

ccc = concordance_correlation(method_a, method_b)
print(f"CCC = {ccc.ccc:.3f} (95% CI {ccc.ci_lower:.3f} to {ccc.ci_upper:.3f})")

pb = passing_bablok(method_a, method_b)
print(f"Passing-Bablok: y = {pb.intercept:.3f} + {pb.slope:.3f} x")
print(f"Slope 95% CI = {pb.slope_ci_lower:.3f} to {pb.slope_ci_upper:.3f}")
```

A longer example, including SVG and report output, is in
[`examples/quickstart.py`](examples/quickstart.py).

## Command line

```bash
# JSON summary from a CSV with columns method_a and method_b
clinical-bland-altman analyse data.csv --col-a method_a --col-b method_b

# Markdown report on standard input
cat data.csv | clinical-bland-altman analyse - --format markdown

# Percentage differences and a Deming regression instead of Passing-Bablok
clinical-bland-altman analyse data.csv --percent --regression deming

# SVG Bland-Altman plot
clinical-bland-altman analyse data.csv --format svg --output bland_altman.svg

# Generate a reproducible demo dataset
clinical-bland-altman demo --n 80 --seed 7 --output demo.csv
```

`python -m clinical_bland_altman` behaves identically to the
`clinical-bland-altman` entry point.

## Statistical details

### Bland-Altman

For paired measurements *a* and *b*, with differences *d* = *a* − *b* and mean
*m* = (*a* + *b*)/2:

* bias = mean(*d*), with a *t*-based confidence interval
  `bias ± t(1 − α/2, n − 1) · SD/√n`;
* limits of agreement = `bias ± 1.96 · SD`;
* the confidence interval of each limit uses the exact standard error from
  Bland & Altman (1999):

  ```
  se_limit = SD · sqrt(1/n + 1.96² / (2(n − 1)))
  limit ± t(1 − α/2, n − 1) · se_limit
  ```

With `percent=True` the differences become `100 · (a − b) / mean`, the
percentage-difference mode appropriate when variability is proportional to
magnitude.

Proportional bias is assessed by ordinary least squares of *d* on *m*; the
result carries the slope, its standard error, the *t* statistic, the two-sided
p value and R².

### Lin's concordance correlation coefficient

```
ρc = 2 · cov(a, b) / (var(a) + var(b) + (mean(a) − mean(b))²) = r · Cb
Cb = 2 / (v + 1/v + u²),  v = SD(a)/SD(b),  u = (mean(a) − mean(b)) / sqrt(SD(a)·SD(b))
```

The confidence interval uses Fisher's Z transformation with
`se = sqrt(1 / (n − 3))`.

### Passing-Bablok and Deming regression

Passing-Bablok is non-parametric: the slope is the median of all pairwise
slopes `(y_j − y_i)/(x_j − x_i)` with `x_i ≠ x_j`, and the intercept is the
median of `y_i − slope·x_i`. The slope interval uses the normal approximation
to the number of pairwise slopes (Passing & Bablok, 1983).

Deming regression accounts for measurement error in both variables. With
`λ = var(error_y)/var(error_x)`:

```
slope = [(var_y − λ·var_x) + sqrt((var_y − λ·var_x)² + 4λ·cov²)] / (2·cov)
```

The slope standard error is the large-sample approximation of Fuller (1987).

## R parity

`tests/test_r_parity.py` (pytest marker `r`) runs R 4.6.1 via `Rscript` and
compares every core quantity — bias, SD, limits of agreement and their
confidence intervals, Lin's CCC and its Fisher-Z interval, and the
Passing-Bablok median slope — against base R and `stats`. Agreement is required
to `max |difference| <= 1e-8`; in practice the implementations agree to about
1e-15. The tests are skipped automatically when `Rscript` is unavailable.

## API overview

| Function | Returns |
| --- | --- |
| `bland_altman(a, b, ci=0.95, percent=False, ...)` | `BlandAltmanResult` |
| `concordance_correlation(a, b, ci=0.95)` | `CCCResult` |
| `passing_bablok(x, y, ci=0.95)` | `PassingBablokResult` |
| `deming(x, y, error_ratio=1.0, ci=0.95)` | `DemingResult` |
| `render_bland_altman_svg(...)` | SVG string |
| `build_report(ba, ccc=None, regression=None)` | dict |
| `write_report(path, ba, ...)` | `Path` |

Arrays may contain missing values; non-finite pairs are dropped by default
(`dropna=True`). At least two complete pairs are required.

## Development

```bash
pip install -e ".[dev]"
pytest -q                 # full suite, including R parity when R is present
pytest -q -m "not r"      # Python-only suite
python -m build           # wheel and sdist
twine check dist/*
```

## Citation

If you use this package in academic work, please cite it as described in
[`CITATION.cff`](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE).
