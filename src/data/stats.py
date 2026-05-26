"""
Statistical baseline computation for modelling quality metrics.

Builds a 26-week rolling historical window for each metric and company,
then classifies the current production-period value relative to that window
using standard-deviation bands (1σ and 2σ).

Metrics tracked
---------------
  toys_sold        — model's weekly prediction of units sold (business output)
  wrmsle           — weighted root mean squared log error [0, 1]
  input_data_share — fraction of usable input records [0, 1]
  wpse             — weighted percentage signed error (bias) [-0.5, 0.5]
  wpse_total       — aggregate signed bias, correlated with wpse [-0.5, 0.5]

Stable-band logic
-----------------
wpse and wpse_total hover near zero, so a *relative* stable band (e.g. 5 %
of mean) collapses to almost nothing when the mean is 0.001.  These metrics
use an *absolute* stable band of ±0.025 instead to avoid false "positive" or
"negative" directions when the value is essentially flat.
"""

import sqlite3
import statistics
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from data.db_fetcher import DB_PATH, _current_yyww, _offset_period

# Ordered list of metric column names; the order defines the iteration sequence
# used in prompt formatting and condition checking.
_METRICS = ["toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"]

# wpse metrics hover near 0 so a percentage band collapses; use a fixed absolute
# threshold instead to avoid direction noise on essentially flat series.
_ABS_THRESHOLD_METRICS = {"wpse", "wpse_total"}
_ABS_STABLE_BAND       = 0.025   # if |value - mean| ≤ 0.025 → "stable"
_REL_STABLE_BAND       = 0.05    # if |value - mean| / |mean| ≤ 5 % → "stable"


class RangeCategory(str, Enum):
    """Which sigma band the current metric value falls into.

    Attributes
    ----------
    range_1 :
        Within one standard deviation of the historical mean (|value - mean| ≤ σ).
    range_2 :
        Between one and two standard deviations (σ < |value - mean| ≤ 2σ).
    outside :
        Beyond two standard deviations (|value - mean| > 2σ).  Triggers a
        hard Condition 1 failure in the RAG engine.
    """
    range_1 = "range_1"
    range_2 = "range_2"
    outside = "outside"


class Direction(str, Enum):
    """Whether the current value is above, below, or approximately equal to the mean.

    Attributes
    ----------
    positive :
        Current value is notably above the historical mean.
    negative :
        Current value is notably below the historical mean.
    stable :
        Current value is within the stable band around the mean (see module-level
        constants ``_ABS_STABLE_BAND`` and ``_REL_STABLE_BAND``).
    """
    positive = "positive"
    negative = "negative"
    stable   = "stable"


class MetricAssessment(BaseModel):
    """Statistical summary for one metric in one company's production period.

    Attributes
    ----------
    value :
        Current production-period metric value (rounded to 4 d.p.).
    mean :
        Historical mean over the baseline window.
    std_dev :
        Historical standard deviation over the baseline window.
    range_1_lower / range_1_upper :
        Bounds of the 1σ band: [mean - σ, mean + σ].
    range_2_lower / range_2_upper :
        Bounds of the 2σ band: [mean - 2σ, mean + 2σ].
    range_category :
        Which band ``value`` falls into.
    direction :
        Whether ``value`` is above, below, or near the mean.
    """
    value:          float
    mean:           float
    std_dev:        float
    range_1_lower:  float
    range_1_upper:  float
    range_2_lower:  float
    range_2_upper:  float
    range_category: RangeCategory
    direction:      Direction


class CompanyAssessment(BaseModel):
    """Statistical assessment of all five metrics for one company.

    Attributes
    ----------
    company :
        Company name matching the database row.
    period :
        Production period (YYWW) for which the assessment applies.
    toys_sold, wrmsle, input_data_share, wpse, wpse_total :
        One ``MetricAssessment`` per metric.
    """
    company:          str
    period:           int
    toys_sold:        MetricAssessment
    wrmsle:           MetricAssessment
    input_data_share: MetricAssessment
    wpse:             MetricAssessment
    wpse_total:       MetricAssessment


class StatisticalAssessment(BaseModel):
    """Collection of per-company assessments for one production period.

    Attributes
    ----------
    weeks_analysed :
        Number of historical weeks used to compute the baseline (default 26).
    prod_period :
        YYWW integer of the production period being assessed.
    assessments :
        One ``CompanyAssessment`` per company found in the database.
    """
    weeks_analysed: int
    prod_period:    int
    assessments:    list[CompanyAssessment]


def _classify_range(value: float, mean: float, std_dev: float) -> RangeCategory:
    """Classify a metric value into range_1, range_2, or outside.

    When ``std_dev`` is zero (all historical values were identical) every
    future value is classified as ``range_1`` to avoid division-by-zero and
    false ``outside`` classifications on degenerate data.

    Parameters
    ----------
    value :
        Current metric value.
    mean :
        Historical mean.
    std_dev :
        Historical standard deviation (may be 0.0).

    Returns
    -------
    RangeCategory

    Examples
    --------
    >>> _classify_range(0.15, 0.12, 0.02)   # deviation = 0.03 = 1.5σ
    RangeCategory.range_2
    >>> _classify_range(0.30, 0.12, 0.02)   # deviation = 0.18 = 9σ
    RangeCategory.outside
    >>> _classify_range(0.13, 0.12, 0.02)   # deviation = 0.01 = 0.5σ
    RangeCategory.range_1
    """
    if std_dev == 0.0:
        return RangeCategory.range_1
    deviation = abs(value - mean)
    if deviation <= std_dev:
        return RangeCategory.range_1
    if deviation <= 2 * std_dev:
        return RangeCategory.range_2
    return RangeCategory.outside


def _classify_direction(value: float, mean: float, metric: str) -> Direction:
    """Determine whether the current value is above, below, or near the mean.

    Two different stable-band rules are applied:
    - **Absolute** (wpse, wpse_total): avoids false positives when the mean
      is nearly zero and tiny floating-point noise would flip the direction.
    - **Relative** (all other metrics): 5 % of the mean, which scales
      sensibly across metrics with very different magnitudes (e.g. toys_sold
      in the thousands vs wrmsle in the hundredths).

    Parameters
    ----------
    value :
        Current metric value.
    mean :
        Historical mean.
    metric :
        Column name; determines which stable-band rule applies.

    Returns
    -------
    Direction

    Examples
    --------
    >>> _classify_direction(0.001, 0.0005, "wpse")   # diff 0.0005 < 0.025 → stable
    Direction.stable
    >>> _classify_direction(0.20, 0.12, "wrmsle")    # diff 0.08 > 5% of 0.12 → positive
    Direction.positive
    """
    diff = value - mean
    if metric in _ABS_THRESHOLD_METRICS:
        if abs(diff) <= _ABS_STABLE_BAND:
            return Direction.stable
    else:
        # Guard against division by near-zero mean (theoretically impossible
        # for toys_sold / wrmsle but defensive for edge cases).
        if abs(mean) < 1e-9 or abs(diff) / abs(mean) <= _REL_STABLE_BAND:
            return Direction.stable
    return Direction.positive if diff > 0 else Direction.negative


def _assess(value: float, historical: list[float], metric: str) -> MetricAssessment:
    """Build a full ``MetricAssessment`` for one metric value against its history.

    ``statistics.stdev`` requires at least two data points; for a single
    historical week std_dev is set to 0.0 (triggering the range_1 shortcut
    in ``_classify_range``).

    Parameters
    ----------
    value :
        Current production-period metric value.
    historical :
        List of metric values for the baseline weeks (up to 26 values).
    metric :
        Column name; passed through to ``_classify_direction``.

    Returns
    -------
    MetricAssessment

    Examples
    --------
    >>> hist = [0.10, 0.11, 0.12, 0.13, 0.14]
    >>> a = _assess(0.15, hist, "wrmsle")
    >>> a.range_category
    RangeCategory.range_2
    """
    mean    = statistics.mean(historical)
    std_dev = statistics.stdev(historical) if len(historical) > 1 else 0.0
    return MetricAssessment(
        value          = round(value,              4),
        mean           = round(mean,               4),
        std_dev        = round(std_dev,            4),
        range_1_lower  = round(mean - std_dev,     4),
        range_1_upper  = round(mean + std_dev,     4),
        range_2_lower  = round(mean - 2 * std_dev, 4),
        range_2_upper  = round(mean + 2 * std_dev, 4),
        range_category = _classify_range(value, mean, std_dev),
        direction      = _classify_direction(value, mean, metric),
    )


def fetch_statistical_assessment(
    weeks: int = 12,
    db_path: Path = DB_PATH,
    prod_period: int | None = None,
) -> StatisticalAssessment:
    """Fetch the last ``weeks`` weeks of history and assess the current period.

    The historical window ends one period before the production period
    (i.e. it *excludes* the value being assessed so the baseline is clean).
    Periods are generated via ``_offset_period`` to handle year boundaries.

    Two SQL queries are used:
      1. Historical rows (``weeks`` periods before prod_period) → baseline stats.
      2. Production-period row → current values to assess.

    Only companies that appear in *both* the historical query and the
    production-period query are included in the output.  This avoids
    partial assessments for companies with sparse data.

    Parameters
    ----------
    weeks :
        Number of historical weeks to include in the baseline (default 26).
    db_path :
        Path to the SQLite database.
    prod_period :
        YYWW integer of the production period to assess (e.g. ``2519``).
        When ``None`` (default) the period is derived from the system clock
        as ``current_week - 1``.

    Returns
    -------
    StatisticalAssessment
        One ``CompanyAssessment`` per company, for the current production period.

    Examples
    --------
    >>> sa = fetch_statistical_assessment(weeks=26)
    >>> sa.weeks_analysed
    26
    >>> sa.prod_period   # e.g. 2523
    2523
    >>> sa.assessments[0].wrmsle.range_category
    RangeCategory.range_1
    >>> sa = fetch_statistical_assessment(weeks=26, prod_period=2510)
    >>> sa.prod_period
    2510
    """
    if prod_period is None:
        current     = _current_yyww()
        prod_period = _offset_period(current, -1)

    # Generate the list of YYWW periods that form the historical window.
    # offset -(i+1) means: prod_period - 1 week, - 2 weeks, …, - weeks weeks.
    # Each is computed independently so year boundaries are handled correctly
    # by _offset_period rather than naive subtraction.
    historical_periods = tuple(
        _offset_period(prod_period, -(i + 1)) for i in range(weeks)
    )

    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()

        # Build the IN clause dynamically because SQLite doesn't support arrays.
        placeholders = ",".join("?" * len(historical_periods))
        cur.execute(
            f"""SELECT company_name, toys_sold, wrmsle, input_data_share, wpse, wpse_total
                FROM modelling_results
                WHERE period IN ({placeholders})
                ORDER BY company_name, period""",
            historical_periods,
        )

        # Accumulate each metric into a list per company so statistics.mean /
        # statistics.stdev can operate on the full window at once.
        hist_by_company: dict[str, dict[str, list[float]]] = {}
        for company, toys_sold, wrmsle, ids, wpse, wpse_total in cur.fetchall():
            bucket = hist_by_company.setdefault(company, {m: [] for m in _METRICS})
            bucket["toys_sold"].append(float(toys_sold))
            bucket["wrmsle"].append(wrmsle)
            bucket["input_data_share"].append(ids)
            bucket["wpse"].append(wpse)
            bucket["wpse_total"].append(wpse_total)

        # Fetch the production-period row separately so we compare *current*
        # values against the *historical* baseline, not against themselves.
        cur.execute(
            """SELECT company_name, toys_sold, wrmsle, input_data_share, wpse, wpse_total
               FROM modelling_results WHERE period = ?""",
            (prod_period,),
        )
        current_by_company = {
            row[0]: {
                "toys_sold":        float(row[1]),
                "wrmsle":           row[2],
                "input_data_share": row[3],
                "wpse":             row[4],
                "wpse_total":       row[5],
            }
            for row in cur.fetchall()
        }

    # Dict-comprehension unpacking: ``**{metric: _assess(...) for metric in _METRICS}``
    # feeds all five MetricAssessment keyword arguments to CompanyAssessment
    # in a single expression, avoiding five repetitive assignment lines.
    assessments = [
        CompanyAssessment(
            company = company,
            period  = prod_period,
            **{
                metric: _assess(current_by_company[company][metric], hist[metric], metric)
                for metric in _METRICS
            },
        )
        for company, hist in hist_by_company.items()
        if company in current_by_company  # skip companies missing from the prod period
    ]

    return StatisticalAssessment(
        weeks_analysed = weeks,
        prod_period    = prod_period,
        assessments    = assessments,
    )
