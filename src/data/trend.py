"""
Rule 1 market-trend evaluation: does the model follow the UK market direction?

The UK market data (from the ``market_trend`` table) provides a country-level
weekly toys_sold benchmark.  For each company, we compare the week-on-week
percentage change in modelled toys_sold against the UK market change.

Three-way verdict
-----------------
  ``follows``      — Both model and market moved in the same direction
                     (both positive, or both negative).
  ``stable``       — Both sides are within ±5 % (neither is meaningfully
                     trending, so direction comparison is noise).
  ``not_follows``  — Model and market moved in opposite directions.
                     This is the only verdict that fails Condition 2.

Stable threshold rationale
--------------------------
5 % was chosen as the stable band because weekly toy sales naturally
fluctuate ±3–5 % due to dispatch timing, weather, and promoter activity.
Below that threshold, calling a direction "positive" or "negative" is
over-reading the data.
"""

from enum import Enum

from pydantic import BaseModel

from data.db_fetcher import ProductionData


class TrendVerdict(str, Enum):
    """Rule 1 verdict for one company.

    Inheriting from ``str`` enables direct JSON serialisation and allows
    the verdict to be embedded in f-strings without ``.value``.
    """
    follows     = "follows"
    stable      = "stable"
    not_follows = "not_follows"


class CompanyTrendResult(BaseModel):
    """Trend comparison result for one company.

    Attributes
    ----------
    company :
        Company name.
    modelling_change_pct :
        Week-on-week % change in the company's modelled toys_sold.
    market_change_pct :
        Week-on-week % change in UK market toys_sold (shared across all companies).
    verdict :
        Three-way Rule 1 verdict.
    """
    company:              str
    modelling_change_pct: float
    market_change_pct:    float
    verdict:              TrendVerdict


class MarketTrendAssessment(BaseModel):
    """Collection of trend results for all companies in one production period.

    Attributes
    ----------
    prod_period :
        YYWW integer of the production period.
    market_change_pct :
        UK market week-on-week % change (the same value for all companies).
    results :
        One ``CompanyTrendResult`` per company.
    """
    prod_period:       int
    market_change_pct: float
    results:           list[CompanyTrendResult]


def _pct_change(current: float, previous: float) -> float:
    """Calculate the percentage change from ``previous`` to ``current``.

    Returns 0.0 when ``previous`` is zero rather than raising
    ``ZeroDivisionError`` — meaningful for a week with no prior sales.

    Parameters
    ----------
    current :
        Value in the production period.
    previous :
        Value in the previous period.

    Returns
    -------
    float
        Rounded to 2 decimal places.

    Examples
    --------
    >>> _pct_change(110, 100)
    10.0
    >>> _pct_change(90, 100)
    -10.0
    >>> _pct_change(50, 0)
    0.0
    """
    if previous == 0:
        return 0.0
    return round((current - previous) / abs(previous) * 100, 2)


def _verdict(modelling_change: float, market_change: float) -> TrendVerdict:
    """Determine the Rule 1 verdict given two percentage changes.

    The stable check comes first because two near-zero values could have
    opposite signs purely by floating-point noise, and labelling that
    "not_follows" would be misleading.

    The direction comparison uses the sign-equality shortcut:
    ``(a >= 0) == (b >= 0)`` is True iff both are non-negative or both
    are negative.  Exactly-zero values are treated as non-negative, which
    is correct for the stable case (already handled above).

    Parameters
    ----------
    modelling_change :
        Week-on-week % change in the company's modelled toys_sold.
    market_change :
        Week-on-week % change in UK market toys_sold.

    Returns
    -------
    TrendVerdict

    Examples
    --------
    >>> _verdict(+3.0, +5.0)   # both positive → follows
    TrendVerdict.follows
    >>> _verdict(+2.0, -2.0)   # both within ±5 % → stable
    TrendVerdict.stable
    >>> _verdict(-8.0, +6.0)   # opposite directions → not_follows
    TrendVerdict.not_follows
    """
    if abs(modelling_change) <= 5 and abs(market_change) <= 5:
        return TrendVerdict.stable
    if (modelling_change >= 0) == (market_change >= 0):
        return TrendVerdict.follows
    return TrendVerdict.not_follows


def compute_market_trend(data: ProductionData) -> MarketTrendAssessment:
    """Compute the Rule 1 market trend verdict for every company.

    Uses the first element of ``data.market_data`` as the UK market
    benchmark (the simulation DB has exactly one market row per period).
    The market percentage change is computed once and shared across all
    company results.

    Parameters
    ----------
    data :
        ``ProductionData`` populated by ``fetch_production_data``.

    Returns
    -------
    MarketTrendAssessment
        One ``CompanyTrendResult`` per company, plus the shared market % change.

    Examples
    --------
    >>> data = fetch_production_data()
    >>> mta = compute_market_trend(data)
    >>> mta.market_change_pct   # e.g. +3.8
    3.8
    >>> mta.results[0].verdict
    TrendVerdict.follows
    """
    # Take the single UK market row; index 0 is safe because fetch_production_data
    # always returns at least one market row (or the DB is fundamentally broken).
    market        = data.market_data[0]
    market_change = _pct_change(market.prod_period_sales, market.previous_period_sales)

    results = [
        CompanyTrendResult(
            company              = r.company,
            # Compute the company's % change separately for the result object
            # and for the verdict call — slightly verbose but avoids an
            # intermediate variable that would clutter the list comprehension.
            modelling_change_pct = _pct_change(
                r.prod_period_modelled_result, r.previous_period_modelled_result
            ),
            market_change_pct    = market_change,
            verdict              = _verdict(
                _pct_change(r.prod_period_modelled_result, r.previous_period_modelled_result),
                market_change,
            ),
        )
        for r in data.modelling_results
    ]

    return MarketTrendAssessment(
        prod_period       = data.modelling_results[0].prod_period if data.modelling_results else 0,
        market_change_pct = market_change,
        results           = results,
    )
