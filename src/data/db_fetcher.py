"""
Database fetcher for the simulation SQLite database.

Reads the two tables in ``data/simulation.db``:
  - ``modelling_results`` — weekly toy sales and five model quality metrics
    for each company (Babyfun, Happybaby).
  - ``market_trend``      — weekly UK-wide toy sales used as the benchmark
    for the Rule 1 market direction test.

Period format
-------------
All periods are stored as YYWW integers (year-of-century × 100 + ISO week):
  - 2501 = 2025 week 1
  - 2552 = 2025 week 52
  - 2601 = 2026 week 1

The fetch logic resolves "current week" from the system clock, then
looks back one and two weeks to find the production period and the
previous production period respectively.
"""

import sqlite3
from datetime import date
from pathlib import Path

from pydantic import BaseModel

# Absolute path derived from this file's location so the module works
# regardless of the working directory the process is started from.
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "simulation.db"


class ModellingResult(BaseModel):
    """One company's modelling metrics for the current and previous production period.

    All field names follow the convention ``<period>_<metric>`` where
    ``<period>`` is either ``prod_period`` (current) or ``previous_period``.

    Attributes
    ----------
    company :
        Company name as stored in the database (e.g. ``"Babyfun"``).
    prod_period :
        YYWW integer of the production (current) period.
    previous_prod_period :
        YYWW integer of the period one week before ``prod_period``.
    prod_period_modelled_result :
        Number of toys the model predicted for the production period.
    previous_period_modelled_result :
        Number of toys the model predicted for the previous period.
    prod_period_wrmsle :
        Weighted root mean squared log error for the production period [0, 1].
    prod_period_wrmsle_baseline :
        Baseline model error for the production period [0, 1].
    prod_period_input_data_share :
        Fraction of usable input records in the production period [0, 1].
    prod_period_wpse :
        Weighted percentage signed error (bias metric) [-0.5, 0.5].
    prod_period_wpse_total :
        Aggregate signed bias metric [-0.5, 0.5].
    previous_period_* :
        Same metrics repeated for the previous production period.
    """
    company:                          str
    prod_period:                      int
    previous_prod_period:             int
    prod_period_modelled_result:      int
    previous_period_modelled_result:  int
    prod_period_wrmsle:               float
    prod_period_wrmsle_baseline:      float
    prod_period_input_data_share:     float
    prod_period_wpse:                 float
    prod_period_wpse_total:           float
    previous_period_wrmsle:           float
    previous_period_wrmsle_baseline:  float
    previous_period_input_data_share: float
    previous_period_wpse:             float
    previous_period_wpse_total:       float


class MarketData(BaseModel):
    """UK market toy sales for the current and previous production periods.

    Used as the benchmark in the Rule 1 (market trend) condition.

    Attributes
    ----------
    country :
        Always ``"UK"`` in the simulation database.
    prod_period :
        YYWW integer of the production period.
    previous_period :
        YYWW integer of the previous period.
    prod_period_sales :
        Total UK toy sales in the production period.
    previous_period_sales :
        Total UK toy sales in the previous period.
    """
    country:               str
    prod_period:           int
    previous_period:       int
    prod_period_sales:     int
    previous_period_sales: int


class ProductionData(BaseModel):
    """Combined fetch result: modelling metrics + market benchmark.

    Attributes
    ----------
    modelling_results :
        One ``ModellingResult`` per company.
    market_data :
        One ``MarketData`` per country (one row in the simulation DB).
    """
    modelling_results: list[ModellingResult]
    market_data:       list[MarketData]


def _to_yyww(year: int, week: int) -> int:
    """Convert a (year, ISO-week) pair to a YYWW integer.

    Uses year-of-century (``year % 100``) so 2025 week 3 becomes 2503,
    not 202503.

    Parameters
    ----------
    year :
        Full four-digit year, e.g. 2025.
    week :
        ISO week number (1–52 or 53 depending on the year).

    Returns
    -------
    int
        YYWW integer, e.g. ``_to_yyww(2025, 3)`` → ``2503``.

    Examples
    --------
    >>> _to_yyww(2025, 1)
    2501
    >>> _to_yyww(2025, 52)
    2552
    >>> _to_yyww(2026, 1)
    2601
    """
    return (year % 100) * 100 + week


def _offset_period(yyww: int, offset: int) -> int:
    """Shift a YYWW period by ``offset`` weeks, handling year-boundary wrapping.

    Naive arithmetic (e.g. 2501 - 1 = 2500) breaks at year boundaries
    because week 0 doesn't exist.  This function converts to a full year +
    week representation, applies the offset, and wraps forward or backward
    across years using the ISO calendar (which determines how many weeks each
    year has — either 52 or 53).

    The ``date(year, 12, 28).isocalendar().week`` idiom is the canonical way
    to find the number of weeks in a given year: December 28 always falls in
    the last ISO week of that year, so its week number equals the year's
    total week count.

    Parameters
    ----------
    yyww :
        Starting YYWW integer, e.g. 2501.
    offset :
        Number of weeks to add (positive) or subtract (negative).

    Returns
    -------
    int
        New YYWW integer after applying the offset.

    Examples
    --------
    >>> _offset_period(2501, -1)   # week 1 back one → last week of 2024
    2452
    >>> _offset_period(2552, 1)    # last week of 2025 forward one → week 1 of 2026
    2601
    >>> _offset_period(2521, -3)   # three weeks back within same year
    2518
    """
    # Reconstruct full year from the two-digit century prefix.
    year = 2000 + yyww // 100
    week = yyww % 100 + offset

    # Wrap backward across year boundaries (e.g. week 0 → last week of prev year).
    while week < 1:
        year -= 1
        week += date(year, 12, 28).isocalendar().week

    # Wrap forward across year boundaries (e.g. week 53 in a 52-week year).
    while week > date(year, 12, 28).isocalendar().week:
        week -= date(year, 12, 28).isocalendar().week
        year += 1

    return _to_yyww(year, week)


def _current_yyww() -> int:
    """Return the current ISO week as a YYWW integer.

    Uses ``date.today()`` so the result changes automatically every Monday
    when the ISO week rolls over.  The production period is always one week
    behind the current date (see ``fetch_production_data``).

    Returns
    -------
    int
        YYWW for today, e.g. ``2523`` if today is 2025 week 23.

    Examples
    --------
    >>> # If today is 2025-06-09 (week 24):
    >>> _current_yyww()
    2524
    """
    iso = date.today().isocalendar()
    return _to_yyww(iso.year, iso.week)


def fetch_production_data(
    db_path: Path = DB_PATH,
    prod_period: int | None = None,
) -> ProductionData:
    """Fetch modelling results and market data for the two most recent periods.

    The "production period" is always the week *before* the current week
    (offset -1) because model results for week N are published and reviewed
    during week N+1.  The "previous period" is offset -2 (two weeks ago) and
    is used to compute period-on-period changes.

    Data is read in two queries and assembled into Pydantic models:
      1. ``modelling_results`` — pivoted by (company, period) into a flat
         ``ModellingResult`` per company.
      2. ``market_trend``      — pivoted similarly into ``MarketData``.

    If a company has no row for a given period (e.g. the DB doesn't cover
    that week) the ``_get`` helper returns a tuple of zeros so the Pydantic
    models are always fully populated.

    Parameters
    ----------
    db_path :
        Path to the SQLite database file.  Defaults to ``data/simulation.db``
        relative to the repository root.
    prod_period :
        YYWW integer of the production period to fetch (e.g. ``2519``).
        When ``None`` (default) the period is derived from the system clock
        as ``current_week - 1``.

    Returns
    -------
    ProductionData
        Fully populated model with one ``ModellingResult`` per company and
        one ``MarketData`` per market row.

    Examples
    --------
    >>> data = fetch_production_data()
    >>> [r.company for r in data.modelling_results]
    ['Babyfun', 'Happybaby']
    >>> data.modelling_results[0].prod_period  # e.g. 2523
    2523
    >>> data = fetch_production_data(prod_period=2510)
    >>> data.modelling_results[0].prod_period
    2510
    """
    if prod_period is None:
        current     = _current_yyww()
        prod_period = _offset_period(current, -1)  # the period being reviewed
    prev_period = _offset_period(prod_period, -1)  # the comparison baseline

    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()

        # Fetch both periods in one round-trip; the result is pivoted in Python.
        cur.execute(
            """SELECT company_name, period, toys_sold,
                      wrmsle, wrmsle_baseline, input_data_share, wpse, wpse_total
               FROM modelling_results WHERE period IN (?, ?)""",
            (prod_period, prev_period),
        )

        # Build a nested dict: {company → {period → (sold, wrmsle, ...)}}
        # so each field can be looked up by period without a second query.
        modelling_rows: dict[str, dict[int, tuple]] = {}
        for company, period, sold, wrmsle, wrmsle_baseline, ids, wpse, wpse_total in cur.fetchall():
            modelling_rows.setdefault(company, {})[period] = (
                sold, wrmsle, wrmsle_baseline, ids, wpse, wpse_total
            )

        cur.execute(
            "SELECT company_name, period, toys_sold FROM market_trend WHERE period IN (?, ?)",
            (prod_period, prev_period),
        )

        # Same pivot pattern for market data: {country → {period → sold_count}}
        market_rows: dict[str, dict[int, int]] = {}
        for country, period, sold in cur.fetchall():
            market_rows.setdefault(country, {})[period] = sold

    def _get(periods: dict, period: int) -> tuple:
        """Return the metrics tuple for a period, or all-zeros if missing."""
        return periods.get(period, (0, 0.0, 0.0, 0.0, 0.0, 0.0))

    return ProductionData(
        modelling_results=[
            ModellingResult(
                company                          = company,
                prod_period                      = prod_period,
                previous_prod_period             = prev_period,
                prod_period_modelled_result      = _get(periods, prod_period)[0],
                previous_period_modelled_result  = _get(periods, prev_period)[0],
                prod_period_wrmsle               = _get(periods, prod_period)[1],
                prod_period_wrmsle_baseline      = _get(periods, prod_period)[2],
                prod_period_input_data_share     = _get(periods, prod_period)[3],
                prod_period_wpse                 = _get(periods, prod_period)[4],
                prod_period_wpse_total           = _get(periods, prod_period)[5],
                previous_period_wrmsle           = _get(periods, prev_period)[1],
                previous_period_wrmsle_baseline  = _get(periods, prev_period)[2],
                previous_period_input_data_share = _get(periods, prev_period)[3],
                previous_period_wpse             = _get(periods, prev_period)[4],
                previous_period_wpse_total       = _get(periods, prev_period)[5],
            )
            for company, periods in modelling_rows.items()
        ],
        market_data=[
            MarketData(
                country               = country,
                prod_period           = prod_period,
                previous_period       = prev_period,
                prod_period_sales     = periods.get(prod_period, 0),
                previous_period_sales = periods.get(prev_period, 0),
            )
            for country, periods in market_rows.items()
        ],
    )
