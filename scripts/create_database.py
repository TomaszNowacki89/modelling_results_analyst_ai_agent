"""
Creates the simulation SQLite database from scratch.

Generates two tables with two years (2025–2026) of synthetic weekly toy
sales data.  The data is designed to realistically test the RAG agent:
seasonal peaks, metric noise, and plausible model quality signals are all
present.

Tables
------
modelling_results
    Weekly toy sales predictions and five model quality metrics for two
    fictitious retailers: **Babyfun** and **Happybaby**.
    Columns: company_name, toys_sold, period, wrmsle, wrmsle_baseline,
             input_data_share, wpse, wpse_total

market_trend
    Weekly UK country-level toy sales used as the Rule 1 direction benchmark.
    Columns: company_name, toys_sold, period

Period format
-------------
YYWW (year-of-century × 100 + ISO week):
  2501 = 2025 week 1,  2526 = 2025 week 26,  2601 = 2026 week 1.

Seasonal model
--------------
Two Gaussian peaks per year, chosen to match UK toy retail calendar:
  - Children's Day (~week 22, early June)
  - Christmas       (~week 51, mid-December)

Metric ranges (approximate):
  wrmsle           [0.05, 0.45]   error; rises toward peaks where noise is higher
  wrmsle_baseline  [0.05, 0.95]   baseline; sometimes much worse than wrmsle
  input_data_share [0.70, 1.00]   fraction of usable records; mostly flat
  wpse             [-0.5, 0.5]    signed bias; noisy wobble around 0
  wpse_total       [-0.5, 0.5]    aggregate bias; correlated with wpse

Re-running this script overwrites the existing database.  Use it to reset
the simulation state or to regenerate data after changing the seed or ranges.

Usage
-----
    $ python scripts/create_database.py
"""

import math
import os
import random
import sqlite3
from datetime import date

# Fixed seed ensures reproducible data: the same sequence of random numbers
# is generated every time the script is run, so the database content is
# deterministic and version-controllable.
random.seed(42)

# Path relative to this script's location so the script works from any cwd.
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "simulation.db")

# ISO week numbers for the two annual sales peaks.
CHILDREN_DAY_WEEK = 22   # approximately 1 June
XMAS_WEEK         = 51   # approximately mid-December

# Two-year window: 2025 and 2026.
START_YEAR = 2025
END_YEAR   = 2026


def _weeks_in_year(year: int) -> int:
    """Return the number of ISO weeks in a given year (52 or 53).

    ``date(year, 12, 28).isocalendar().week`` is the canonical trick:
    December 28 always falls in the last ISO week of the year, so its
    week number equals the year's total ISO week count.

    Parameters
    ----------
    year :
        Four-digit Gregorian year.

    Returns
    -------
    int
        52 for most years; 53 for "long" years (e.g. 2015, 2020, 2026).

    Examples
    --------
    >>> _weeks_in_year(2025)
    52
    >>> _weeks_in_year(2026)
    52
    """
    return date(year, 12, 28).isocalendar().week


def _seasonal_factor(week: int, peak: int, amplitude: float, spread: float) -> float:
    """Compute a Gaussian bump centred on ``peak``, with year-boundary wrapping.

    The bump models the surge in toy sales around a seasonal event.
    ``spread`` controls how many weeks the surge lasts: smaller = sharper peak.

    Wrapping: the minimum of ``|week - peak|`` and ``52 - |week - peak|``
    handles the case where a peak near week 52 would otherwise appear far
    from weeks 1–2 in a linear distance measure.

    Parameters
    ----------
    week :
        ISO week number (1–52).
    peak :
        ISO week number at the centre of the bump.
    amplitude :
        Height of the bump at its centre (multiplicative factor).
    spread :
        Standard deviation of the Gaussian in weeks.

    Returns
    -------
    float
        Value in [0, amplitude]; near 0 far from peak, near amplitude at peak.

    Examples
    --------
    >>> _seasonal_factor(22, 22, 1.0, 4.0)   # at peak → amplitude
    1.0
    >>> _seasonal_factor(1, 22, 1.0, 4.0)    # 21 weeks away → near 0
    0.0001...
    """
    dist = min(abs(week - peak), 52 - abs(week - peak))
    return amplitude * math.exp(-0.5 * (dist / spread) ** 2)


def _peak_proximity(week: int) -> float:
    """Normalised proximity (0–1) to the nearest seasonal peak.

    Returns the maximum of the two Gaussian bumps so the value peaks at
    1.0 during Children's Day and Christmas, and approaches 0 in the
    troughs between them (roughly weeks 5–15 and 30–45).

    Used to modulate model error: errors are higher near peaks because
    the model has less historical data to learn from for surge events.

    Parameters
    ----------
    week :
        ISO week number.

    Returns
    -------
    float
        0 (far from any peak) to 1 (at peak).

    Examples
    --------
    >>> _peak_proximity(22)   # Children's Day → near 1.0
    1.0
    >>> _peak_proximity(35)   # mid-year trough → near 0
    0.0...
    """
    return max(
        _seasonal_factor(week, CHILDREN_DAY_WEEK, 1.0, spread=4.0),
        _seasonal_factor(week, XMAS_WEEK,         1.0, spread=4.0),
    )


def _toy_sales(week: int, base: int, children_amp: float, xmas_amp: float) -> int:
    """Generate a synthetic weekly toy sales figure with seasonal bumps and noise.

    The base sales figure is multiplied by ``(1 + children_bump + xmas_bump)``
    so peak weeks can be 2–3× the off-peak baseline.  Uniform noise of ±5 %
    of base is added to simulate week-to-week variability.

    Parameters
    ----------
    week :
        ISO week number (1–52).
    base :
        Off-peak weekly sales volume.
    children_amp :
        Amplitude of the Children's Day Gaussian bump (multiple of base).
    xmas_amp :
        Amplitude of the Christmas Gaussian bump (multiple of base).

    Returns
    -------
    int
        Simulated weekly sales; minimum 1 (clamped by ``max(1, ...)``) to
        avoid negative or zero sales in pathological noise cases.

    Examples
    --------
    >>> random.seed(42)
    >>> _toy_sales(51, base=160, children_amp=1.8, xmas_amp=2.6)
    # Returns a large value near the Christmas peak
    """
    children_bump = _seasonal_factor(week, CHILDREN_DAY_WEEK, children_amp, spread=3.5)
    xmas_bump     = _seasonal_factor(week, XMAS_WEEK,         xmas_amp,     spread=4.0)
    # ±5 % of base: keeps noise proportional to the company's scale.
    noise = random.randint(-int(base * 0.05), int(base * 0.05))
    return max(1, int(base * (1 + children_bump + xmas_bump) + noise))


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` to the closed interval [lo, hi].

    Used throughout the metric generators to enforce realistic value ranges
    even when Gaussian noise pushes values outside expected bounds.

    Parameters
    ----------
    value :
        Raw generated value.
    lo :
        Lower bound (inclusive).
    hi :
        Upper bound (inclusive).

    Returns
    -------
    float

    Examples
    --------
    >>> _clamp(-0.1, 0.0, 1.0)
    0.0
    >>> _clamp(1.5, 0.0, 1.0)
    1.0
    """
    return max(lo, min(hi, value))


def _wrmsle(week: int) -> float:
    """Generate a weekly WRMSLE (weighted root mean squared log error) value.

    WRMSLE is an error metric; lower is better.  Values rise near seasonal
    peaks (weeks 22 and 51) because the model has less historical data for
    surge conditions, so peak_proximity modulates the base error upward.

    Formula:
      wrmsle = clamp(base + peak_lift + gaussian_noise, 0.05, 0.45)
    where:
      base       = 0.12  (typical off-peak error)
      peak_lift  = peak_proximity × 0.13  (up to +0.13 near peaks)
      noise      = Gaussian(0, σ=0.015)

    Parameters
    ----------
    week :
        ISO week number.

    Returns
    -------
    float
        WRMSLE value in [0.05, 0.45], rounded to 4 d.p.

    Examples
    --------
    >>> random.seed(42)
    >>> _wrmsle(22)   # at Children's Day peak → higher error
    0.2...
    >>> _wrmsle(35)   # mid-year trough → near base 0.12
    0.1...
    """
    base      = 0.12
    peak_lift = _peak_proximity(week) * 0.13
    noise     = random.gauss(0, 0.015)
    return round(_clamp(base + peak_lift + noise, 0.05, 0.45), 4)


def _wrmsle_baseline(wrmsle: float) -> float:
    """Generate a baseline WRMSLE value that is usually worse than the model's.

    The baseline represents a naive benchmark (e.g. last year's same week).
    About 40 % of the time it is notably worse (lift of 0.15–0.40 above
    wrmsle), and 60 % of the time only slightly worse (0.0–0.08 above).
    This models a real-world situation where the model usually beats the
    baseline but occasionally the baseline is competitive.

    Parameters
    ----------
    wrmsle :
        The model's WRMSLE for this week (baseline is derived from it).

    Returns
    -------
    float
        Baseline WRMSLE in [0.05, 0.95], rounded to 4 d.p.

    Examples
    --------
    >>> random.seed(0)
    >>> _wrmsle_baseline(0.15)
    # Returns a value somewhere in [0.15, 0.55] depending on which branch is taken
    """
    # ~40 % of the time: baseline is significantly worse (model clearly wins).
    if random.random() < 0.40:
        lift = random.uniform(0.15, 0.40)
    else:
        # ~60 % of the time: baseline is only slightly worse.
        lift = random.uniform(0.0, 0.08)
    noise = random.gauss(0, 0.01)
    return round(_clamp(wrmsle + lift + noise, 0.05, 0.95), 4)


def _input_data_share() -> float:
    """Generate a weekly input_data_share value: proportion of usable input records.

    Modelled as a slow-moving series centred around 0.90 with small Gaussian
    noise (σ=0.025).  Represents weeks where data feeds are mostly complete
    but occasionally have gaps.  Clamped to [0.70, 1.00].

    Returns
    -------
    float
        input_data_share in [0.70, 1.00], rounded to 4 d.p.

    Examples
    --------
    >>> random.seed(42)
    >>> _input_data_share()
    0.9036
    """
    return round(_clamp(random.gauss(0.90, 0.025), 0.70, 1.0), 4)


def _wpse() -> float:
    """Generate a weekly WPSE (weighted percentage signed error) value.

    WPSE is a signed bias metric; positive = model over-predicts, negative =
    model under-predicts.  Modelled as a zero-centred Gaussian so the model
    has no systematic bias on average, but individual weeks vary considerably.

    Returns
    -------
    float
        WPSE in [-0.5, 0.5], rounded to 4 d.p.

    Examples
    --------
    >>> random.seed(42)
    >>> _wpse()
    0.0496
    """
    return round(_clamp(random.gauss(0, 0.12), -0.5, 0.5), 4)


def _wpse_total(wpse: float) -> float:
    """Generate a weekly WPSE_TOTAL value, correlated with the weekly WPSE.

    WPSE_TOTAL is the aggregate signed bias across all SKUs.  It's correlated
    with WPSE (same direction) but has its own additional noise, so they
    don't move in lockstep — realistic for a model with per-SKU variability.

    Parameters
    ----------
    wpse :
        The current week's WPSE value (starting point for wpse_total).

    Returns
    -------
    float
        WPSE_TOTAL in [-0.5, 0.5], rounded to 4 d.p.

    Examples
    --------
    >>> random.seed(42)
    >>> _wpse_total(0.05)
    0.0298
    """
    return round(_clamp(wpse + random.gauss(0, 0.08), -0.5, 0.5), 4)


def generate_modelling_rows() -> list[tuple]:
    """Generate all modelling_results rows for Babyfun and Happybaby, 2025–2026.

    Each row represents one company for one ISO week.  Both companies share the
    same metric generation functions but have different base sales volumes and
    seasonal amplitudes — Babyfun is a smaller retailer, Happybaby is larger.

    Returns
    -------
    list[tuple]
        Each tuple: (company_name, toys_sold, period, wrmsle, wrmsle_baseline,
        input_data_share, wpse, wpse_total).
        Ordered by year → week → company.

    Examples
    --------
    >>> rows = generate_modelling_rows()
    >>> len(rows)   # 52 weeks × 2 years × 2 companies = 208
    208
    >>> rows[0][0]  # first company
    'Babyfun'
    """
    rows = []
    companies = {
        # base: off-peak weekly sales volume
        # children_amp: multiplier at Children's Day peak (relative to base)
        # xmas_amp:     multiplier at Christmas peak
        "Babyfun":   {"base": 160, "children_amp": 1.8, "xmas_amp": 2.6},
        "Happybaby": {"base": 210, "children_amp": 1.6, "xmas_amp": 2.4},
    }
    for year in range(START_YEAR, END_YEAR + 1):
        for week_num in range(1, _weeks_in_year(year) + 1):
            # Convert (year, week) to YYWW: 2025 week 3 → 2503.
            period = (year % 100) * 100 + week_num
            for company, params in companies.items():
                sold             = _toy_sales(week_num, params["base"], params["children_amp"], params["xmas_amp"])
                wrmsle           = _wrmsle(week_num)
                wrmsle_baseline  = _wrmsle_baseline(wrmsle)
                input_data_share = _input_data_share()
                wpse             = _wpse()
                wpse_total       = _wpse_total(wpse)
                rows.append((
                    company, sold, period,
                    wrmsle, wrmsle_baseline, input_data_share, wpse, wpse_total,
                ))
    return rows


def generate_market_rows() -> list[tuple]:
    """Generate all market_trend rows for the UK market, 2025–2026.

    The UK market uses a larger base (68,000 units/week) and slightly
    lower seasonal amplitudes than individual companies — the aggregate
    smooths out company-level spikes.

    Returns
    -------
    list[tuple]
        Each tuple: (company_name, toys_sold, period).
        ``company_name`` is always ``"UK"`` to match the market_trend table schema.

    Examples
    --------
    >>> rows = generate_market_rows()
    >>> len(rows)   # 52 weeks × 2 years = 104
    104
    >>> rows[0][0]  # country code
    'UK'
    """
    rows = []
    for year in range(START_YEAR, END_YEAR + 1):
        for week_num in range(1, _weeks_in_year(year) + 1):
            period = (year % 100) * 100 + week_num
            sold   = _toy_sales(
                week_num,
                base         = 68_000,   # UK market baseline: ~68k units/week
                children_amp = 1.5,
                xmas_amp     = 2.2,
            )
            rows.append(("UK", sold, period))
    return rows


def create_database(db_path: str = DB_PATH) -> None:
    """Create (or overwrite) the simulation database at ``db_path``.

    Uses ``DROP TABLE IF EXISTS`` before ``CREATE TABLE`` so re-running the
    script always starts from a clean slate — useful during development when
    the schema or data distribution changes.

    Parameters
    ----------
    db_path :
        Filesystem path to the SQLite database file.  The parent directory
        is created automatically if it does not exist.

    Examples
    --------
    Create the default database in ``data/simulation.db``:
        >>> create_database()
        Database created at: /path/to/data/simulation.db

    Create a test database in a temporary location:
        >>> create_database("/tmp/test_simulation.db")
        Database created at: /tmp/test_simulation.db
    """
    # Create the data/ directory if it doesn't exist yet.
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()

    # Drop and recreate both tables so re-runs produce identical databases.
    # ``executescript`` wraps everything in a single transaction.
    cur.executescript(
        """
        DROP TABLE IF EXISTS modelling_results;
        CREATE TABLE modelling_results (
            company_name     TEXT    NOT NULL,
            toys_sold        INTEGER NOT NULL,
            period           INTEGER NOT NULL,
            wrmsle           REAL    NOT NULL,
            wrmsle_baseline  REAL    NOT NULL,
            input_data_share REAL    NOT NULL,
            wpse             REAL    NOT NULL,
            wpse_total       REAL    NOT NULL
        );

        DROP TABLE IF EXISTS market_trend;
        CREATE TABLE market_trend (
            company_name TEXT    NOT NULL,
            toys_sold    INTEGER NOT NULL,
            period       INTEGER NOT NULL
        );
        """
    )

    # Bulk insert with ``executemany`` instead of one INSERT per row:
    # for ~300 rows this is a 10–50× speedup over individual inserts because
    # SQLite processes the batch in a single transaction.
    cur.executemany(
        """INSERT INTO modelling_results
           (company_name, toys_sold, period,
            wrmsle, wrmsle_baseline, input_data_share, wpse, wpse_total)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        generate_modelling_rows(),
    )
    cur.executemany(
        "INSERT INTO market_trend (company_name, toys_sold, period) VALUES (?, ?, ?)",
        generate_market_rows(),
    )

    conn.commit()
    conn.close()
    print(f"Database created at: {os.path.abspath(db_path)}")


if __name__ == "__main__":
    create_database()
