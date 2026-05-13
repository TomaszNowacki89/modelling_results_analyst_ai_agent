"""
Creates the simulation SQLite database with two tables:
  - modelling_results: weekly toy sales for Babyfun and Happybaby stores,
    plus five model quality metrics per row
  - market_trend: weekly UK-wide toy sales (country-level benchmark)

Period format is YYWW (e.g. 2501 = 2025 week 1).
Both datasets share two seasonal peaks per year:
  - Children's Day (1 June, ~week 22)
  - Christmas (~week 51-52)

Data covers 2025 week 1 through 2026 week 52.

Metric columns in modelling_results:
  wrmsle           [0, 1]      model error; slightly higher near seasonal peaks
  wrmsle_baseline  [0, 1]      baseline error; sometimes much higher than wrmsle
  input_data_share [0, 1]      share of usable input records; flat with small drift
  wpse             [-0.5, 0.5] signed bias metric; noisy wobble around 0
  wpse_total       [-0.5, 0.5] aggregate signed bias; correlated with wpse
"""

import math
import os
import random
import sqlite3
from datetime import date

random.seed(42)

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "simulation.db")

CHILDREN_DAY_WEEK = 22
XMAS_WEEK = 51

START_YEAR = 2025
END_YEAR = 2026


def _weeks_in_year(year: int) -> int:
    return date(year, 12, 28).isocalendar().week


def _seasonal_factor(week: int, peak: int, amplitude: float, spread: float) -> float:
    """Gaussian bump centred on `peak`, wrapping around the 52-week year."""
    dist = min(abs(week - peak), 52 - abs(week - peak))
    return amplitude * math.exp(-0.5 * (dist / spread) ** 2)


def _peak_proximity(week: int) -> float:
    """0..1 value that peaks at Children's Day and Xmas, 0 at troughs."""
    return max(
        _seasonal_factor(week, CHILDREN_DAY_WEEK, 1.0, spread=4.0),
        _seasonal_factor(week, XMAS_WEEK, 1.0, spread=4.0),
    )


def _toy_sales(week: int, base: int, children_amp: float, xmas_amp: float) -> int:
    children_bump = _seasonal_factor(week, CHILDREN_DAY_WEEK, children_amp, spread=3.5)
    xmas_bump = _seasonal_factor(week, XMAS_WEEK, xmas_amp, spread=4.0)
    noise = random.randint(-int(base * 0.05), int(base * 0.05))
    return max(1, int(base * (1 + children_bump + xmas_bump) + noise))


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _wrmsle(week: int) -> float:
    """Model error: base ~0.12, rises toward ~0.25 near seasonal peaks."""
    base = 0.12
    peak_lift = _peak_proximity(week) * 0.13
    noise = random.gauss(0, 0.015)
    return round(_clamp(base + peak_lift + noise, 0.05, 0.45), 4)


def _wrmsle_baseline(wrmsle: float) -> float:
    """Baseline error: sometimes much higher than wrmsle, sometimes similar."""
    # ~40 % of the time the baseline is notably worse (lift of 0.15–0.40)
    if random.random() < 0.40:
        lift = random.uniform(0.15, 0.40)
    else:
        lift = random.uniform(0.0, 0.08)
    noise = random.gauss(0, 0.01)
    return round(_clamp(wrmsle + lift + noise, 0.05, 0.95), 4)


def _input_data_share() -> float:
    """Proportion of usable input records: flat around 0.85–0.95, small noise."""
    return round(_clamp(random.gauss(0.90, 0.025), 0.70, 1.0), 4)


def _wpse() -> float:
    """Signed bias: noisy wobble centred on 0, range [-0.5, 0.5]."""
    return round(_clamp(random.gauss(0, 0.12), -0.5, 0.5), 4)


def _wpse_total(wpse: float) -> float:
    """Aggregate bias: correlated with wpse but with its own noise."""
    return round(_clamp(wpse + random.gauss(0, 0.08), -0.5, 0.5), 4)


def generate_modelling_rows() -> list[tuple]:
    """Weekly toy sales + metrics for Babyfun and Happybaby, 2025-2026."""
    rows = []
    companies = {
        "Babyfun": {"base": 160, "children_amp": 1.8, "xmas_amp": 2.6},
        "Happybaby": {"base": 210, "children_amp": 1.6, "xmas_amp": 2.4},
    }
    for year in range(START_YEAR, END_YEAR + 1):
        for week_num in range(1, _weeks_in_year(year) + 1):
            period = (year % 100) * 100 + week_num
            for company, params in companies.items():
                sold = _toy_sales(
                    week_num,
                    params["base"],
                    params["children_amp"],
                    params["xmas_amp"],
                )
                wrmsle = _wrmsle(week_num)
                wrmsle_baseline = _wrmsle_baseline(wrmsle)
                input_data_share = _input_data_share()
                wpse = _wpse()
                wpse_total = _wpse_total(wpse)
                rows.append((
                    company, sold, period,
                    wrmsle, wrmsle_baseline, input_data_share, wpse, wpse_total,
                ))
    return rows


def generate_market_rows() -> list[tuple]:
    """Weekly UK country-level toy sales, 2025-2026."""
    rows = []
    for year in range(START_YEAR, END_YEAR + 1):
        for week_num in range(1, _weeks_in_year(year) + 1):
            period = (year % 100) * 100 + week_num
            sold = _toy_sales(
                week_num,
                base=68_000,
                children_amp=1.5,
                xmas_amp=2.2,
            )
            rows.append(("UK", sold, period))
    return rows


def create_database(db_path: str = DB_PATH) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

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
