import sqlite3
import statistics
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from data.db_fetcher import DB_PATH, _current_yyww, _offset_period

_METRICS = ["toys_sold", "wrmsle", "wrmsle_baseline", "input_data_share", "wpse", "wpse_total"]

# wpse metrics hover near 0 so a percentage band collapses; use a fixed absolute threshold instead
_ABS_THRESHOLD_METRICS = {"wpse", "wpse_total"}
_ABS_STABLE_BAND = 0.025
_REL_STABLE_BAND = 0.05


class RangeCategory(str, Enum):
    range_1 = "range_1"
    range_2 = "range_2"
    outside = "outside"


class Direction(str, Enum):
    positive = "positive"
    negative = "negative"
    stable = "stable"


class MetricAssessment(BaseModel):
    value: float
    mean: float
    std_dev: float
    range_1_lower: float
    range_1_upper: float
    range_2_lower: float
    range_2_upper: float
    range_category: RangeCategory
    direction: Direction


class CompanyAssessment(BaseModel):
    company: str
    period: int
    toys_sold: MetricAssessment
    wrmsle: MetricAssessment
    wrmsle_baseline: MetricAssessment
    input_data_share: MetricAssessment
    wpse: MetricAssessment
    wpse_total: MetricAssessment


class StatisticalAssessment(BaseModel):
    weeks_analysed: int
    prod_period: int
    assessments: list[CompanyAssessment]


def _classify_range(value: float, mean: float, std_dev: float) -> RangeCategory:
    if std_dev == 0.0:
        return RangeCategory.range_1
    deviation = abs(value - mean)
    if deviation <= std_dev:
        return RangeCategory.range_1
    if deviation <= 2 * std_dev:
        return RangeCategory.range_2
    return RangeCategory.outside


def _classify_direction(value: float, mean: float, metric: str) -> Direction:
    diff = value - mean
    if metric in _ABS_THRESHOLD_METRICS:
        if abs(diff) <= _ABS_STABLE_BAND:
            return Direction.stable
    else:
        if abs(mean) < 1e-9 or abs(diff) / abs(mean) <= _REL_STABLE_BAND:
            return Direction.stable
    return Direction.positive if diff > 0 else Direction.negative


def _assess(value: float, historical: list[float], metric: str) -> MetricAssessment:
    mean = statistics.mean(historical)
    std_dev = statistics.stdev(historical) if len(historical) > 1 else 0.0
    return MetricAssessment(
        value=round(value, 4),
        mean=round(mean, 4),
        std_dev=round(std_dev, 4),
        range_1_lower=round(mean - std_dev, 4),
        range_1_upper=round(mean + std_dev, 4),
        range_2_lower=round(mean - 2 * std_dev, 4),
        range_2_upper=round(mean + 2 * std_dev, 4),
        range_category=_classify_range(value, mean, std_dev),
        direction=_classify_direction(value, mean, metric),
    )


def fetch_statistical_assessment(
    weeks: int = 12,
    db_path: Path = DB_PATH,
) -> StatisticalAssessment:
    """
    Fetches the last `weeks` weeks of modelling_results to build a statistical
    baseline (mean, std_dev, confidence ranges) and rates the current production
    period values for each company against that baseline.
    """
    current = _current_yyww()
    prod_period = _offset_period(current, -1)

    historical_periods = tuple(
        _offset_period(prod_period, -(i + 1)) for i in range(weeks)
    )

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    placeholders = ",".join("?" * len(historical_periods))
    cur.execute(
        f"""SELECT company_name, toys_sold, wrmsle, wrmsle_baseline,
                   input_data_share, wpse, wpse_total
            FROM modelling_results
            WHERE period IN ({placeholders})
            ORDER BY company_name, period""",
        historical_periods,
    )
    hist_by_company: dict[str, dict[str, list[float]]] = {}
    for company, toys_sold, wrmsle, wrmsle_bl, ids, wpse, wpse_total in cur.fetchall():
        bucket = hist_by_company.setdefault(company, {m: [] for m in _METRICS})
        bucket["toys_sold"].append(float(toys_sold))
        bucket["wrmsle"].append(wrmsle)
        bucket["wrmsle_baseline"].append(wrmsle_bl)
        bucket["input_data_share"].append(ids)
        bucket["wpse"].append(wpse)
        bucket["wpse_total"].append(wpse_total)

    cur.execute(
        """SELECT company_name, toys_sold, wrmsle, wrmsle_baseline,
                  input_data_share, wpse, wpse_total
           FROM modelling_results WHERE period = ?""",
        (prod_period,),
    )
    current_by_company = {
        row[0]: {
            "toys_sold": float(row[1]),
            "wrmsle": row[2],
            "wrmsle_baseline": row[3],
            "input_data_share": row[4],
            "wpse": row[5],
            "wpse_total": row[6],
        }
        for row in cur.fetchall()
    }

    conn.close()

    assessments = [
        CompanyAssessment(
            company=company,
            period=prod_period,
            **{
                metric: _assess(current_by_company[company][metric], hist[metric], metric)
                for metric in _METRICS
            },
        )
        for company, hist in hist_by_company.items()
        if company in current_by_company
    ]

    return StatisticalAssessment(
        weeks_analysed=weeks,
        prod_period=prod_period,
        assessments=assessments,
    )
