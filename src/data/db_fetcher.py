import sqlite3
from datetime import date
from pathlib import Path

from pydantic import BaseModel

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "simulation.db"


class ModellingResult(BaseModel):
    company: str
    prod_period: int
    previous_prod_period: int
    prod_period_modelled_result: int
    previous_period_modelled_result: int
    prod_period_wrmsle: float
    prod_period_wrmsle_baseline: float
    prod_period_input_data_share: float
    prod_period_wpse: float
    prod_period_wpse_total: float
    previous_period_wrmsle: float
    previous_period_wrmsle_baseline: float
    previous_period_input_data_share: float
    previous_period_wpse: float
    previous_period_wpse_total: float


class MarketData(BaseModel):
    country: str
    prod_period: int
    previous_period: int
    prod_period_sales: int
    previous_period_sales: int


class ProductionData(BaseModel):
    modelling_results: list[ModellingResult]
    market_data: list[MarketData]


def _to_yyww(year: int, week: int) -> int:
    return (year % 100) * 100 + week


def _offset_period(yyww: int, offset: int) -> int:
    """Shift a YYWW period by `offset` weeks, handling year boundaries."""
    year = 2000 + yyww // 100
    week = yyww % 100 + offset
    while week < 1:
        year -= 1
        week += date(year, 12, 28).isocalendar().week
    while week > date(year, 12, 28).isocalendar().week:
        week -= date(year, 12, 28).isocalendar().week
        year += 1
    return _to_yyww(year, week)


def _current_yyww() -> int:
    iso = date.today().isocalendar()
    return _to_yyww(iso.year, iso.week)


def fetch_production_data(db_path: Path = DB_PATH) -> ProductionData:
    current = _current_yyww()
    prod_period = _offset_period(current, -1)
    prev_period = _offset_period(current, -2)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """SELECT company_name, period, toys_sold,
                  wrmsle, wrmsle_baseline, input_data_share, wpse, wpse_total
           FROM modelling_results WHERE period IN (?, ?)""",
        (prod_period, prev_period),
    )
    modelling_rows: dict[str, dict[int, tuple]] = {}
    for company, period, sold, wrmsle, wrmsle_baseline, ids, wpse, wpse_total in cur.fetchall():
        modelling_rows.setdefault(company, {})[period] = (
            sold, wrmsle, wrmsle_baseline, ids, wpse, wpse_total
        )

    cur.execute(
        "SELECT company_name, period, toys_sold FROM market_trend WHERE period IN (?, ?)",
        (prod_period, prev_period),
    )
    market_rows: dict[str, dict[int, int]] = {}
    for country, period, sold in cur.fetchall():
        market_rows.setdefault(country, {})[period] = sold

    conn.close()

    def _get(periods: dict, period: int) -> tuple:
        return periods.get(period, (0, 0.0, 0.0, 0.0, 0.0, 0.0))

    return ProductionData(
        modelling_results=[
            ModellingResult(
                company=company,
                prod_period=prod_period,
                previous_prod_period=prev_period,
                prod_period_modelled_result=_get(periods, prod_period)[0],
                previous_period_modelled_result=_get(periods, prev_period)[0],
                prod_period_wrmsle=_get(periods, prod_period)[1],
                prod_period_wrmsle_baseline=_get(periods, prod_period)[2],
                prod_period_input_data_share=_get(periods, prod_period)[3],
                prod_period_wpse=_get(periods, prod_period)[4],
                prod_period_wpse_total=_get(periods, prod_period)[5],
                previous_period_wrmsle=_get(periods, prev_period)[1],
                previous_period_wrmsle_baseline=_get(periods, prev_period)[2],
                previous_period_input_data_share=_get(periods, prev_period)[3],
                previous_period_wpse=_get(periods, prev_period)[4],
                previous_period_wpse_total=_get(periods, prev_period)[5],
            )
            for company, periods in modelling_rows.items()
        ],
        market_data=[
            MarketData(
                country=country,
                prod_period=prod_period,
                previous_period=prev_period,
                prod_period_sales=periods.get(prod_period, 0),
                previous_period_sales=periods.get(prev_period, 0),
            )
            for country, periods in market_rows.items()
        ],
    )
