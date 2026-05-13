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
        "SELECT company_name, period, toys_sold FROM modelling_results WHERE period IN (?, ?)",
        (prod_period, prev_period),
    )
    modelling_rows: dict[str, dict[int, int]] = {}
    for company, period, sold in cur.fetchall():
        modelling_rows.setdefault(company, {})[period] = sold

    cur.execute(
        "SELECT company_name, period, toys_sold FROM market_trend WHERE period IN (?, ?)",
        (prod_period, prev_period),
    )
    market_rows: dict[str, dict[int, int]] = {}
    for country, period, sold in cur.fetchall():
        market_rows.setdefault(country, {})[period] = sold

    conn.close()

    return ProductionData(
        modelling_results=[
            ModellingResult(
                company=company,
                prod_period=prod_period,
                previous_prod_period=prev_period,
                prod_period_modelled_result=periods.get(prod_period, 0),
                previous_period_modelled_result=periods.get(prev_period, 0),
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
