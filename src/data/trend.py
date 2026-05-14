from enum import Enum

from pydantic import BaseModel

from data.db_fetcher import ProductionData


class TrendVerdict(str, Enum):
    follows = "follows"
    stable = "stable"
    not_follows = "not_follows"


class CompanyTrendResult(BaseModel):
    company: str
    modelling_change_pct: float
    market_change_pct: float
    verdict: TrendVerdict


class MarketTrendAssessment(BaseModel):
    prod_period: int
    market_change_pct: float
    results: list[CompanyTrendResult]


def _pct_change(current: float, previous: float) -> float:
    if previous == 0:
        return 0.0
    return round((current - previous) / abs(previous) * 100, 2)


def _verdict(modelling_change: float, market_change: float) -> TrendVerdict:
    if abs(modelling_change) <= 5 and abs(market_change) <= 5:
        return TrendVerdict.stable
    if (modelling_change >= 0) == (market_change >= 0):
        return TrendVerdict.follows
    return TrendVerdict.not_follows


def compute_market_trend(data: ProductionData) -> MarketTrendAssessment:
    """
    Computes the Rule 1 market trend verdict per company by comparing the
    week-on-week change in modelled toys_sold against the UK market change.
    """
    market = data.market_data[0]
    market_change = _pct_change(market.prod_period_sales, market.previous_period_sales)

    results = [
        CompanyTrendResult(
            company=r.company,
            modelling_change_pct=_pct_change(
                r.prod_period_modelled_result, r.previous_period_modelled_result
            ),
            market_change_pct=market_change,
            verdict=_verdict(
                _pct_change(r.prod_period_modelled_result, r.previous_period_modelled_result),
                market_change,
            ),
        )
        for r in data.modelling_results
    ]

    return MarketTrendAssessment(
        prod_period=data.modelling_results[0].prod_period if data.modelling_results else 0,
        market_change_pct=market_change,
        results=results,
    )
