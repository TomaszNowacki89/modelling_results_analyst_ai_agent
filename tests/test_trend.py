"""Tests for src/data/trend.py pure functions."""

from data.db_fetcher import MarketData, ModellingResult, ProductionData
from data.trend import TrendVerdict, _pct_change, _verdict, compute_market_trend


def _make_result(
    company: str = "Testco",
    prod_sold: int = 110,
    prev_sold: int = 100,
    prod_period: int = 2525,
) -> ModellingResult:
    return ModellingResult(
        company=company,
        prod_period=prod_period,
        previous_prod_period=prod_period - 1,
        prod_period_modelled_result=prod_sold,
        previous_period_modelled_result=prev_sold,
        prod_period_wrmsle=0.12,
        prod_period_wrmsle_baseline=0.20,
        prod_period_input_data_share=0.90,
        prod_period_wpse=0.01,
        prod_period_wpse_total=0.01,
        previous_period_wrmsle=0.12,
        previous_period_wrmsle_baseline=0.20,
        previous_period_input_data_share=0.90,
        previous_period_wpse=0.01,
        previous_period_wpse_total=0.01,
    )


def _make_market(prod_sales: int = 105_000, prev_sales: int = 100_000) -> MarketData:
    return MarketData(
        country="UK",
        prod_period=2525,
        previous_period=2524,
        prod_period_sales=prod_sales,
        previous_period_sales=prev_sales,
    )


def _make_data(results=None, market=None) -> ProductionData:
    if results is None:
        results = [_make_result()]
    if market is None:
        market = [_make_market()]
    return ProductionData(modelling_results=results, market_data=market)


class TestPctChange:
    def test_positive_change(self):
        assert _pct_change(110, 100) == 10.0

    def test_negative_change(self):
        assert _pct_change(90, 100) == -10.0

    def test_zero_previous_returns_zero(self):
        assert _pct_change(100, 0) == 0.0

    def test_no_change(self):
        assert _pct_change(100, 100) == 0.0

    def test_rounds_to_two_dp(self):
        # (103 - 300) / 300 * 100 = -65.666...
        expected = round((103 - 300) / 300 * 100, 2)
        assert _pct_change(103, 300) == expected


class TestVerdict:
    def test_both_positive_follows(self):
        assert _verdict(8.0, 6.0) == TrendVerdict.follows

    def test_both_negative_follows(self):
        assert _verdict(-8.0, -6.0) == TrendVerdict.follows

    def test_both_within_stable_band(self):
        # |3.0| ≤ 5 and |-2.0| ≤ 5 → stable regardless of sign
        assert _verdict(3.0, -2.0) == TrendVerdict.stable

    def test_both_exactly_at_five_pct_boundary_is_stable(self):
        assert _verdict(5.0, 5.0) == TrendVerdict.stable

    def test_opposite_directions_not_follows(self):
        assert _verdict(-8.0, 6.0) == TrendVerdict.not_follows

    def test_model_positive_large_market_positive_small_follows(self):
        # |10| > 5 so stable fails; both non-negative → follows
        assert _verdict(10.0, 3.0) == TrendVerdict.follows

    def test_zero_model_change_with_positive_market_above_band_follows(self):
        # model=0 (non-negative), market=6 (non-negative) → same sign → follows
        assert _verdict(0.0, 6.0) == TrendVerdict.follows

    def test_model_positive_market_negative_not_follows(self):
        assert _verdict(10.0, -10.0) == TrendVerdict.not_follows


class TestComputeMarketTrend:
    def test_one_result_per_company(self):
        data = _make_data(
            results=[
                _make_result("Alpha"),
                _make_result("Beta"),
            ]
        )
        mta = compute_market_trend(data)
        companies = [r.company for r in mta.results]
        assert "Alpha" in companies
        assert "Beta" in companies

    def test_market_change_pct_identical_for_all_companies(self):
        data = _make_data(
            results=[
                _make_result("Alpha"),
                _make_result("Beta"),
            ]
        )
        mta = compute_market_trend(data)
        pcts = {r.market_change_pct for r in mta.results}
        assert len(pcts) == 1

    def test_market_change_pct_computed_correctly(self):
        # 105_000 / 100_000 → +5.0%
        data = _make_data(market=[_make_market(105_000, 100_000)])
        mta = compute_market_trend(data)
        assert mta.market_change_pct == 5.0

    def test_prod_period_taken_from_first_result(self):
        data = _make_data(results=[_make_result(prod_period=2510)])
        mta = compute_market_trend(data)
        assert mta.prod_period == 2510

    def test_empty_results_gives_period_zero(self):
        data = ProductionData(
            modelling_results=[],
            market_data=[_make_market()],
        )
        mta = compute_market_trend(data)
        assert mta.prod_period == 0
        assert mta.results == []

    def test_follows_when_both_directions_match(self):
        # company +10%, market +5% → both positive → follows
        data = _make_data(
            results=[_make_result(prod_sold=110, prev_sold=100)],
            market=[_make_market(prod_sales=105_000, prev_sales=100_000)],
        )
        mta = compute_market_trend(data)
        assert mta.results[0].verdict == TrendVerdict.follows

    def test_not_follows_when_opposite_directions(self):
        # company -10%, market +5% → not_follows
        data = _make_data(
            results=[_make_result(prod_sold=90, prev_sold=100)],
            market=[_make_market(prod_sales=105_000, prev_sales=100_000)],
        )
        mta = compute_market_trend(data)
        assert mta.results[0].verdict == TrendVerdict.not_follows

    def test_stable_when_both_within_five_pct(self):
        # company +3%, market +4% → both ≤5% → stable
        data = _make_data(
            results=[_make_result(prod_sold=103, prev_sold=100)],
            market=[_make_market(prod_sales=104_000, prev_sales=100_000)],
        )
        mta = compute_market_trend(data)
        assert mta.results[0].verdict == TrendVerdict.stable
