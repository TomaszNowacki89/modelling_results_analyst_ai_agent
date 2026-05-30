"""Tests for src/data/change.py pure functions."""

from data.change import (
    ChangeCategory,
    _categorise,
    _change,
    compute_period_change,
)
from data.db_fetcher import MarketData, ModellingResult, ProductionData


def _make_result(
    company: str = "Testco",
    prod_sold: int = 200,
    prev_sold: int = 200,
    prod_period: int = 2525,
    wrmsle_prod: float = 0.12,
    wrmsle_prev: float = 0.12,
    ids_prod: float = 0.90,
    ids_prev: float = 0.90,
    wpse_prod: float = 0.01,
    wpse_prev: float = 0.01,
    wpse_total_prod: float = 0.01,
    wpse_total_prev: float = 0.01,
) -> ModellingResult:
    return ModellingResult(
        company=company,
        prod_period=prod_period,
        previous_prod_period=prod_period - 1,
        prod_period_modelled_result=prod_sold,
        previous_period_modelled_result=prev_sold,
        prod_period_wrmsle=wrmsle_prod,
        prod_period_wrmsle_baseline=0.20,
        prod_period_input_data_share=ids_prod,
        prod_period_wpse=wpse_prod,
        prod_period_wpse_total=wpse_total_prod,
        previous_period_wrmsle=wrmsle_prev,
        previous_period_wrmsle_baseline=0.20,
        previous_period_input_data_share=ids_prev,
        previous_period_wpse=wpse_prev,
        previous_period_wpse_total=wpse_total_prev,
    )


def _make_data(results=None) -> ProductionData:
    if results is None:
        results = [_make_result()]
    return ProductionData(
        modelling_results=results,
        market_data=[
            MarketData(
                country="UK",
                prod_period=2525,
                previous_period=2524,
                prod_period_sales=100_000,
                previous_period_sales=100_000,
            )
        ],
    )


class TestCategorise:
    def test_large_positive(self):
        assert _categorise(51.0) == ChangeCategory.large_positive

    def test_exactly_50_is_considerable_not_large(self):
        # change > 50 is False for 50.0
        assert _categorise(50.0) == ChangeCategory.considerable_positive

    def test_considerable_positive(self):
        assert _categorise(40.0) == ChangeCategory.considerable_positive

    def test_exactly_30_is_medium_not_considerable(self):
        # change > 30 is False for 30.0; change > 15 is True
        assert _categorise(30.0) == ChangeCategory.medium_positive

    def test_medium_positive(self):
        assert _categorise(20.0) == ChangeCategory.medium_positive

    def test_small_positive(self):
        assert _categorise(10.0) == ChangeCategory.small

    def test_zero_is_small(self):
        assert _categorise(0.0) == ChangeCategory.small

    def test_small_negative(self):
        assert _categorise(-10.0) == ChangeCategory.small

    def test_exactly_minus_15_is_small(self):
        # change >= -15 is True for -15.0
        assert _categorise(-15.0) == ChangeCategory.small

    def test_medium_negative(self):
        assert _categorise(-20.0) == ChangeCategory.medium_negative

    def test_exactly_minus_30_is_medium_not_considerable(self):
        # change >= -30 is True for -30.0
        assert _categorise(-30.0) == ChangeCategory.medium_negative

    def test_considerable_negative(self):
        assert _categorise(-40.0) == ChangeCategory.considerable_negative

    def test_exactly_minus_50_is_considerable_not_large(self):
        # change >= -50 is True for -50.0
        assert _categorise(-50.0) == ChangeCategory.considerable_negative

    def test_large_negative(self):
        assert _categorise(-60.0) == ChangeCategory.large_negative


class TestChange:
    def test_positive_change(self):
        mc = _change(0.15, 0.10)
        assert mc.relative_change == 50.0
        assert mc.category == ChangeCategory.considerable_positive

    def test_negative_change(self):
        mc = _change(0.08, 0.10)
        assert mc.relative_change == -20.0
        assert mc.category == ChangeCategory.medium_negative

    def test_zero_previous_gives_zero_relative_change(self):
        mc = _change(0.10, 0.0)
        assert mc.relative_change == 0.0
        assert mc.category == ChangeCategory.small

    def test_negative_previous_uses_abs_in_denominator(self):
        # (-0.03 - -0.02) / abs(-0.02) * 100 = -0.01 / 0.02 * 100 = -50.0
        mc = _change(-0.03, -0.02)
        assert mc.relative_change == -50.0
        assert mc.category == ChangeCategory.considerable_negative

    def test_current_and_previous_rounded_to_four_dp(self):
        mc = _change(0.123456, 0.100000)
        assert mc.current_value == round(0.123456, 4)
        assert mc.previous_value == 0.1

    def test_relative_change_rounded_to_two_dp(self):
        mc = _change(0.10, 0.30)
        # (0.10 - 0.30) / 0.30 * 100 = -66.666... → rounded to -66.67
        expected = round((0.10 - 0.30) / 0.30 * 100, 2)
        assert mc.relative_change == expected

    def test_large_positive_change(self):
        mc = _change(200, 100)
        assert mc.relative_change == 100.0
        assert mc.category == ChangeCategory.large_positive

    def test_no_change_is_small(self):
        mc = _change(0.12, 0.12)
        assert mc.relative_change == 0.0
        assert mc.category == ChangeCategory.small


class TestComputePeriodChange:
    def test_one_assessment_per_company(self):
        data = _make_data(
            results=[
                _make_result("Alpha"),
                _make_result("Beta"),
            ]
        )
        pca = compute_period_change(data)
        companies = [c.company for c in pca.assessments]
        assert "Alpha" in companies
        assert "Beta" in companies

    def test_prod_period_from_first_result(self):
        data = _make_data(results=[_make_result(prod_period=2510)])
        pca = compute_period_change(data)
        assert pca.prod_period == 2510

    def test_empty_results_gives_period_zero_and_empty_assessments(self):
        data = ProductionData(
            modelling_results=[],
            market_data=[
                MarketData(
                    country="UK",
                    prod_period=2525,
                    previous_period=2524,
                    prod_period_sales=100_000,
                    previous_period_sales=100_000,
                )
            ],
        )
        pca = compute_period_change(data)
        assert pca.prod_period == 0
        assert pca.assessments == []

    def test_toys_sold_change_computed_correctly(self):
        data = _make_data(results=[_make_result(prod_sold=150, prev_sold=100)])
        pca = compute_period_change(data)
        assert pca.assessments[0].toys_sold.relative_change == 50.0
        assert (
            pca.assessments[0].toys_sold.category
            == ChangeCategory.considerable_positive
        )

    def test_wrmsle_change_computed_correctly(self):
        data = _make_data(results=[_make_result(wrmsle_prod=0.20, wrmsle_prev=0.10)])
        pca = compute_period_change(data)
        assert pca.assessments[0].wrmsle.relative_change == 100.0
        assert pca.assessments[0].wrmsle.category == ChangeCategory.large_positive
