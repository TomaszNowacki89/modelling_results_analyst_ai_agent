"""
Tests for src/agent/rag.py — the deterministic Python RAG engine.

Covers every condition evaluator, the colour-assignment matrix, and the
public compute_rag() entry point.  Each test class maps to one function;
test names describe the specific scenario being exercised.
"""

import pytest

from agent.rag import (
    _DATA_SHARE_HIGH,
    _DATA_SHARE_LOW,
    ConditionStatus,
    RAGColor,
    _assign_color,
    _condition1_and_4,
    _condition2,
    _condition3,
    compute_rag,
)
from data.change import (
    ChangeCategory,
    CompanyChange,
    MetricChange,
    PeriodChangeAssessment,
)
from data.stats import (
    CompanyAssessment,
    Direction,
    MetricAssessment,
    RangeCategory,
    StatisticalAssessment,
)
from data.trend import CompanyTrendResult, MarketTrendAssessment, TrendVerdict

# ---------------------------------------------------------------------------
# Shared fixture builders
# ---------------------------------------------------------------------------


def _metric(
    value: float = 0.12,
    mean: float = 0.12,
    std_dev: float = 0.02,
    rc: RangeCategory = RangeCategory.range_1,
    direction: Direction = Direction.stable,
) -> MetricAssessment:
    return MetricAssessment(
        value=value,
        mean=mean,
        std_dev=std_dev,
        range_1_lower=mean - std_dev,
        range_1_upper=mean + std_dev,
        range_2_lower=mean - 2 * std_dev,
        range_2_upper=mean + 2 * std_dev,
        range_category=rc,
        direction=direction,
    )


def _company_stats(
    data_share: float = 0.90,
    **metric_overrides,
) -> CompanyAssessment:
    """CompanyAssessment with all metrics clean by default.

    Pass keyword args like ``wrmsle=_metric(rc=RangeCategory.range_2, ...)``
    to override individual metrics.
    """
    metrics = {
        "toys_sold": _metric(value=160.0, mean=160.0),
        "wrmsle": _metric(),
        "input_data_share": _metric(value=data_share, mean=0.90),
        "wpse": _metric(value=0.01, mean=0.01),
        "wpse_total": _metric(value=0.01, mean=0.01),
    }
    metrics.update(metric_overrides)
    return CompanyAssessment(company="TestCo", period=2501, **metrics)


def _mc(cat: ChangeCategory = ChangeCategory.small, rel: float = 5.0) -> MetricChange:
    return MetricChange(
        current_value=1.0, previous_value=0.95, relative_change=rel, category=cat
    )


def _company_change(**metric_overrides) -> CompanyChange:
    """CompanyChange with all metrics as small changes by default."""
    metrics = {
        "toys_sold": _mc(),
        "wrmsle": _mc(),
        "input_data_share": _mc(),
        "wpse": _mc(),
        "wpse_total": _mc(),
    }
    metrics.update(metric_overrides)
    return CompanyChange(company="TestCo", period=2501, **metrics)


def _ok() -> ConditionStatus:
    return ConditionStatus(met=True, reason="ok")


def _fail() -> ConditionStatus:
    return ConditionStatus(met=False, reason="fail")


# ---------------------------------------------------------------------------
# _condition1_and_4
# ---------------------------------------------------------------------------


class TestCondition1And4:

    def test_all_range_1_both_met(self):
        c1, c4 = _condition1_and_4(_company_stats())
        assert c1.met and c4.met

    def test_range_1_only_c4_trivially_met(self):
        stats = _company_stats(
            wrmsle=_metric(rc=RangeCategory.range_1, direction=Direction.positive)
        )
        c1, c4 = _condition1_and_4(stats)
        assert c1.met
        assert "not required" in c4.reason

    def test_range2_positive_at_high_threshold_both_met(self):
        # Boundary: data_share exactly at _DATA_SHARE_HIGH → C4 justifies uplift
        stats = _company_stats(
            data_share=_DATA_SHARE_HIGH,
            wrmsle=_metric(rc=RangeCategory.range_2, direction=Direction.positive),
        )
        c1, c4 = _condition1_and_4(stats)
        assert c1.met and c4.met

    def test_range2_positive_below_high_threshold_both_fail(self):
        # Just below 0.75 → C4 cannot justify positive range_2 deviations
        stats = _company_stats(
            data_share=_DATA_SHARE_HIGH - 0.001,
            wrmsle=_metric(rc=RangeCategory.range_2, direction=Direction.positive),
        )
        c1, c4 = _condition1_and_4(stats)
        assert not c1.met and not c4.met

    def test_range2_negative_at_low_threshold_both_met(self):
        # Boundary: data_share exactly at _DATA_SHARE_LOW → C4 justifies dip
        stats = _company_stats(
            data_share=_DATA_SHARE_LOW,
            wrmsle=_metric(rc=RangeCategory.range_2, direction=Direction.negative),
        )
        c1, c4 = _condition1_and_4(stats)
        assert c1.met and c4.met

    def test_range2_negative_above_low_threshold_both_fail(self):
        # Just above 0.35 → C4 cannot justify negative range_2 deviations
        stats = _company_stats(
            data_share=_DATA_SHARE_LOW + 0.001,
            wrmsle=_metric(rc=RangeCategory.range_2, direction=Direction.negative),
        )
        c1, c4 = _condition1_and_4(stats)
        assert not c1.met and not c4.met

    def test_mixed_range2_directions_with_low_share_c4_fails(self):
        # Positive and negative range_2 together with low share: ambiguous → C4 fails
        stats = _company_stats(
            data_share=0.30,
            wrmsle=_metric(rc=RangeCategory.range_2, direction=Direction.positive),
            wpse=_metric(rc=RangeCategory.range_2, direction=Direction.negative),
        )
        c1, c4 = _condition1_and_4(stats)
        assert not c4.met
        assert not c1.met

    def test_outside_metric_c1_fails_unconditionally(self):
        # outside > 2σ has no exception path — even if C4 would otherwise pass
        stats = _company_stats(
            data_share=_DATA_SHARE_HIGH,
            wrmsle=_metric(rc=RangeCategory.outside, direction=Direction.positive),
        )
        c1, _ = _condition1_and_4(stats)
        assert not c1.met
        assert "outside" in c1.reason.lower()


# ---------------------------------------------------------------------------
# _condition2
# ---------------------------------------------------------------------------


class TestCondition2:

    def test_follows_is_met(self):
        assert _condition2("follows", +8.0, +5.0).met

    def test_stable_is_met(self):
        assert _condition2("stable", +2.0, +3.0).met

    def test_not_follows_fails(self):
        c2 = _condition2("not_follows", -8.0, +6.0)
        assert not c2.met
        assert "not_follows" in c2.reason


# ---------------------------------------------------------------------------
# _condition3
# ---------------------------------------------------------------------------


class TestCondition3:

    def test_no_large_changes_met(self):
        assert _condition3(_company_change(), c1_met=True, c2_met=True, c4_met=True).met

    def test_large_change_all_else_clean_green_override(self):
        c3 = _condition3(
            _company_change(wrmsle=_mc(ChangeCategory.large_positive, 80.0)),
            c1_met=True,
            c2_met=True,
            c4_met=True,
        )
        assert not c3.met
        assert "Green override applies" in c3.reason

    def test_large_change_c1_fails_no_override(self):
        c3 = _condition3(
            _company_change(wrmsle=_mc(ChangeCategory.large_positive, 80.0)),
            c1_met=False,
            c2_met=True,
            c4_met=True,
        )
        assert not c3.met
        assert "Green override applies" not in c3.reason

    def test_large_change_c2_fails_no_override(self):
        c3 = _condition3(
            _company_change(wrmsle=_mc(ChangeCategory.large_positive, 80.0)),
            c1_met=True,
            c2_met=False,
            c4_met=True,
        )
        assert not c3.met
        assert "Green override applies" not in c3.reason

    def test_toys_sold_large_change_triggers_failure(self):
        c3 = _condition3(
            _company_change(toys_sold=_mc(ChangeCategory.large_positive, 120.0)),
            c1_met=True,
            c2_met=True,
            c4_met=True,
        )
        assert not c3.met
        assert "toys_sold" in c3.reason

    def test_considerable_change_does_not_trigger_c3(self):
        # considerable_positive is below the large threshold — C3 should pass
        c3 = _condition3(
            _company_change(wrmsle=_mc(ChangeCategory.considerable_positive, 40.0)),
            c1_met=True,
            c2_met=True,
            c4_met=True,
        )
        assert c3.met


# ---------------------------------------------------------------------------
# _assign_color
# ---------------------------------------------------------------------------


class TestAssignColor:

    def test_all_met_green(self):
        color, _ = _assign_color(_ok(), _ok(), _ok(), _ok())
        assert color == RAGColor.green

    def test_one_non_c3_failure_green(self):
        color, _ = _assign_color(_fail(), _ok(), _ok(), _ok())
        assert color == RAGColor.green

    def test_c3_green_override_still_green(self):
        c3 = ConditionStatus(
            met=False,
            reason="Large relative changes on: wrmsle. Green override applies — all other conditions very well met.",
        )
        color, _ = _assign_color(_ok(), _ok(), c3, _ok())
        assert color == RAGColor.green

    def test_c3_fail_without_override_is_green_with_one_failure(self):
        # C3 fails (one failure total) but no override text → still green (1 failure = green)
        c3 = ConditionStatus(met=False, reason="Large relative changes on: wrmsle.")
        color, _ = _assign_color(_ok(), _ok(), c3, _ok())
        assert color == RAGColor.green

    def test_two_failures_yellow(self):
        color, _ = _assign_color(_fail(), _fail(), _ok(), _ok())
        assert color == RAGColor.yellow

    def test_three_failures_c2_met_special_yellow(self):
        color, _ = _assign_color(_fail(), _ok(), _fail(), _fail())
        assert color == RAGColor.special_yellow

    def test_three_failures_c2_not_met_red(self):
        color, _ = _assign_color(_fail(), _fail(), _fail(), _ok())
        assert color == RAGColor.red

    def test_four_failures_red(self):
        color, _ = _assign_color(_fail(), _fail(), _fail(), _fail())
        assert color == RAGColor.red


# ---------------------------------------------------------------------------
# compute_rag (integration)
# ---------------------------------------------------------------------------


def _full_stats(company: str = "TestCo", period: int = 2501) -> StatisticalAssessment:
    return StatisticalAssessment(
        weeks_analysed=26,
        prod_period=period,
        assessments=[
            (
                _company_stats()._copy()
                if False
                else CompanyAssessment(
                    company=company,
                    period=period,
                    toys_sold=_metric(value=160.0, mean=160.0),
                    wrmsle=_metric(),
                    input_data_share=_metric(value=0.90),
                    wpse=_metric(value=0.01, mean=0.01),
                    wpse_total=_metric(value=0.01, mean=0.01),
                )
            )
        ],
    )


def _full_changes(
    company: str = "TestCo", period: int = 2501
) -> PeriodChangeAssessment:
    return PeriodChangeAssessment(
        prod_period=period,
        assessments=[
            (
                _company_change()._copy()
                if False
                else CompanyChange(
                    company=company,
                    period=period,
                    toys_sold=_mc(),
                    wrmsle=_mc(),
                    input_data_share=_mc(),
                    wpse=_mc(),
                    wpse_total=_mc(),
                )
            )
        ],
    )


def _full_trend(
    company: str = "TestCo",
    period: int = 2501,
    verdict: TrendVerdict = TrendVerdict.follows,
) -> MarketTrendAssessment:
    return MarketTrendAssessment(
        prod_period=period,
        market_change_pct=5.0,
        results=[
            CompanyTrendResult(
                company=company,
                modelling_change_pct=5.0,
                market_change_pct=5.0,
                verdict=verdict,
            )
        ],
    )


class TestComputeRag:

    def test_all_conditions_met_returns_green(self):
        rag = compute_rag(_full_stats(), _full_changes(), _full_trend())
        assert len(rag.results) == 1
        result = rag.results[0]
        assert result.color == RAGColor.green
        assert result.conditions_not_met == 0

    def test_single_c2_failure_is_still_green(self):
        # One condition not met → GREEN by the colour matrix (any single failure is minor)
        rag = compute_rag(
            _full_stats(),
            _full_changes(),
            _full_trend(verdict=TrendVerdict.not_follows),
        )
        assert rag.results[0].color == RAGColor.green
        assert rag.results[0].conditions_not_met == 1

    def test_missing_company_in_changes_raises_key_error(self):
        stats = _full_stats("CompanyA")
        changes = _full_changes("CompanyB")
        trend = _full_trend("CompanyA")
        with pytest.raises(KeyError, match="CompanyA"):
            compute_rag(stats, changes, trend)

    def test_missing_company_in_trend_raises_key_error(self):
        stats = _full_stats("CompanyA")
        changes = _full_changes("CompanyA")
        trend = _full_trend("CompanyB")
        with pytest.raises(KeyError, match="CompanyA"):
            compute_rag(stats, changes, trend)

    def test_prod_period_propagated_to_results(self):
        rag = compute_rag(
            _full_stats(period=2525),
            _full_changes(period=2525),
            _full_trend(period=2525),
        )
        assert rag.prod_period == 2525
        assert rag.results[0].prod_period == 2525

    def test_conditions_not_met_count_is_correct(self):
        rag = compute_rag(
            _full_stats(),
            _full_changes(),
            _full_trend(verdict=TrendVerdict.not_follows),
        )
        # Only C2 fails → conditions_not_met == 1
        assert rag.results[0].conditions_not_met == 1
