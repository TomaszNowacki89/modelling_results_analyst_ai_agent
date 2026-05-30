"""Tests for src/data/stats.py pure functions."""

from data.stats import (
    Direction,
    RangeCategory,
    _ABS_STABLE_BAND,
    _REL_STABLE_BAND,
    _assess,
    _classify_direction,
    _classify_range,
)


class TestClassifyRange:
    def test_within_one_sigma_is_range_1(self):
        assert _classify_range(0.13, 0.12, 0.02) == RangeCategory.range_1

    def test_exactly_at_one_sigma_boundary_is_range_1(self):
        # Use integer-friendly values to avoid floating-point representation issues.
        # |110 - 100| == 10 == std_dev → ≤ σ → range_1
        assert _classify_range(110.0, 100.0, 10.0) == RangeCategory.range_1

    def test_between_one_and_two_sigma_is_range_2(self):
        assert _classify_range(0.15, 0.12, 0.02) == RangeCategory.range_2

    def test_exactly_at_two_sigma_boundary_is_range_2(self):
        # |120 - 100| == 20 == 2 * std_dev (10) → ≤ 2σ → range_2
        assert _classify_range(120.0, 100.0, 10.0) == RangeCategory.range_2

    def test_beyond_two_sigma_is_outside(self):
        assert _classify_range(0.30, 0.12, 0.02) == RangeCategory.outside

    def test_zero_std_dev_always_returns_range_1(self):
        # Division-by-zero guard: any value against a flat history → range_1
        assert _classify_range(999.0, 0.12, 0.0) == RangeCategory.range_1

    def test_negative_deviation_uses_absolute_value(self):
        # value below mean by 1.5σ
        assert _classify_range(0.09, 0.12, 0.02) == RangeCategory.range_2

    def test_value_below_by_more_than_two_sigma_is_outside(self):
        assert _classify_range(0.07, 0.12, 0.02) == RangeCategory.outside


class TestClassifyDirection:
    def test_positive_relative(self):
        # diff = 0.08 = 66.7% of mean 0.12 → positive
        assert _classify_direction(0.20, 0.12, "wrmsle") == Direction.positive

    def test_negative_relative(self):
        assert _classify_direction(0.08, 0.12, "wrmsle") == Direction.negative

    def test_stable_relative_within_5pct(self):
        # diff = 0.004 / 0.12 = 3.3% < 5% → stable
        assert _classify_direction(0.124, 0.12, "wrmsle") == Direction.stable

    def test_exactly_at_5pct_boundary_is_stable(self):
        # 5.0 / 100.0 == 0.05 exactly (integer-friendly values avoid FP errors)
        assert _classify_direction(105.0, 100.0, "wrmsle") == Direction.stable

    def test_just_above_5pct_is_positive(self):
        # 6.0 / 100.0 = 0.06 > 0.05 → positive
        assert _classify_direction(106.0, 100.0, "wrmsle") == Direction.positive

    def test_stable_absolute_within_band_wpse(self):
        # diff = 0.01 < _ABS_STABLE_BAND (0.025) → stable
        assert _classify_direction(0.01, 0.0, "wpse") == Direction.stable

    def test_positive_absolute_outside_band_wpse(self):
        # diff = 0.03 > _ABS_STABLE_BAND → positive
        assert _classify_direction(0.03, 0.0, "wpse") == Direction.positive

    def test_negative_absolute_outside_band_wpse_total(self):
        assert _classify_direction(-0.03, 0.0, "wpse_total") == Direction.negative

    def test_exactly_at_abs_boundary_is_stable(self):
        # diff == _ABS_STABLE_BAND → ≤ condition → stable
        assert _classify_direction(_ABS_STABLE_BAND, 0.0, "wpse") == Direction.stable

    def test_near_zero_mean_guard_for_non_wpse(self):
        # abs(mean) < 1e-9 → treated as stable to avoid division-by-near-zero
        assert _classify_direction(1e-10, 0.0, "input_data_share") == Direction.stable


class TestAssess:
    def test_single_historical_value_gives_zero_std_dev(self):
        a = _assess(0.12, [0.10], "wrmsle")
        assert a.std_dev == 0.0
        assert a.range_category == RangeCategory.range_1

    def test_normal_case_produces_range_2(self):
        hist = [0.10, 0.11, 0.12, 0.13, 0.14]
        a = _assess(0.15, hist, "wrmsle")
        assert a.range_category == RangeCategory.range_2

    def test_values_are_rounded_to_four_dp(self):
        a = _assess(0.123456789, [0.10, 0.12, 0.14], "wrmsle")
        assert a.value == round(0.123456789, 4)

    def test_far_outlier_gives_outside(self):
        hist = [0.10] * 10 + [0.12] * 10
        a = _assess(0.50, hist, "wrmsle")
        assert a.range_category == RangeCategory.outside

    def test_direction_positive_for_wpse_above_abs_threshold(self):
        hist = [0.0] * 10
        a = _assess(0.05, hist, "wpse")  # 0.05 > _ABS_STABLE_BAND → positive
        assert a.direction == Direction.positive

    def test_direction_stable_for_relative_metric_near_mean(self):
        hist = [0.10, 0.11, 0.12, 0.13, 0.14]  # mean ≈ 0.12
        a = _assess(0.121, hist, "wrmsle")       # diff ≈ 0.001 / 0.12 ≈ 0.8% < 5%
        assert a.direction == Direction.stable

    def test_sigma_bands_are_symmetric_around_mean(self):
        hist = [0.10, 0.12, 0.14]
        a = _assess(0.12, hist, "wrmsle")
        assert a.range_1_lower == round(a.mean - a.std_dev, 4)
        assert a.range_1_upper == round(a.mean + a.std_dev, 4)
        assert a.range_2_lower == round(a.mean - 2 * a.std_dev, 4)
        assert a.range_2_upper == round(a.mean + 2 * a.std_dev, 4)
