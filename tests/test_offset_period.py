"""
Tests for data.db_fetcher._offset_period.

Covers within-year offsets, backward/forward year-boundary crossings,
53-week year handling, and large multi-week offsets.
"""

import pytest

from data.db_fetcher import _offset_period


class TestOffsetPeriodWithinYear:

    def test_forward_within_year(self):
        assert _offset_period(2510, 3) == 2513

    def test_backward_within_year(self):
        assert _offset_period(2510, -3) == 2507

    def test_zero_offset_unchanged(self):
        assert _offset_period(2510, 0) == 2510

    def test_forward_to_last_week(self):
        # 2025 has 52 weeks; week 50 + 2 = week 52 (still within year)
        assert _offset_period(2550, 2) == 2552

    def test_backward_to_week_one(self):
        assert _offset_period(2504, -3) == 2501


class TestOffsetPeriodYearBoundary:

    def test_backward_from_week_1_into_previous_year(self):
        # 2024 has 52 ISO weeks; 2025 week 1 - 1 → 2024 week 52
        assert _offset_period(2501, -1) == 2452

    def test_forward_from_last_week_into_next_year(self):
        # 2025 has 52 ISO weeks; 2025 week 52 + 1 → 2026 week 1
        assert _offset_period(2552, 1) == 2601

    def test_backward_two_steps_crosses_boundary(self):
        # 2025 week 1 - 2 → 2024 week 51
        assert _offset_period(2501, -2) == 2451

    def test_forward_two_steps_crosses_boundary(self):
        # 2025 week 52 + 2 → 2026 week 2
        assert _offset_period(2552, 2) == 2602


class TestOffsetPeriod53WeekYear:

    def test_backward_from_week_1_into_53_week_year(self):
        # 2020 has 53 ISO weeks; 2021 week 1 - 1 → 2020 week 53
        assert _offset_period(2101, -1) == 2053

    def test_forward_from_week_53_into_next_year(self):
        # 2020 week 53 + 1 → 2021 week 1
        assert _offset_period(2053, 1) == 2101

    def test_week_53_exists_in_53_week_year(self):
        # Staying within 2020 (53 weeks): week 52 + 1 = week 53 (still 2020)
        assert _offset_period(2052, 1) == 2053


class TestOffsetPeriodLargeOffsets:

    def test_26_weeks_back_crosses_year_boundary(self):
        # 2025 week 13 - 26 = 2024 week 39
        assert _offset_period(2513, -26) == 2439

    def test_52_weeks_forward_lands_on_same_week_next_year(self):
        # 2025 has 52 weeks; 2025 w1 + 52 = 2026 w1
        assert _offset_period(2501, 52) == 2601

    def test_large_backward_offset_crosses_multiple_years(self):
        # 2025 week 1 - 53 = 2023 week 52 (2024 has 52 weeks, so -53 crosses into 2023)
        assert _offset_period(2501, -53) == 2352
