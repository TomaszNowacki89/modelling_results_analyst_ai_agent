"""
Drift-detection tests: rules.md thresholds vs rag.py / change.py constants.

If someone edits a threshold in rules.md without updating the corresponding
Python constant (or vice versa), one of these tests will fail and identify
exactly which value is out of sync.

How it works
------------
Each test reads the literal threshold string from the source module and
asserts it appears verbatim in rules.md.  The format strings (e.g.
f"≥ {_DATA_SHARE_HIGH}") produce the exact text that rules.md should
contain, so a mismatch surfaces immediately.
"""

from pathlib import Path

from agent.rag import _DATA_SHARE_HIGH, _DATA_SHARE_LOW
from data.change import ChangeCategory, _categorise

_RULES_MD = (
    Path(__file__).resolve().parents[1] / "src" / "agent" / "rules.md"
).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Condition 4 — data share thresholds
# ---------------------------------------------------------------------------


class TestC4ThresholdDrift:

    def test_high_data_share_threshold_in_rules_md(self):
        # rules.md table row: | ≥ 0.75 | Metrics in `range_2` / `positive` side |
        assert f"≥ {_DATA_SHARE_HIGH}" in _RULES_MD, (
            f"_DATA_SHARE_HIGH={_DATA_SHARE_HIGH} in rag.py not found in rules.md.\n"
            "Update rag.py or rules.md so both thresholds match."
        )

    def test_low_data_share_threshold_in_rules_md(self):
        # rules.md table row: | ≤ 0.35 | Metrics in `range_2` / `negative` side |
        assert f"≤ {_DATA_SHARE_LOW}" in _RULES_MD, (
            f"_DATA_SHARE_LOW={_DATA_SHARE_LOW} in rag.py not found in rules.md.\n"
            "Update rag.py or rules.md so both thresholds match."
        )

    def test_c4_positive_boundary_behaviour(self):
        # _DATA_SHARE_HIGH itself must grant the exception; one step below must not.
        # This test encodes the boundary, so it breaks if the constant shifts.
        from data.stats import (
            CompanyAssessment,
            Direction,
            MetricAssessment,
            RangeCategory,
        )

        def _m(v, rc, d):
            return MetricAssessment(
                value=v,
                mean=0.12,
                std_dev=0.02,
                range_1_lower=0.10,
                range_1_upper=0.14,
                range_2_lower=0.08,
                range_2_upper=0.16,
                range_category=rc,
                direction=d,
            )

        def _stats(ds):
            return CompanyAssessment(
                company="T",
                period=2501,
                toys_sold=_m(160, RangeCategory.range_1, Direction.stable),
                wrmsle=_m(0.15, RangeCategory.range_2, Direction.positive),
                input_data_share=_m(ds, RangeCategory.range_1, Direction.stable),
                wpse=_m(0.01, RangeCategory.range_1, Direction.stable),
                wpse_total=_m(0.01, RangeCategory.range_1, Direction.stable),
            )

        from agent.rag import _condition1_and_4

        c1_at, c4_at = _condition1_and_4(_stats(_DATA_SHARE_HIGH))
        assert c4_at.met, "data_share at threshold should grant C4"

        c1_below, c4_below = _condition1_and_4(_stats(_DATA_SHARE_HIGH - 0.001))
        assert not c4_below.met, "data_share below threshold should not grant C4"


# ---------------------------------------------------------------------------
# Condition 3 — large-change threshold (defined in change.py, checked by rag.py)
# ---------------------------------------------------------------------------


class TestC3ThresholdDrift:

    def test_large_positive_threshold_in_rules_md(self):
        assert "large_positive" in _RULES_MD
        assert "+50%" in _RULES_MD, (
            "rules.md should contain '+50%' as the large_positive threshold.\n"
            "If _categorise() threshold changed in change.py, update rules.md too."
        )

    def test_large_negative_threshold_in_rules_md(self):
        assert "large_negative" in _RULES_MD
        # rules.md uses Unicode minus sign (U+2212) not ASCII hyphen
        assert (
            "−50%" in _RULES_MD
        ), "rules.md should contain '−50%' (Unicode minus) as the large_negative threshold."

    def test_just_above_50_is_large_positive(self):
        assert _categorise(50.001) == ChangeCategory.large_positive

    def test_exactly_50_is_not_large(self):
        # rules.md says "> +50%", so 50.0 is not large_positive
        assert _categorise(50.0) != ChangeCategory.large_positive

    def test_just_below_minus_50_is_large_negative(self):
        assert _categorise(-50.001) == ChangeCategory.large_negative

    def test_exactly_minus_50_is_not_large(self):
        # rules.md says "< -50%", so -50.0 is not large_negative
        assert _categorise(-50.0) != ChangeCategory.large_negative
