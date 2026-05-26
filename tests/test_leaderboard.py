"""
Unit tests for leaderboard.py pure-Python builder functions.

Covers _build_colour_distribution and _build_agreement — the two functions
called out in Backlog #9 — plus _rate as a shared helper.
"""

import pytest

from data.leaderboard import (
    _build_agreement,
    _build_colour_distribution,
    _rate,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _audit(llm_color: str, python_color: str, agreed: int | None = None) -> dict:
    """Build a minimal rag_audit row dict."""
    if agreed is None:
        agreed = int(llm_color == python_color)
    return {
        "llm_color":         llm_color,
        "python_color":      python_color,
        "agreed":            agreed,
        "llm_conditions":    "{}",
        "python_conditions": "{}",
        "prod_period":       2525,
        "company":           "Testco",
    }


def _human(llm_color: str, human_color: str, python_color: str = "green") -> dict:
    """Build a minimal human_reviews row dict."""
    return {
        "llm_color":         llm_color,
        "human_color":       human_color,
        "python_color":      python_color,
        "agrees_with_llm":   int(human_color == llm_color),
        "agrees_with_python": int(human_color == python_color),
        "override":          int(human_color != llm_color),
        "confidence":        4,
        "prod_period":       2525,
        "session_id":        "abc123",
        "company":           "Testco",
    }


# ---------------------------------------------------------------------------
# _rate
# ---------------------------------------------------------------------------

class TestRate:
    def test_normal(self):
        assert _rate(17, 20) == 85.0

    def test_zero_denominator(self):
        assert _rate(0, 0) == 0.0

    def test_zero_numerator(self):
        assert _rate(0, 10) == 0.0

    def test_full_agreement(self):
        assert _rate(5, 5) == 100.0

    def test_rounding(self):
        # 1/3 = 33.333... → rounded to 1 d.p.
        assert _rate(1, 3) == 33.3


# ---------------------------------------------------------------------------
# _build_colour_distribution
# ---------------------------------------------------------------------------

class TestBuildColourDistribution:
    def test_empty_audit(self):
        dist = _build_colour_distribution([])
        assert len(dist) == 4
        for entry in dist:
            assert entry.count == 0
            assert entry.pct == 0.0

    def test_canonical_colour_order(self):
        dist = _build_colour_distribution([])
        assert [e.color for e in dist] == ["green", "yellow", "special_yellow", "red"]

    def test_single_green(self):
        dist = _build_colour_distribution([_audit("green", "green")])
        green = next(e for e in dist if e.color == "green")
        assert green.count == 1
        assert green.pct == 100.0

    def test_mixed_colours(self):
        rows = [
            _audit("green", "green"),
            _audit("green", "yellow"),
            _audit("yellow", "yellow"),
            _audit("red", "red"),
        ]
        dist = _build_colour_distribution(rows)
        by_color = {e.color: e for e in dist}
        assert by_color["green"].count == 2
        assert by_color["yellow"].count == 1
        assert by_color["red"].count == 1
        assert by_color["special_yellow"].count == 0
        assert by_color["green"].pct == 50.0

    def test_all_special_yellow(self):
        rows = [_audit("special_yellow", "special_yellow") for _ in range(3)]
        dist = _build_colour_distribution(rows)
        sy = next(e for e in dist if e.color == "special_yellow")
        assert sy.count == 3
        assert sy.pct == 100.0

    def test_unknown_colour_does_not_crash(self):
        """Unknown colours are counted in the raw dict but not in canonical output."""
        row = _audit("green", "green")
        row["llm_color"] = "purple"  # not in _COLORS
        dist = _build_colour_distribution([row])
        total = sum(e.count for e in dist)
        # purple goes into a separate key; the four canonical colours sum to 0
        assert total == 0


# ---------------------------------------------------------------------------
# _build_agreement
# ---------------------------------------------------------------------------

class TestBuildAgreement:
    def test_empty_returns_zero_rates(self):
        stats = _build_agreement([], [])
        assert stats.llm_python_total == 0
        assert stats.llm_python_agreed == 0
        assert stats.llm_python_rate == 0.0
        assert stats.human_llm_total is None
        assert stats.human_llm_rate is None
        assert stats.human_python_total is None
        assert stats.human_python_rate is None

    def test_full_llm_python_agreement(self):
        rows = [_audit("green", "green"), _audit("red", "red")]
        stats = _build_agreement(rows, [])
        assert stats.llm_python_total == 2
        assert stats.llm_python_agreed == 2
        assert stats.llm_python_rate == 100.0

    def test_partial_llm_python_agreement(self):
        rows = [
            _audit("green", "green"),   # agreed
            _audit("yellow", "red"),    # disagreed
            _audit("red", "red"),       # agreed
            _audit("green", "yellow"),  # disagreed
        ]
        stats = _build_agreement(rows, [])
        assert stats.llm_python_agreed == 2
        assert stats.llm_python_rate == 50.0

    def test_human_agreement_none_when_no_reviews(self):
        rows = [_audit("green", "green")]
        stats = _build_agreement(rows, [])
        assert stats.human_llm_total is None
        assert stats.human_llm_rate is None
        assert stats.human_python_total is None
        assert stats.human_python_rate is None

    def test_human_full_agreement_with_llm(self):
        audit = [_audit("green", "green")]
        human = [_human("green", "green")]
        stats = _build_agreement(audit, human)
        assert stats.human_llm_total == 1
        assert stats.human_llm_agreed == 1
        assert stats.human_llm_rate == 100.0

    def test_human_override_recorded(self):
        audit = [_audit("green", "green")]
        human = [_human("green", "yellow")]  # analyst changed green → yellow
        stats = _build_agreement(audit, human)
        assert stats.human_llm_agreed == 0
        assert stats.human_llm_rate == 0.0

    def test_human_mixed_agreement(self):
        audit = [_audit("green", "green"), _audit("red", "red")]
        human = [
            _human("green", "green"),   # agreed
            _human("red", "yellow"),    # overrode
        ]
        stats = _build_agreement(audit, human)
        assert stats.human_llm_agreed == 1
        assert stats.human_llm_rate == 50.0

    def test_human_python_agreement_tracked_separately(self):
        audit = [_audit("green", "green")]
        # Human agrees with LLM (green) but python said yellow → disagrees with python
        human = [_human("green", "green", python_color="yellow")]
        stats = _build_agreement(audit, human)
        assert stats.human_llm_rate == 100.0
        assert stats.human_python_rate == 0.0
