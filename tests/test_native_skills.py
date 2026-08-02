"""
Tests for the three native skills against the committed simulation database.

These are integration tests: they run each skill's full path (validation →
query → analysis → formatting) against ``data/simulation.db``, which is
committed to the repository and regenerated deterministically with
``random.seed(42)`` (see scripts/create_database.py).  Period 2519 is used
throughout because the 2025 data guarantees a full history window before it.

If the database file is absent (e.g. a stripped-down checkout) the whole
module is skipped rather than failed — the skills' *logic* is still covered
by the pure-function tests below the integration classes.
"""

import pytest

from data.db_fetcher import DB_PATH
from skills import AnonView, SkillContext, get_registry
from skills.native.metric_history import _analyse

# Skip every test in this module when the simulation DB is not present.
pytestmark = pytest.mark.skipif(
    not DB_PATH.exists(), reason="data/simulation.db not present in this checkout"
)

# A period comfortably inside the 2025 dataset with 18+ weeks of history.
PERIOD = 2519


@pytest.fixture()
def registry():
    return get_registry()


@pytest.fixture()
def ctx():
    """Default Phase 1 context: identity anonymisation, clock-free period."""
    return SkillContext(prod_period=PERIOD)


class TestMetricHistory:
    def test_happy_path(self, registry, ctx):
        skill = registry.get("metric_history")
        args = skill.validate_args(
            {"company": "Babyfun", "metric": "wrmsle", "weeks": 8}
        )
        result = skill.run(args, ctx)

        assert result.ok, result.error
        # The window ends at the context's production period...
        assert str(PERIOD) in result.content
        # ...and the analysis payload carries the full series for traces.
        assert len(result.data["series"]) == 8
        assert result.data["company"] == "Babyfun"
        # The current-period marker must be present exactly once.
        assert result.content.count("◀ current") == 1

    def test_explicit_period_overrides_context(self, registry, ctx):
        skill = registry.get("metric_history")
        args = skill.validate_args(
            {"company": "Babyfun", "metric": "toys_sold", "weeks": 4, "period": 2510}
        )
        result = skill.run(args, ctx)
        assert result.ok
        # Last series entry is the explicitly requested period, not the
        # context default.
        assert result.data["series"][-1]["period"] == 2510

    def test_unknown_company_fails_cleanly(self, registry, ctx):
        skill = registry.get("metric_history")
        args = skill.validate_args(
            {"company": "Nonexistent", "metric": "wrmsle", "weeks": 4}
        )
        result = skill.run(args, ctx)
        # Structured failure, not an exception — the Phase 2 LLM must be able
        # to read the error and correct itself.
        assert not result.ok
        assert "Nonexistent" in result.error

    def test_invalid_metric_rejected_by_schema_bounds(self, registry, ctx):
        # weeks outside [2, 52] is a schema violation (ge/le on the field).
        skill = registry.get("metric_history")
        with pytest.raises(Exception):  # pydantic.ValidationError
            skill.validate_args({"company": "Babyfun", "metric": "wrmsle", "weeks": 1})

    def test_unknown_metric_fails_at_runtime_check(self, registry, ctx):
        # The metric enum lives in the JSON schema; the string type passes
        # Pydantic, so the run()-level guard must catch it.
        skill = registry.get("metric_history")
        args = skill.validate_args(
            {"company": "Babyfun", "metric": "not_a_metric", "weeks": 4}
        )
        result = skill.run(args, ctx)
        assert not result.ok
        assert "not_a_metric" in result.error

    def test_alias_arguments_are_translated(self, registry):
        # Simulate Phase 2: the LLM passes an alias; the skill must resolve
        # it to the real DB name via ctx.anon and alias the output again.
        anon_ctx = SkillContext(
            prod_period=PERIOD, anon=AnonView({"Babyfun": "AmberFalcon"})
        )
        skill = registry.get("metric_history")
        args = skill.validate_args(
            {"company": "AmberFalcon", "metric": "wrmsle", "weeks": 4}
        )
        result = skill.run(args, anon_ctx)
        assert result.ok, result.error
        # Prompt-visible content shows the alias (LLM-safe)...
        assert "AmberFalcon" in result.content
        assert "Babyfun" not in result.content
        # ...while the trace payload records the real name (audit convention).
        assert result.data["company"] == "Babyfun"


class TestPeriodComparison:
    def test_happy_path_all_companies(self, registry, ctx):
        skill = registry.get("period_comparison")
        args = skill.validate_args({"period_a": 2510, "period_b": PERIOD})
        result = skill.run(args, ctx)

        assert result.ok, result.error
        # Both companies from the simulation dataset should be compared.
        assert "Babyfun" in result.content
        assert "Happybaby" in result.content
        # Every metric row appears per company (5 metrics × 2 companies).
        assert result.content.count("wrmsle") >= 2

    def test_single_company_filter(self, registry, ctx):
        skill = registry.get("period_comparison")
        args = skill.validate_args(
            {"period_a": 2510, "period_b": PERIOD, "company": "Happybaby"}
        )
        result = skill.run(args, ctx)
        assert result.ok
        assert "Happybaby" in result.content
        assert "Babyfun" not in result.content
        assert list(result.data["companies"]) == ["Happybaby"]

    def test_missing_period_reports_which_one(self, registry, ctx):
        skill = registry.get("period_comparison")
        # 9901 (2099 week 1) is far outside the dataset.
        args = skill.validate_args({"period_a": 2510, "period_b": 9901})
        result = skill.run(args, ctx)
        assert not result.ok
        # The error names the missing period specifically, so a mistyped
        # YYWW is immediately diagnosable.
        assert "9901" in result.error

    def test_pct_diff_matches_manual_computation(self, registry, ctx):
        skill = registry.get("period_comparison")
        args = skill.validate_args(
            {"period_a": 2510, "period_b": PERIOD, "company": "Babyfun"}
        )
        result = skill.run(args, ctx)
        assert result.ok
        wrmsle = result.data["companies"]["Babyfun"]["wrmsle"]
        expected = round((wrmsle["b"] - wrmsle["a"]) / abs(wrmsle["a"]) * 100, 2)
        assert wrmsle["pct_diff"] == expected


class TestConditionDrilldown:
    def test_all_conditions(self, registry, ctx):
        skill = registry.get("condition_drilldown")
        args = skill.validate_args({"company": "Babyfun", "condition": "all"})
        result = skill.run(args, ctx)

        assert result.ok, result.error
        # All four condition blocks must be present.
        for header in ("CONDITION 1", "CONDITION 2", "CONDITION 3", "CONDITION 4"):
            assert header in result.content
        # The deterministic colour is surfaced in the header line.
        assert "deterministic colour:" in result.content

    def test_single_condition(self, registry, ctx):
        skill = registry.get("condition_drilldown")
        args = skill.validate_args({"company": "Happybaby", "condition": "c2"})
        result = skill.run(args, ctx)
        assert result.ok
        assert "CONDITION 2" in result.content
        # Only the requested block is rendered.
        assert "CONDITION 1" not in result.content
        assert "UK market change" in result.content

    def test_colour_matches_python_rag_engine(self, registry, ctx):
        # The drilldown must agree with compute_rag by construction — verify
        # by re-running the engine independently.
        import config
        from agent.rag import compute_rag
        from data.change import compute_period_change
        from data.db_fetcher import fetch_production_data
        from data.stats import fetch_statistical_assessment
        from data.trend import compute_market_trend

        data = fetch_production_data(prod_period=PERIOD)
        stats = fetch_statistical_assessment(
            weeks=config.STAT_WEEKS, prod_period=PERIOD
        )
        rag = compute_rag(
            stats, compute_period_change(data), compute_market_trend(data)
        )
        expected = {r.company: r.color.value for r in rag.results}

        skill = registry.get("condition_drilldown")
        for company, color in expected.items():
            args = skill.validate_args({"company": company, "condition": "all"})
            result = skill.run(args, ctx)
            assert result.ok
            assert result.data["color"] == color

    def test_unknown_company_fails_cleanly(self, registry, ctx):
        skill = registry.get("condition_drilldown")
        args = skill.validate_args({"company": "Ghost", "condition": "all"})
        result = skill.run(args, ctx)
        assert not result.ok
        assert "Ghost" in result.error


class TestAnalyseHelper:
    """Pure-function tests for metric_history._analyse (no DB required)."""

    def test_upward_drift_detected(self):
        # Second half clearly above first half → upward drift.
        series = [(1, 1.0), (2, 1.0), (3, 1.0), (4, 2.0), (5, 2.0), (6, 2.0)]
        a = _analyse(series)
        assert a["drift"] == "upward drift"

    def test_no_drift_on_flat_series(self):
        series = [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)]
        a = _analyse(series)
        assert a["drift"] == "no material drift"
        assert a["streak_direction"] == "flat"
        assert a["streak_weeks"] == 0

    def test_short_window_is_indeterminate(self):
        series = [(1, 1.0), (2, 5.0)]
        a = _analyse(series)
        assert a["drift"] == "window too short to assess drift"

    def test_end_streak_counts_consecutive_moves(self):
        # Last three steps all rising → streak of 3, even after an earlier fall.
        series = [(1, 5.0), (2, 4.0), (3, 4.5), (4, 5.0), (5, 5.5)]
        a = _analyse(series)
        assert a["streak_direction"] == "rising"
        assert a["streak_weeks"] == 3

    def test_streak_broken_by_direction_change(self):
        series = [(1, 1.0), (2, 2.0), (3, 1.5)]
        a = _analyse(series)
        assert a["streak_direction"] == "falling"
        assert a["streak_weeks"] == 1
