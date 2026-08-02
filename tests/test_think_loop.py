"""
Tests for the Phase 2 agentic think() loop in src/agent/agent.py.

The Anthropic client is replaced with a scripted fake, so these tests run
without an API key and without network access.  The fake returns a queue of
canned responses shaped like real SDK objects (content blocks with
.type/.name/.input/.id, plus a .usage), and records every request's kwargs
so assertions can inspect tool lists, tool_choice, and message growth.

All agents are constructed with dry_run=True so no logging databases are
written; the simulation database is still needed for observe().
"""

import pytest

import config
from data.db_fetcher import DB_PATH

pytestmark = pytest.mark.skipif(
    not DB_PATH.exists(), reason="data/simulation.db not present in this checkout"
)

PERIOD = 2519


# ---------------------------------------------------------------------------
# Fake Anthropic client machinery
# ---------------------------------------------------------------------------


class FakeUsage:
    """Mimics response.usage with fixed small token counts."""

    def __init__(self):
        self.input_tokens = 1000
        self.output_tokens = 200
        self.cache_read_input_tokens = 0
        self.cache_creation_input_tokens = 0


class FakeToolUse:
    """Mimics a tool_use content block."""

    type = "tool_use"

    def __init__(self, name: str, tool_input: dict, block_id: str = "tu_1"):
        self.name = name
        self.input = tool_input
        self.id = block_id


class FakeResponse:
    def __init__(self, blocks):
        self.content = blocks
        self.usage = FakeUsage()


class FakeMessages:
    """Pops one scripted response per create() call and records the kwargs."""

    def __init__(self, script):
        self._script = list(script)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._script:
            raise AssertionError("FakeClient script exhausted — unexpected LLM call")
        item = self._script.pop(0)
        # A callable script entry lets a test compute the response from the
        # request (e.g. behave differently once tool_choice is forced).
        return item(kwargs) if callable(item) else item


class FakeClient:
    def __init__(self, script):
        self.messages = FakeMessages(script)


def _valid_decision_input(companies):
    """Build a schema-valid submit_rag_decision tool input for the companies.

    The think() prompt is anonymised, so in a real loop the LLM would answer
    with aliases — but since AgentState.anon_mapping is what deanonymises the
    result, passing real names through an identity-free mapping also works
    when we blank the mapping in the test setup.
    """
    return {
        "verdicts": [
            {
                "company": c,
                "conditions": {
                    "condition_1_stat_range_met": True,
                    "condition_2_market_trend_met": True,
                    "condition_3_relative_change_met": True,
                    "condition_4_data_share_met": True,
                },
                "color": "green",
                "justification": "All conditions met.",
            }
            for c in companies
        ],
        "narrative": "Test narrative.",
        "client_narrative": "Everything looks stable this week.",
    }


@pytest.fixture()
def make_agent(monkeypatch):
    """Factory: build a dry-run ModellingAgent with a scripted fake client.

    The API key env var is set to a dummy value so __init__ doesn't KeyError;
    the real client it constructs is immediately replaced with the fake.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    # Ensure no spend cap interferes unless a test sets one explicitly.
    monkeypatch.delenv("ANTHROPIC_SPEND_CAP_USD", raising=False)

    from agent.agent import ModellingAgent

    def _make(script, use_skills):
        agent = ModellingAgent(dry_run=True, use_skills=use_skills)
        agent._client = FakeClient(script)
        return agent

    return _make


def _observed_state(agent):
    """Run observe() and neutralise anonymisation for simpler assertions.

    With an empty anon_mapping, anonymise()/deanonymise() are no-ops, so the
    canned decision can use real company names directly.
    """
    state = agent.observe(period=PERIOD)
    state.anon_mapping = {}
    return state


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSkillsDisabled:
    def test_single_forced_call_matches_pre_phase2_behaviour(self, make_agent):
        # With skills off, the loop must collapse to exactly one call with
        # tool_choice forced to submit_rag_decision and no skill tools.
        agent = make_agent(script=[None], use_skills=False)
        state = _observed_state(agent)
        companies = [r.company for r in state.python_rag.results]

        agent._client.messages._script = [
            FakeResponse(
                [FakeToolUse("submit_rag_decision", _valid_decision_input(companies))]
            )
        ]
        decision = agent.think(state)

        calls = agent._client.messages.calls
        assert len(calls) == 1
        assert calls[0]["tool_choice"] == {
            "type": "tool",
            "name": "submit_rag_decision",
        }
        # Only the verdict tool is offered — no skills leak into a plain run.
        assert [t["name"] for t in calls[0]["tools"]] == ["submit_rag_decision"]
        assert calls[0]["model"] == config.THINK_MODEL
        assert len(decision.verdicts) == len(companies)
        assert state.skills_used == []


class TestSkillsEnabled:
    def test_skill_call_then_verdict(self, make_agent):
        # Turn 1: the LLM investigates via metric_history.
        # Turn 2: it submits the verdict.  The loop must execute the skill,
        # append the tool_result, and record the skill in skills_used.
        agent = make_agent(script=[], use_skills=True)
        state = _observed_state(agent)
        companies = [r.company for r in state.python_rag.results]

        agent._client.messages._script = [
            FakeResponse(
                [
                    FakeToolUse(
                        "metric_history",
                        {"company": companies[0], "metric": "wrmsle", "weeks": 6},
                        block_id="tu_skill_1",
                    )
                ]
            ),
            FakeResponse(
                [FakeToolUse("submit_rag_decision", _valid_decision_input(companies))]
            ),
        ]
        decision = agent.think(state)

        calls = agent._client.messages.calls
        assert len(calls) == 2
        # First call: free tool choice ("any"), skills + verdict tool offered.
        assert calls[0]["tool_choice"] == {"type": "any"}
        offered = [t["name"] for t in calls[0]["tools"]]
        assert "metric_history" in offered
        assert offered[-1] == "submit_rag_decision"  # verdict tool is last
        # Second call: conversation grew by assistant turn + tool_result.
        assert len(calls[1]["messages"]) == 3
        tool_result = calls[1]["messages"][2]["content"][0]
        assert tool_result["type"] == "tool_result"
        assert tool_result["tool_use_id"] == "tu_skill_1"
        assert tool_result["is_error"] is False
        # The skill genuinely ran: its formatted output is in the result.
        assert "METRIC HISTORY" in tool_result["content"]
        assert state.skills_used == ["metric_history"]
        assert len(decision.verdicts) == len(companies)
        # Two LLM calls were priced and accumulated.
        assert state.run_cost_usd > 0

    def test_failed_skill_returns_is_error_result(self, make_agent):
        # A skill-level failure (unknown company) must come back as an
        # is_error tool_result — not an exception — so the LLM can recover.
        agent = make_agent(script=[], use_skills=True)
        state = _observed_state(agent)
        companies = [r.company for r in state.python_rag.results]

        agent._client.messages._script = [
            FakeResponse(
                [
                    FakeToolUse(
                        "metric_history",
                        {"company": "Nonexistent", "metric": "wrmsle", "weeks": 6},
                    )
                ]
            ),
            FakeResponse(
                [FakeToolUse("submit_rag_decision", _valid_decision_input(companies))]
            ),
        ]
        agent.think(state)

        tool_result = agent._client.messages.calls[1]["messages"][2]["content"][0]
        assert tool_result["is_error"] is True
        assert "Nonexistent" in tool_result["content"]
        # Failed attempts still count as invocations (they consumed a turn).
        assert state.skills_used == ["metric_history"]

    def test_turn_budget_forces_final_verdict(self, make_agent):
        # The LLM keeps calling skills; after SKILL_MAX_TURNS the loop must
        # force tool_choice to submit_rag_decision.  The callable script
        # entry submits only once forced, proving the force actually lands.
        agent = make_agent(script=[], use_skills=True)
        state = _observed_state(agent)
        companies = [r.company for r in state.python_rag.results]

        def scripted(kwargs):
            if kwargs["tool_choice"] == {"type": "any"}:
                return FakeResponse(
                    [
                        FakeToolUse(
                            "metric_history",
                            {"company": companies[0], "metric": "wrmsle", "weeks": 4},
                        )
                    ]
                )
            return FakeResponse(
                [FakeToolUse("submit_rag_decision", _valid_decision_input(companies))]
            )

        # Enough entries for max_turns skill calls + the forced final call.
        agent._client.messages._script = [scripted] * (config.SKILL_MAX_TURNS + 1)
        agent.think(state)

        calls = agent._client.messages.calls
        assert len(calls) == config.SKILL_MAX_TURNS + 1
        assert calls[-1]["tool_choice"] == {
            "type": "tool",
            "name": "submit_rag_decision",
        }
        assert len(state.skills_used) == config.SKILL_MAX_TURNS

    def test_spend_cap_forces_final_verdict(self, make_agent, monkeypatch):
        # A tiny spend cap means the FIRST loop iteration already exceeds it
        # after pricing... but the check happens before each call, so: call 1
        # runs free (cost 0 at check time), executes a skill; call 2 sees the
        # accumulated cost over the cap and is forced to submit.
        monkeypatch.setenv("ANTHROPIC_SPEND_CAP_USD", "0.000001")
        agent = make_agent(script=[], use_skills=True)
        state = _observed_state(agent)
        companies = [r.company for r in state.python_rag.results]

        def scripted(kwargs):
            if kwargs["tool_choice"] == {"type": "any"}:
                return FakeResponse(
                    [
                        FakeToolUse(
                            "metric_history",
                            {"company": companies[0], "metric": "wrmsle", "weeks": 4},
                        )
                    ]
                )
            return FakeResponse(
                [FakeToolUse("submit_rag_decision", _valid_decision_input(companies))]
            )

        agent._client.messages._script = [scripted] * 3
        agent.think(state)

        calls = agent._client.messages.calls
        # One investigation turn, then the cap kicks in: 2 calls total.
        assert len(calls) == 2
        assert calls[1]["tool_choice"] == {
            "type": "tool",
            "name": "submit_rag_decision",
        }

    def test_schema_failure_retries_then_succeeds(self, make_agent):
        # An invalid verdict payload must be retried (same messages) without
        # consuming the skill-turn budget, preserving pre-Phase-2 behaviour.
        agent = make_agent(script=[], use_skills=True)
        state = _observed_state(agent)
        companies = [r.company for r in state.python_rag.results]

        agent._client.messages._script = [
            FakeResponse([FakeToolUse("submit_rag_decision", {"verdicts": "garbage"})]),
            FakeResponse(
                [FakeToolUse("submit_rag_decision", _valid_decision_input(companies))]
            ),
        ]
        decision = agent.think(state)

        calls = agent._client.messages.calls
        assert len(calls) == 2
        # Retry re-sent the same single-user-message conversation.
        assert len(calls[1]["messages"]) == 1
        assert len(decision.verdicts) == len(companies)


class TestPerModelPricing:
    def test_compute_call_cost_uses_model_rates(self):
        # 1M non-cached input tokens on each model should cost exactly the
        # model's input rate.
        sonnet = config.compute_call_cost("claude-sonnet-4-6", 1_000_000, 0)
        haiku = config.compute_call_cost("claude-haiku-4-5-20251001", 1_000_000, 0)
        assert sonnet == config.MODEL_PRICING["claude-sonnet-4-6"]["input"]
        assert haiku == config.MODEL_PRICING["claude-haiku-4-5-20251001"]["input"]

    def test_cache_multipliers(self):
        rates = config.MODEL_PRICING["claude-sonnet-4-6"]
        # Cache reads bill at ~10% of input; 5-minute-TTL writes at 1.25x.
        assert rates["cache_read"] == pytest.approx(rates["input"] * 0.10)
        assert rates["cache_write"] == pytest.approx(rates["input"] * 1.25)

    def test_unknown_model_falls_back_to_most_expensive(self):
        # Unknown model IDs must err high (Sonnet rates), never under-report.
        unknown = config.compute_call_cost("some-future-model", 1_000_000, 0)
        assert unknown == config.MODEL_PRICING["claude-sonnet-4-6"]["input"]


class TestSkillsUsedPersistence:
    def test_rag_audit_stores_skills_used_json(self, tmp_path):
        import json
        import sqlite3

        from data.rag_audit import log_rag_run

        db = tmp_path / "audit.db"
        row = {
            "company": "Babyfun",
            "color": "green",
            "justification": "ok",
            "conditions": {"c1": True, "c2": True, "c3": True, "c4": True},
        }
        # One skills-assisted run and one plain run.
        log_rag_run(2519, [row], [row], db_path=db, skills_used=["metric_history"])
        log_rag_run(2520, [row], [row], db_path=db)

        with sqlite3.connect(db) as conn:
            rows = conn.execute(
                "SELECT prod_period, skills_used FROM rag_audit ORDER BY prod_period"
            ).fetchall()
        assert json.loads(rows[0][1]) == ["metric_history"]
        # Plain runs store NULL, not "[]", so segmentation can use IS NULL.
        assert rows[1][1] is None


class TestLeaderboardSegmentation:
    def test_agreement_segments_by_skills_used(self):
        from data.leaderboard import _build_agreement

        audit = [
            {"agreed": 1, "skills_used": '["metric_history"]'},
            {"agreed": 0, "skills_used": '["condition_drilldown"]'},
            {"agreed": 1, "skills_used": None},
            {"agreed": 1, "skills_used": None},
        ]
        stats = _build_agreement(audit, human=[])
        assert stats.llm_python_rate == 75.0
        assert stats.skills_total == 2 and stats.skills_rate == 50.0
        assert stats.plain_total == 2 and stats.plain_rate == 100.0

    def test_segments_none_when_no_skills_rows(self):
        from data.leaderboard import _build_agreement

        audit = [{"agreed": 1, "skills_used": None}]
        stats = _build_agreement(audit, human=[])
        # No skills-assisted rows → the segment is "no data", not 0%.
        assert stats.skills_total is None
        assert stats.skills_rate is None
        assert stats.plain_total == 1
