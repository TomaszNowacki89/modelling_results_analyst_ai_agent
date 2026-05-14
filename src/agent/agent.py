import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from agent.rag import RAGAssessment, RAGColor, compute_rag
from data.change import PeriodChangeAssessment, compute_period_change
from data.db_fetcher import ProductionData, fetch_production_data
from data.rag_audit import log_rag_run
from data.stats import StatisticalAssessment, fetch_statistical_assessment
from data.trend import MarketTrendAssessment, compute_market_trend

_MODEL = "gpt-4o-mini"
_RULES_PATH = Path(__file__).parent / "rules.md"
_STAT_WEEKS = 26

_RAG_SYMBOL = {
    RAGColor.green: "🟢 GREEN",
    RAGColor.yellow: "🟡 YELLOW",
    RAGColor.special_yellow: "🟡 SPECIAL YELLOW",
    RAGColor.red: "🔴 RED",
}


# ------------------------------------------------------------------
# Structured output models for the LLM decision
# ------------------------------------------------------------------

class LLMConditions(BaseModel):
    condition_1_stat_range_met: bool
    condition_2_market_trend_met: bool
    condition_3_relative_change_met: bool
    condition_4_data_share_met: bool


class LLMCompanyVerdict(BaseModel):
    company: str
    conditions: LLMConditions
    color: RAGColor
    justification: str


class LLMDecision(BaseModel):
    verdicts: list[LLMCompanyVerdict]
    narrative: str


# ------------------------------------------------------------------
# Agent state
# ------------------------------------------------------------------

@dataclass
class AgentState:
    data: ProductionData
    stats: StatisticalAssessment
    changes: PeriodChangeAssessment
    trend: MarketTrendAssessment
    python_rag: RAGAssessment
    llm_decision: LLMDecision = field(default=None)


# ------------------------------------------------------------------
# Agent
# ------------------------------------------------------------------

class ModellingAgent:
    """Observe → Think → Act agent for weekly modelling results review.

    The LLM reads all pre-computed metrics and the acceptance rules, then
    assigns the RAG colour for each company and writes a narrative.
    The Python RAG engine (rag.py) runs silently as a cross-check and every
    run is logged to data/rag_audit.db for future learning.
    """

    def __init__(self) -> None:
        self._client = OpenAI(api_key=os.environ["OPEN_AI_API_KEY"])
        self._rules = _RULES_PATH.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Observe
    # ------------------------------------------------------------------

    def observe(self) -> AgentState:
        data = fetch_production_data()
        stats = fetch_statistical_assessment(weeks=_STAT_WEEKS)
        changes = compute_period_change(data)
        trend = compute_market_trend(data)
        python_rag = compute_rag(stats, changes, trend)
        return AgentState(
            data=data,
            stats=stats,
            changes=changes,
            trend=trend,
            python_rag=python_rag,
        )

    # ------------------------------------------------------------------
    # Think — LLM applies the rules and decides the colour
    # ------------------------------------------------------------------

    def think(self, state: AgentState) -> LLMDecision:
        prompt = _build_prompt(state, self._rules)
        completion = self._client.beta.chat.completions.parse(
            model=_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            response_format=LLMDecision,
            temperature=0,
        )
        return completion.choices[0].message.parsed

    # ------------------------------------------------------------------
    # Act — display LLM verdict, log audit comparison
    # ------------------------------------------------------------------

    def act(self, state: AgentState) -> None:
        decision = state.llm_decision
        prod = state.python_rag.prod_period

        print(f"\n{'=' * 64}")
        print(f"  Production Period {prod} — Modelling Results Review")
        print(f"{'=' * 64}")

        print("\n── RAG Verdict (LLM) ──")
        for v in decision.verdicts:
            print(f"  {v.company:12s}  {_RAG_SYMBOL.get(v.color, v.color.value.upper())}")
            print(f"               {v.justification}")

        print("\n── Python Cross-check ──")
        for r in state.python_rag.results:
            symbol = _RAG_SYMBOL.get(r.color, r.color.value.upper())
            print(f"  {r.company:12s}  {symbol}")

        print("\n── Analyst Narrative ──")
        print(decision.narrative)
        print(f"{'=' * 64}\n")

        # Log LLM vs Python for future learning
        llm_rows = [
            {
                "company": v.company,
                "color": v.color.value,
                "justification": v.justification,
                "conditions": {
                    "c1": v.conditions.condition_1_stat_range_met,
                    "c2": v.conditions.condition_2_market_trend_met,
                    "c3": v.conditions.condition_3_relative_change_met,
                    "c4": v.conditions.condition_4_data_share_met,
                },
            }
            for v in decision.verdicts
        ]
        python_rows = [
            {
                "company": r.company,
                "color": r.color.value,
                "justification": r.justification,
                "conditions": {
                    "c1": r.stat_range_condition.met,
                    "c2": r.market_trend_condition.met,
                    "c3": r.relative_change_condition.met,
                    "c4": r.data_share_condition.met,
                },
            }
            for r in state.python_rag.results
        ]
        log_rag_run(prod, llm_rows, python_rows)

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------

    def run(self) -> LLMDecision:
        state = self.observe()
        state.llm_decision = self.think(state)
        self.act(state)
        return state.llm_decision


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------

_SYSTEM_PROMPT = textwrap.dedent("""\
    You are a senior data analyst reviewing weekly toy sales modelling results.
    All metrics have been pre-computed for you. Your job is to:
      1. Apply the RAG rules provided to assign a colour (green, yellow,
         special_yellow, or red) to each company.
      2. For each company assess all four conditions as true or false.
      3. Write a concise analyst narrative covering: market trend, statistical
         health, period-on-period changes, data quality, and final verdict.

    Apply the rules exactly as written. Do not invent new criteria.
    Temperature is 0 — be consistent and precise.
""")


def _fmt_stats(stats: StatisticalAssessment) -> str:
    lines = [f"STATISTICAL ASSESSMENT (baseline: last {stats.weeks_analysed} weeks):"]
    for a in stats.assessments:
        lines.append(f"  {a.company}:")
        for name in ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"):
            m = getattr(a, name)
            lines.append(
                f"    {name:20s} value={m.value:>8.4f}  mean={m.mean:>8.4f}  "
                f"1σ=[{m.range_1_lower:.4f},{m.range_1_upper:.4f}]  "
                f"2σ=[{m.range_2_lower:.4f},{m.range_2_upper:.4f}]  "
                f"range={m.range_category.value:<8}  dir={m.direction.value}"
            )
    return "\n".join(lines)


def _fmt_changes(changes: PeriodChangeAssessment) -> str:
    lines = ["PERIOD-ON-PERIOD CHANGES:"]
    for c in changes.assessments:
        lines.append(f"  {c.company}:")
        for name in ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"):
            m = getattr(c, name)
            lines.append(
                f"    {name:20s} {m.relative_change:>+7.1f}%  [{m.category.value}]"
                f"  ({m.previous_value:.4f} → {m.current_value:.4f})"
            )
    return "\n".join(lines)


def _fmt_trend(trend: MarketTrendAssessment) -> str:
    lines = [f"MARKET TREND (UK market change: {trend.market_change_pct:+.1f}%):"]
    for r in trend.results:
        lines.append(
            f"  {r.company}: modelling {r.modelling_change_pct:+.1f}%  "
            f"→ Rule 1 verdict: {r.verdict.value.upper()}"
        )
    return "\n".join(lines)


def _build_prompt(state: AgentState, rules: str) -> str:
    return "\n\n".join([
        "## Acceptance Rules\n" + rules,
        _fmt_trend(state.trend),
        _fmt_stats(state.stats),
        _fmt_changes(state.changes),
        "Apply the RAG rules above to assign a colour and conditions assessment "
        "for each company, then write the analyst narrative.",
    ])
