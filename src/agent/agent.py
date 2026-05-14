import os
import textwrap
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from agent.rag import RAGAssessment, RAGColor, compute_rag
from data.change import PeriodChangeAssessment, compute_period_change
from data.db_fetcher import ProductionData, fetch_production_data
from data.stats import StatisticalAssessment, fetch_statistical_assessment
from data.trend import MarketTrendAssessment, compute_market_trend

_MODEL = "gpt-4o-mini"
_RULES_PATH = Path(__file__).parent / "rules.md"
_STAT_WEEKS = 26

_RAG_EMOJI = {
    RAGColor.green: "🟢",
    RAGColor.yellow: "🟡",
    RAGColor.special_yellow: "🟡*",
    RAGColor.red: "🔴",
}


@dataclass
class AgentState:
    data: ProductionData
    stats: StatisticalAssessment
    changes: PeriodChangeAssessment
    trend: MarketTrendAssessment
    rag: RAGAssessment
    narrative: str = ""


class ModellingAgent:
    """Observe → Think → Act agent for weekly modelling results review.

    All assessment calculations are performed deterministically in Python.
    The LLM acts as an analyst eyeballing the finished results and writing
    a plain-language narrative — it does not perform any computation.
    """

    def __init__(self) -> None:
        self._client = OpenAI(api_key=os.environ["OPEN_AI_API_KEY"])
        self._rules = _RULES_PATH.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Observe — collect all pre-computed assessments
    # ------------------------------------------------------------------

    def observe(self) -> AgentState:
        data = fetch_production_data()
        stats = fetch_statistical_assessment(weeks=_STAT_WEEKS)
        changes = compute_period_change(data)
        trend = compute_market_trend(data)
        rag = compute_rag(stats, changes, trend)
        return AgentState(data=data, stats=stats, changes=changes, trend=trend, rag=rag)

    # ------------------------------------------------------------------
    # Think — LLM narrates the pre-computed results
    # ------------------------------------------------------------------

    def think(self, state: AgentState) -> str:
        prompt = _build_prompt(state)
        response = self._client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Act — print the report
    # ------------------------------------------------------------------

    def act(self, state: AgentState) -> None:
        prod = state.rag.prod_period
        print(f"\n{'=' * 64}")
        print(f"  Production Period {prod} — Modelling Results Review")
        print(f"{'=' * 64}")

        print("\n── RAG Status ──")
        for r in state.rag.results:
            symbol = _RAG_EMOJI.get(r.color, r.color.value.upper())
            print(f"  {r.company:12s}  {symbol}  {r.color.value.upper()}")
            print(f"               {r.justification}")

        print("\n── Analyst Narrative ──")
        print(state.narrative)
        print(f"{'=' * 64}\n")

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------

    def run(self) -> str:
        state = self.observe()
        state.narrative = self.think(state)
        self.act(state)
        return state.narrative


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------

_SYSTEM_PROMPT = textwrap.dedent("""\
    You are a senior data analyst reviewing weekly toy sales modelling results.
    All calculations have already been performed for you — do NOT recompute anything.
    Your sole job is to write a concise, professional narrative (bullet points) that
    explains what the pre-computed results mean and whether the results should be
    accepted, reviewed, or rejected.

    Structure your response as:
    1. Market Trend — one or two sentences on whether modelling followed the market.
    2. Statistical Health — brief comment per company on range and direction labels.
    3. Period-on-Period Changes — highlight any notable shifts.
    4. Data Quality — comment on input_data_share.
    5. Verdict — restate the RAG colour for each company with a one-line reason.

    Be concise. Do not repeat raw numbers unless they are essential for clarity.
""")


def _fmt_rag(rag: RAGAssessment) -> str:
    lines = ["RAG STATUS (pre-computed):"]
    for r in rag.results:
        lines.append(f"  {r.company}: {r.color.value.upper()}")
        lines.append(f"    Justification : {r.justification}")
        lines.append(f"    C1 stat range : {'✓' if r.stat_range_condition.met else '✗'} {r.stat_range_condition.reason}")
        lines.append(f"    C2 mkt trend  : {'✓' if r.market_trend_condition.met else '✗'} {r.market_trend_condition.reason}")
        lines.append(f"    C3 rel change : {'✓' if r.relative_change_condition.met else '✗'} {r.relative_change_condition.reason}")
        lines.append(f"    C4 data share : {'✓' if r.data_share_condition.met else '✗'} {r.data_share_condition.reason}")
    return "\n".join(lines)


def _fmt_stats(stats: StatisticalAssessment) -> str:
    lines = [f"STATISTICAL ASSESSMENT (baseline: last {stats.weeks_analysed} weeks):"]
    for a in stats.assessments:
        lines.append(f"  {a.company}:")
        for name in ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"):
            m = getattr(a, name)
            lines.append(
                f"    {name:20s} value={m.value:>8.4f}  mean={m.mean:>8.4f}  "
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
            f"→ verdict: {r.verdict.value.upper()}"
        )
    return "\n".join(lines)


def _build_prompt(state: AgentState) -> str:
    return "\n\n".join([
        _fmt_rag(state.rag),
        _fmt_trend(state.trend),
        _fmt_stats(state.stats),
        _fmt_changes(state.changes),
        "Please write the analyst narrative based solely on the pre-computed data above.",
    ])
