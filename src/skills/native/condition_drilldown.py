"""
Skill: condition_drilldown — the exact numbers behind a RAG condition verdict.

The weekly report says *that* a condition failed; this skill shows *why*,
with every number involved.  It re-runs the deterministic observe-phase
pipeline (the same pure functions ``ModellingAgent.observe()`` calls) for
the requested period and unpacks one condition — or all four — into the
underlying values, bands, and thresholds.

Because it reuses ``compute_rag`` verbatim, the drilldown can never drift
from the actual cross-check logic: it *is* the cross-check, re-narrated
with full detail.
"""

from pydantic import BaseModel, Field

import config
from agent.rag import compute_rag
from data.change import compute_period_change
from data.db_fetcher import fetch_production_data
from data.stats import fetch_statistical_assessment
from data.trend import compute_market_trend
from skills.base import Skill, SkillContext, SkillResult
from skills.registry import register_skill

# Which conditions may be requested; "all" expands to every one of them.
_VALID_CONDITIONS = ("c1", "c2", "c3", "c4", "all")

# Quality metrics inspected by C1/C4 — mirrors rag._QUALITY_METRICS (toys_sold
# is deliberately excluded from C1: it is a business output, not a quality
# signal; see the comment in rag.py).
_QUALITY_METRICS = ("wrmsle", "input_data_share", "wpse", "wpse_total")

# C3 additionally checks toys_sold, so the change scan covers all five.
_CHANGE_METRICS = ("toys_sold",) + _QUALITY_METRICS


class ConditionDrilldownArgs(BaseModel):
    """Validated arguments for the condition_drilldown skill."""

    company: str = Field(
        description="Company name exactly as it appears in the review."
    )
    condition: str = Field(
        default="all",
        description="Which condition to drill into: c1 (statistical range), "
        "c2 (market trend), c3 (relative change), c4 (data share context), "
        "or 'all' for the full breakdown.",
        json_schema_extra={"enum": list(_VALID_CONDITIONS)},
    )
    period: int | None = Field(
        default=None,
        description="YYWW period to analyse. Omit to use the production "
        "period under review.",
    )


@register_skill
class ConditionDrilldownSkill(Skill[ConditionDrilldownArgs]):
    """Explain exactly why a RAG condition passed or failed, with numbers."""

    name = "condition_drilldown"
    description = (
        "Show the full numeric evidence behind one RAG condition (or all "
        "four) for one company: per-metric values against their sigma bands "
        "for C1, the exact direction percentages for C2, every week-on-week "
        "change against the 50% threshold for C3, and the data-share value "
        "against both justification thresholds for C4 — plus the resulting "
        "deterministic colour. Use this when you need to verify a borderline "
        "condition call or explain precisely which metric caused a failure. "
        "The summary-level condition outcomes are already in the metrics you "
        "were given; call this only when the extra numeric detail matters."
    )
    input_schema = ConditionDrilldownArgs

    def run(self, args: ConditionDrilldownArgs, ctx: SkillContext) -> SkillResult:
        # Same defensive enum re-check pattern as metric_history — the JSON
        # schema enum only constrains schema-aware callers.
        if args.condition not in _VALID_CONDITIONS:
            return self.fail(
                summary=f"condition_drilldown rejected '{args.condition}'",
                error=f"Unknown condition '{args.condition}'. "
                f"Valid values: {', '.join(_VALID_CONDITIONS)}.",
            )

        company = ctx.anon.to_real(args.company)
        # Explicit argument wins over the context's period; both None means
        # the fetchers derive "current week - 1" themselves.
        period = args.period or ctx.prod_period

        # Re-run the deterministic observe pipeline for the requested period.
        # These are the exact functions observe() calls, with the same
        # STAT_WEEKS baseline, so the drilldown matches the cross-check
        # verdict by construction.  Expected data problems (period not in
        # the DB) surface as empty assessments below, not exceptions.
        try:
            data = fetch_production_data(db_path=ctx.db_path, prod_period=period)
            stats = fetch_statistical_assessment(
                weeks=config.STAT_WEEKS, db_path=ctx.db_path, prod_period=period
            )
            changes = compute_period_change(data)
            trend = compute_market_trend(data)
            rag = compute_rag(stats, changes, trend)
        except (KeyError, ValueError) as exc:
            # compute_rag raises KeyError when the three sources cover
            # different company sets — a data problem, not a bug, so it is
            # reported as a structured failure the caller can act on.
            return self.fail(
                summary="condition_drilldown pipeline error",
                error=f"Could not compute RAG for period {period}: {exc}",
            )

        # Locate this company's result in each pipeline output.  next() with
        # a None default turns "company missing" into a clean error message.
        rag_result = next((r for r in rag.results if r.company == company), None)
        company_stats = next(
            (a for a in stats.assessments if a.company == company), None
        )
        company_change = next(
            (c for c in changes.assessments if c.company == company), None
        )
        company_trend = next((r for r in trend.results if r.company == company), None)
        if not all((rag_result, company_stats, company_change, company_trend)):
            return self.fail(
                summary=f"condition_drilldown found no data for {company}",
                error=f"No complete data for company '{company}' in period "
                f"{rag.prod_period}. Check the company name and period.",
            )

        # Build one detail block per requested condition.  Each _drill_*
        # helper reads the already-computed Pydantic objects — no further
        # DB access happens past this point.
        wanted = (
            ("c1", "c2", "c3", "c4") if args.condition == "all" else (args.condition,)
        )
        blocks = []
        for cond in wanted:
            if cond == "c1":
                blocks.append(_drill_c1(company_stats, rag_result))
            elif cond == "c2":
                blocks.append(_drill_c2(company_trend, rag_result))
            elif cond == "c3":
                blocks.append(_drill_c3(company_change, rag_result))
            elif cond == "c4":
                blocks.append(_drill_c4(company_stats, rag_result))

        display_name = ctx.anon.to_alias(company)
        header = (
            f"CONDITION DRILLDOWN — {display_name}, period {rag.prod_period} "
            f"(deterministic colour: {rag_result.color.value.upper()}, "
            f"{rag_result.conditions_not_met} condition(s) not met):"
        )
        content = "\n\n".join([header] + blocks)

        return SkillResult(
            skill=self.name,
            ok=True,
            summary=(
                f"condition_drilldown: {args.condition} for {company} "
                f"@ {rag.prod_period} — colour {rag_result.color.value}"
            ),
            content=content,
            data={
                "company": company,
                "period": rag.prod_period,
                "condition": args.condition,
                "color": rag_result.color.value,
                "conditions_not_met": rag_result.conditions_not_met,
                # The four ConditionStatus objects, flattened for the trace.
                "conditions": {
                    "c1": rag_result.stat_range_condition.model_dump(),
                    "c2": rag_result.market_trend_condition.model_dump(),
                    "c3": rag_result.relative_change_condition.model_dump(),
                    "c4": rag_result.data_share_condition.model_dump(),
                },
            },
        )


# ---------------------------------------------------------------------------
# Per-condition detail formatters
#
# Each takes the relevant pre-computed Pydantic object plus the RAGResult
# (for the authoritative met/reason line) and returns one plain-text block.
# ---------------------------------------------------------------------------


def _verdict_line(met: bool, reason: str) -> str:
    """Uniform 'verdict:' line — MET/NOT MET plus the engine's own reason."""
    return f"  verdict: {'MET' if met else 'NOT MET'} — {reason}"


def _drill_c1(company_stats, rag_result) -> str:
    """C1: every quality metric against its 1σ/2σ bands."""
    c = rag_result.stat_range_condition
    lines = ["CONDITION 1 — statistical range (quality metrics vs 2σ bands):"]
    for name in _QUALITY_METRICS:
        m = getattr(company_stats, name)
        # One line per metric with the same band layout the LLM prompt uses,
        # so the drilldown reads consistently with the main review.
        lines.append(
            f"    {name:20s} value={m.value:>9.4f}  mean={m.mean:>9.4f}  "
            f"σ={m.std_dev:.4f}  1σ=[{m.range_1_lower:.4f},{m.range_1_upper:.4f}]  "
            f"2σ=[{m.range_2_lower:.4f},{m.range_2_upper:.4f}]  "
            f"→ {m.range_category.value} ({m.direction.value})"
        )
    lines.append(_verdict_line(c.met, c.reason))
    return "\n".join(lines)


def _drill_c2(company_trend, rag_result) -> str:
    """C2: modelling direction vs UK market direction, with the ±5% band."""
    c = rag_result.market_trend_condition
    lines = [
        "CONDITION 2 — market trend alignment (±5% stable band):",
        f"    modelling change: {company_trend.modelling_change_pct:+.2f}%",
        f"    UK market change: {company_trend.market_change_pct:+.2f}%",
        f"    Rule 1 verdict:   {company_trend.verdict.value}",
        _verdict_line(c.met, c.reason),
    ]
    return "\n".join(lines)


def _drill_c3(company_change, rag_result) -> str:
    """C3: every metric's week-on-week change against the ±50% threshold."""
    c = rag_result.relative_change_condition
    lines = ["CONDITION 3 — relative change (threshold: ±50% week-on-week):"]
    for name in _CHANGE_METRICS:
        m = getattr(company_change, name)
        # Flag rows that individually breach the threshold so the offender
        # is visible without reading every number.
        flag = "  ◀ exceeds ±50%" if abs(m.relative_change) > 50 else ""
        lines.append(
            f"    {name:20s} {m.relative_change:>+8.2f}%  [{m.category.value}]  "
            f"({m.previous_value:.4f} → {m.current_value:.4f}){flag}"
        )
    lines.append(_verdict_line(c.met, c.reason))
    return "\n".join(lines)


def _drill_c4(company_stats, rag_result) -> str:
    """C4: the data-share value against both justification thresholds."""
    from agent.rag import _DATA_SHARE_HIGH, _DATA_SHARE_LOW

    c = rag_result.data_share_condition
    share = company_stats.input_data_share.value
    lines = [
        "CONDITION 4 — data share context (justifies range_2 deviations):",
        f"    input_data_share: {share:.4f}",
        f"    high threshold:   ≥ {_DATA_SHARE_HIGH} "
        "(rich data justifies positive range_2 deviations)",
        f"    low threshold:    ≤ {_DATA_SHARE_LOW} "
        "(sparse data justifies negative range_2 deviations)",
        _verdict_line(c.met, c.reason),
    ]
    return "\n".join(lines)
