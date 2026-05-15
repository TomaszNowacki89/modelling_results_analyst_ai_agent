from enum import Enum

from pydantic import BaseModel

from data.change import ChangeCategory, PeriodChangeAssessment
from data.stats import CompanyAssessment, Direction, RangeCategory, StatisticalAssessment
from data.trend import MarketTrendAssessment

# Thresholds for Condition 4 (input_data_share context)
_DATA_SHARE_HIGH = 0.75
_DATA_SHARE_LOW = 0.35

# Quality metrics evaluated in Condition 1 (toys_sold is a business output, not a quality signal)
_QUALITY_METRICS = ("wrmsle", "input_data_share", "wpse", "wpse_total")

_LARGE_CHANGES = {ChangeCategory.large_positive, ChangeCategory.large_negative}


class RAGColor(str, Enum):
    green = "green"
    yellow = "yellow"
    special_yellow = "special_yellow"
    red = "red"


class ConditionStatus(BaseModel):
    met: bool
    reason: str


class RAGResult(BaseModel):
    company: str
    prod_period: int
    stat_range_condition: ConditionStatus
    market_trend_condition: ConditionStatus
    relative_change_condition: ConditionStatus
    data_share_condition: ConditionStatus
    conditions_not_met: int
    color: RAGColor
    justification: str


class RAGAssessment(BaseModel):
    prod_period: int
    results: list[RAGResult]


# ---------------------------------------------------------------------------
# Condition evaluators
# ---------------------------------------------------------------------------

def _condition1_and_4(
    company_stats: CompanyAssessment,
) -> tuple[ConditionStatus, ConditionStatus]:
    """Evaluate Condition 1 (stat range) and Condition 4 (data share context) together
    since Condition 4 modifies what counts as acceptable for Condition 1."""

    data_share = company_stats.input_data_share.value

    # Collect range_2 deviations for quality metrics
    range2_positive = []
    range2_negative = []
    outside_metrics = []

    for name in _QUALITY_METRICS:
        assessment = getattr(company_stats, name)
        if assessment.range_category == RangeCategory.outside:
            outside_metrics.append(name)
        elif assessment.range_category == RangeCategory.range_2:
            if assessment.direction == Direction.positive:
                range2_positive.append(name)
            else:
                range2_negative.append(name)

    # --- Condition 4 ---
    if not range2_positive and not range2_negative:
        # No range_2 deviations — Condition 4 trivially met
        c4 = ConditionStatus(met=True, reason="No range_2 deviations; data share context not required.")
    elif range2_positive and data_share >= _DATA_SHARE_HIGH:
        c4 = ConditionStatus(
            met=True,
            reason=f"input_data_share={data_share:.3f} (≥{_DATA_SHARE_HIGH}) justifies "
                   f"range_2 positive deviations on: {', '.join(range2_positive)}.",
        )
    elif range2_negative and not range2_positive and data_share <= _DATA_SHARE_LOW:
        c4 = ConditionStatus(
            met=True,
            reason=f"input_data_share={data_share:.3f} (≤{_DATA_SHARE_LOW}) justifies "
                   f"range_2 negative deviations on: {', '.join(range2_negative)}.",
        )
    else:
        unmet_details = []
        if range2_positive:
            unmet_details.append(
                f"range_2 positive on {', '.join(range2_positive)} "
                f"but input_data_share={data_share:.3f} < {_DATA_SHARE_HIGH}"
            )
        if range2_negative:
            unmet_details.append(
                f"range_2 negative on {', '.join(range2_negative)} "
                f"but input_data_share={data_share:.3f} > {_DATA_SHARE_LOW}"
            )
        c4 = ConditionStatus(met=False, reason="; ".join(unmet_details) + ".")

    # --- Condition 1 ---
    if outside_metrics:
        c1 = ConditionStatus(
            met=False,
            reason=f"Metrics outside range_2 boundary: {', '.join(outside_metrics)}.",
        )
    elif not range2_positive and not range2_negative:
        c1 = ConditionStatus(met=True, reason="All quality metrics within range_1.")
    elif c4.met:
        c1 = ConditionStatus(
            met=True,
            reason=f"range_2 deviations present but justified by data share context (Condition 4).",
        )
    else:
        unmet = range2_positive + range2_negative
        c1 = ConditionStatus(
            met=False,
            reason=f"Metrics in range_2 without data share justification: {', '.join(unmet)}.",
        )

    return c1, c4


def _condition2(verdict: str, modelling_change: float, market_change: float) -> ConditionStatus:
    detail = f"modelling {modelling_change:+.1f}%, market {market_change:+.1f}%"
    if verdict in ("follows", "stable"):
        return ConditionStatus(met=True, reason=f"Market trend '{verdict}' ({detail}).")
    return ConditionStatus(
        met=False,
        reason=f"Market trend '{verdict}' — opposite directions ({detail}).",
    )


def _condition3(
    company_change: "CompanyChangeType",
    c1_met: bool,
    c2_met: bool,
    c4_met: bool,
) -> ConditionStatus:
    large = [
        name
        for name in _QUALITY_METRICS
        if getattr(company_change, name).category in _LARGE_CHANGES
    ]
    # Also check toys_sold
    if company_change.toys_sold.category in _LARGE_CHANGES:
        large.append("toys_sold")

    if not large:
        return ConditionStatus(met=True, reason="No large relative changes detected.")

    # Green override exception: large changes only, and all other conditions very well met
    # "Very well met" = c1 clean (all range_1, not just range_2 justified) AND c2 = follows
    if c1_met and c2_met and c4_met:
        return ConditionStatus(
            met=False,
            reason=(
                f"Large relative changes on: {', '.join(large)}. "
                "Green override applies — all other conditions very well met."
            ),
        )

    return ConditionStatus(
        met=False,
        reason=f"Large relative changes on: {', '.join(large)}.",
    )


# Avoid circular import issue with type hint
from data.change import CompanyChange as CompanyChangeType  # noqa: E402


# ---------------------------------------------------------------------------
# Colour assignment
# ---------------------------------------------------------------------------

def _assign_color(
    c1: ConditionStatus,
    c2: ConditionStatus,
    c3: ConditionStatus,
    c4: ConditionStatus,
) -> tuple[RAGColor, str]:
    not_met = [c for c in (c1, c2, c3, c4) if not c.met]
    n = len(not_met)

    if n == 0:
        return RAGColor.green, "All four conditions met."

    if n == 1:
        if not c3.met and "Green override applies" in c3.reason:
            return RAGColor.green, "Large relative change present but green override applies — all other conditions very well met."
        return RAGColor.green, f"One minor condition not met: {not_met[0].reason}"

    if n == 2:
        reasons = " | ".join(c.reason for c in not_met)
        return RAGColor.yellow, f"Two conditions not met: {reasons}"

    if n == 3:
        if c2.met:
            return (
                RAGColor.special_yellow,
                "Market trend is aligned but statistical range, relative change, and/or data share conditions not met.",
            )
        return RAGColor.red, "Three or more conditions not met including market trend alignment."

    # n == 4
    return RAGColor.red, "All four conditions not met."


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_rag(
    stats: StatisticalAssessment,
    changes: PeriodChangeAssessment,
    trend: MarketTrendAssessment,
) -> RAGAssessment:
    """
    Combines StatisticalAssessment (Rule 2), PeriodChangeAssessment (Rule 3),
    and MarketTrendAssessment (Rule 1) into a RAG colour per company.
    """
    results = []

    changes_by_company = {c.company: c for c in changes.assessments}
    trend_by_company = {r.company: r for r in trend.results}

    for company_stats in stats.assessments:
        company = company_stats.company
        if company not in changes_by_company or company not in trend_by_company:
            missing = "changes" if company not in changes_by_company else "trend"
            raise KeyError(
                f"Company '{company}' found in stats but missing from {missing} data — "
                "check that all three data sources cover the same companies."
            )
        company_change = changes_by_company[company]
        company_trend = trend_by_company[company]

        c1, c4 = _condition1_and_4(company_stats)
        c2 = _condition2(
            company_trend.verdict.value,
            company_trend.modelling_change_pct,
            company_trend.market_change_pct,
        )
        c3 = _condition3(company_change, c1.met, c2.met, c4.met)

        color, justification = _assign_color(c1, c2, c3, c4)

        results.append(RAGResult(
            company=company,
            prod_period=stats.prod_period,
            stat_range_condition=c1,
            market_trend_condition=c2,
            relative_change_condition=c3,
            data_share_condition=c4,
            conditions_not_met=sum(1 for c in (c1, c2, c3, c4) if not c.met),
            color=color,
            justification=justification,
        ))

    return RAGAssessment(prod_period=stats.prod_period, results=results)
