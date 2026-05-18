"""
Deterministic Python RAG cross-check engine.

This module implements the same four-condition logic that the LLM applies,
but in pure, testable Python.  Its output is the *silent cross-check*:
it is logged alongside the LLM verdict so analysts can track systematic
divergence over time, but it does NOT replace the LLM as the primary
decision-maker.

Four conditions (evaluated per company per production period)
-------------------------------------------------------------
C1 – Statistical range  :  All quality metrics fall within the 2-sigma
     historical band (range_1 or range_2).  A metric at range_2 is only
     acceptable if Condition 4 provides data-share justification.

C2 – Market trend       :  The model's week-on-week direction matches
     the UK market direction, OR both sides are below the ±5 % stable band.

C3 – Relative change    :  No quality metric or toys_sold has a >50 %
     week-on-week relative change.  A narrow exception allows GREEN even
     if C3 fails, provided all other conditions are "very well met"
     (C1 clean, C2 follows, C4 clean).

C4 – Data share context :  range_2 deviations are justified when
     input_data_share ≥ 0.75 (data-rich week → positive deviations expected)
     or ≤ 0.35 (data-poor week → negative deviations expected).

Colour assignment
-----------------
  0 conditions not met → GREEN
  1 condition  not met → GREEN  (or GREEN with override note if C3 exception)
  2 conditions not met → YELLOW
  3 conditions not met → SPECIAL YELLOW (if C2 met) or RED (if C2 not met)
  4 conditions not met → RED
"""

from enum import Enum

from pydantic import BaseModel

from data.change import ChangeCategory, PeriodChangeAssessment
from data.stats import CompanyAssessment, Direction, RangeCategory, StatisticalAssessment
from data.trend import MarketTrendAssessment

# ── Thresholds for Condition 4 (input_data_share context) ──────────────────
# When input_data_share is high the model has rich data → positive deviations
# in error metrics are expected and acceptable.
# When it is low the model is data-starved → negative deviations are expected.
_DATA_SHARE_HIGH = 0.75
_DATA_SHARE_LOW  = 0.35

# toys_sold is a *business output* (how many units the model predicted), not
# a *quality signal*.  We deliberately exclude it from Condition 1 because a
# large toys_sold value doesn't indicate the model is broken — it might just
# mean it was a busy week.  The LLM is instructed the same way via rules.md.
_QUALITY_METRICS = ("wrmsle", "input_data_share", "wpse", "wpse_total")

# Set for O(1) membership testing in the condition-3 evaluator.
_LARGE_CHANGES = {ChangeCategory.large_positive, ChangeCategory.large_negative}


class RAGColor(str, Enum):
    """Four-level RAG traffic-light colour for a company's modelling results.

    Inheriting from ``str`` (in addition to ``Enum``) means instances
    serialise as plain strings in JSON without a custom encoder — critical
    for Pydantic models that are stored as JSON in SQLite.
    """
    green          = "green"
    yellow         = "yellow"
    special_yellow = "special_yellow"
    red            = "red"


class ConditionStatus(BaseModel):
    """Outcome of a single RAG condition evaluation.

    Attributes
    ----------
    met :
        True if the condition passes; False if it contributes to a worse colour.
    reason :
        Human-readable sentence explaining why the condition passed or failed.
        Used verbatim in the terminal report and audit log.
    """
    met:    bool
    reason: str


class RAGResult(BaseModel):
    """Full RAG assessment for one company in one production period.

    Attributes
    ----------
    company :
        Company name matching the database.
    prod_period :
        YYWW integer (e.g. 2521 = 2025 week 21).
    stat_range_condition :
        Outcome of Condition 1.
    market_trend_condition :
        Outcome of Condition 2.
    relative_change_condition :
        Outcome of Condition 3.
    data_share_condition :
        Outcome of Condition 4.
    conditions_not_met :
        Count of failed conditions (0–4); drives colour assignment.
    color :
        Final RAG colour.
    justification :
        One-sentence reason for the colour.
    """
    company:                   str
    prod_period:               int
    stat_range_condition:      ConditionStatus
    market_trend_condition:    ConditionStatus
    relative_change_condition: ConditionStatus
    data_share_condition:      ConditionStatus
    conditions_not_met:        int
    color:                     RAGColor
    justification:             str


class RAGAssessment(BaseModel):
    """Collection of RAG results for all companies in one production period.

    Attributes
    ----------
    prod_period :
        YYWW integer shared by all results.
    results :
        One ``RAGResult`` per company.
    """
    prod_period: int
    results:     list[RAGResult]


# ---------------------------------------------------------------------------
# Condition evaluators
# ---------------------------------------------------------------------------

def _condition1_and_4(
    company_stats: CompanyAssessment,
) -> tuple[ConditionStatus, ConditionStatus]:
    """Evaluate Condition 1 (stat range) and Condition 4 (data share context) together.

    These two conditions are coupled: Condition 4 determines *whether*
    range_2 deviations in Condition 1 are acceptable.  Evaluating them
    separately would require duplicating the range_2 scan, so they share
    a single pass over the quality metrics.

    Logic summary
    -------------
    1. Scan all quality metrics to bucket them into three lists:
       - ``outside_metrics``  : beyond 2σ → C1 fails unconditionally
       - ``range2_positive``  : in the 1σ–2σ band, value above mean
       - ``range2_negative``  : in the 1σ–2σ band, value below mean
    2. Evaluate C4:
       - No range_2 at all            → C4 trivially met
       - range_2 positive + high share → C4 met (rich data justifies uplift)
       - range_2 negative only + low share → C4 met (sparse data justifies dip)
       - Otherwise                    → C4 not met
    3. Evaluate C1:
       - Any ``outside`` metric       → C1 fails (no exception)
       - No range_2 at all            → C1 passes cleanly
       - range_2 present but C4 met   → C1 passes (justified)
       - range_2 present and C4 fails → C1 fails

    Parameters
    ----------
    company_stats :
        Statistical assessment for one company, output of ``stats.py``.

    Returns
    -------
    tuple[ConditionStatus, ConditionStatus]
        (c1_status, c4_status) — Condition 1 then Condition 4.

    Examples
    --------
    >>> c1, c4 = _condition1_and_4(company_stats)
    >>> c1.met, c4.met
    (True, True)
    """
    data_share = company_stats.input_data_share.value

    # ── Step 1: bucket quality metrics by range category and direction ──
    range2_positive = []   # range_2, value above historical mean
    range2_negative = []   # range_2, value below historical mean
    outside_metrics = []   # beyond 2σ — unconditionally bad

    for name in _QUALITY_METRICS:
        assessment = getattr(company_stats, name)
        if assessment.range_category == RangeCategory.outside:
            outside_metrics.append(name)
        elif assessment.range_category == RangeCategory.range_2:
            if assessment.direction == Direction.positive:
                range2_positive.append(name)
            else:
                range2_negative.append(name)

    # ── Step 2: Condition 4 ─────────────────────────────────────────────
    if not range2_positive and not range2_negative:
        # No range_2 deviations at all → data share context is irrelevant.
        c4 = ConditionStatus(met=True, reason="No range_2 deviations; data share context not required.")

    elif range2_positive and data_share >= _DATA_SHARE_HIGH:
        # High data share week → model had more records to learn from →
        # positive error metric uplift (e.g. higher wrmsle) is expected.
        c4 = ConditionStatus(
            met=True,
            reason=f"input_data_share={data_share:.3f} (≥{_DATA_SHARE_HIGH}) justifies "
                   f"range_2 positive deviations on: {', '.join(range2_positive)}.",
        )

    elif range2_negative and not range2_positive and data_share <= _DATA_SHARE_LOW:
        # Low data share week → sparse inputs → negative deviations expected.
        # Note the guard ``not range2_positive``: mixed direction with low
        # share is ambiguous, so we don't grant the exception.
        c4 = ConditionStatus(
            met=True,
            reason=f"input_data_share={data_share:.3f} (≤{_DATA_SHARE_LOW}) justifies "
                   f"range_2 negative deviations on: {', '.join(range2_negative)}.",
        )

    else:
        # Deviations present but data share doesn't justify them.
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

    # ── Step 3: Condition 1 ─────────────────────────────────────────────
    if outside_metrics:
        # Hard failure: beyond 2σ has no exception path.
        c1 = ConditionStatus(
            met=False,
            reason=f"Metrics outside range_2 boundary: {', '.join(outside_metrics)}.",
        )
    elif not range2_positive and not range2_negative:
        # Clean: everything inside 1σ.
        c1 = ConditionStatus(met=True, reason="All quality metrics within range_1.")
    elif c4.met:
        # range_2 deviations exist but data share context justifies them.
        c1 = ConditionStatus(
            met=True,
            reason=f"range_2 deviations present but justified by data share context (Condition 4).",
        )
    else:
        # range_2 deviations without justification → C1 fails.
        unmet = range2_positive + range2_negative
        c1 = ConditionStatus(
            met=False,
            reason=f"Metrics in range_2 without data share justification: {', '.join(unmet)}.",
        )

    return c1, c4


def _condition2(verdict: str, modelling_change: float, market_change: float) -> ConditionStatus:
    """Evaluate Condition 2: does the model's direction match the UK market?

    The ``verdict`` string comes from ``trend.py``'s ``_verdict()`` function
    and is one of ``"follows"`` / ``"stable"`` / ``"not_follows"``.
    Both ``"follows"`` and ``"stable"`` are acceptable because a flat week
    (both sides within ±5 %) is not a directional disagreement.

    Parameters
    ----------
    verdict :
        TrendVerdict string value for this company.
    modelling_change :
        Week-on-week % change in modelled toys_sold.
    market_change :
        Week-on-week % change in UK market toys_sold.

    Returns
    -------
    ConditionStatus

    Examples
    --------
    >>> _condition2("follows", +3.2, +5.1)
    ConditionStatus(met=True, reason="Market trend 'follows' ...")
    >>> _condition2("not_follows", -8.0, +6.0)
    ConditionStatus(met=False, reason="Market trend 'not_follows' — opposite directions ...")
    """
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
    """Evaluate Condition 3: no large (>50 %) week-on-week relative changes.

    A "green override exception" exists for exactly one scenario: C3 fails
    (large change detected) but all other conditions are *very* well met —
    meaning C1, C2, and C4 all passed cleanly.  In that case the colour
    assignment logic in ``_assign_color`` still produces GREEN because the
    large change is deemed noise rather than a signal of model degradation.
    The override is signalled by embedding ``"Green override applies"`` in the
    reason string so ``_assign_color`` can detect it without an extra flag.

    Parameters
    ----------
    company_change :
        ``CompanyChange`` Pydantic object from ``change.py``.
    c1_met, c2_met, c4_met :
        Outcomes of the other three conditions; used to decide the override.

    Returns
    -------
    ConditionStatus

    Examples
    --------
    >>> _condition3(change, c1_met=True, c2_met=True, c4_met=True)
    # Returns met=False with "Green override applies" in reason
    >>> _condition3(change, c1_met=False, c2_met=True, c4_met=True)
    # Returns met=False without override (C1 failed)
    """
    # Collect metric names that have a large positive or negative change.
    large = [
        name
        for name in _QUALITY_METRICS
        if getattr(company_change, name).category in _LARGE_CHANGES
    ]

    # toys_sold is NOT in _QUALITY_METRICS but is still checked here for C3
    # because a huge swing in predicted units is operationally significant
    # even if it doesn't indicate model degradation.
    if company_change.toys_sold.category in _LARGE_CHANGES:
        large.append("toys_sold")

    if not large:
        return ConditionStatus(met=True, reason="No large relative changes detected.")

    # Green override exception: the large change is the *only* problem
    # (C1, C2, C4 all clean), so the model is probably just experiencing a
    # genuine surge/drop rather than a quality issue.
    if c1_met and c2_met and c4_met:
        return ConditionStatus(
            met=False,
            reason=(
                f"Large relative changes on: {', '.join(large)}. "
                "Green override applies — all other conditions very well met."
            ),
        )

    # Standard failure: large change AND at least one other problem.
    return ConditionStatus(
        met=False,
        reason=f"Large relative changes on: {', '.join(large)}.",
    )


# Deferred import avoids a circular dependency: rag.py ← change.py ← db_fetcher.py.
# The type alias is used only in the _condition3 signature above.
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
    """Map the four condition outcomes to a RAG colour and justification string.

    The colour matrix is:
      0 not met  →  GREEN
      1 not met  →  GREEN  (including C3 green-override case)
      2 not met  →  YELLOW
      3 not met  →  SPECIAL YELLOW (if C2 met) else RED
      4 not met  →  RED

    SPECIAL YELLOW is reserved for the case where the market trend is aligned
    (C2 met) but multiple statistical or change conditions have failed — the
    model is directionally correct but numerically unstable.

    Parameters
    ----------
    c1, c2, c3, c4 :
        ``ConditionStatus`` objects from the four evaluator functions.

    Returns
    -------
    tuple[RAGColor, str]
        (colour, justification_sentence)

    Examples
    --------
    >>> _assign_color(
    ...     ConditionStatus(met=True, reason=""),
    ...     ConditionStatus(met=True, reason=""),
    ...     ConditionStatus(met=True, reason=""),
    ...     ConditionStatus(met=True, reason=""),
    ... )
    (RAGColor.green, "All four conditions met.")
    """
    # Collect the failed conditions in original order (C1, C2, C3, C4)
    # so ``not_met[0].reason`` always refers to the first-failing condition.
    not_met = [c for c in (c1, c2, c3, c4) if not c.met]
    n = len(not_met)

    if n == 0:
        return RAGColor.green, "All four conditions met."

    if n == 1:
        # The green-override string is embedded in the C3 reason by _condition3().
        # Detecting it via substring search avoids threading an extra boolean
        # through the call stack — the reason IS the signal here.
        if not c3.met and "Green override applies" in c3.reason:
            return RAGColor.green, "Large relative change present but green override applies — all other conditions very well met."
        return RAGColor.green, f"One minor condition not met: {not_met[0].reason}"

    if n == 2:
        reasons = " | ".join(c.reason for c in not_met)
        return RAGColor.yellow, f"Two conditions not met: {reasons}"

    if n == 3:
        if c2.met:
            # Market direction is correct; other issues are statistical/data
            # quality → SPECIAL YELLOW rather than RED.
            return (
                RAGColor.special_yellow,
                "Market trend is aligned but statistical range, relative change, and/or data share conditions not met.",
            )
        return RAGColor.red, "Three or more conditions not met including market trend alignment."

    # n == 4: every condition failed.
    return RAGColor.red, "All four conditions not met."


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_rag(
    stats: StatisticalAssessment,
    changes: PeriodChangeAssessment,
    trend: MarketTrendAssessment,
) -> RAGAssessment:
    """Combine all three assessments into a per-company RAG colour.

    This is the top-level entry point for the deterministic Python RAG engine.
    It joins stats / changes / trend by company name, evaluates the four
    conditions for each company, and assigns the final colour.

    Parameters
    ----------
    stats :
        Output of ``fetch_statistical_assessment`` — 26-week baseline per metric.
    changes :
        Output of ``compute_period_change`` — week-on-week relative % changes.
    trend :
        Output of ``compute_market_trend`` — Rule 1 direction verdict.

    Returns
    -------
    RAGAssessment
        One ``RAGResult`` per company, with the same ``prod_period`` as stats.

    Raises
    ------
    KeyError
        If a company appears in ``stats`` but is missing from ``changes`` or
        ``trend`` — indicates a data pipeline misalignment between tables.

    Examples
    --------
    >>> rag = compute_rag(stats, changes, trend)
    >>> [(r.company, r.color.value) for r in rag.results]
    [('Babyfun', 'green'), ('Happybaby', 'yellow')]
    """
    results = []

    # Build lookup dicts keyed by company name for O(1) access during the
    # per-company loop.  stats.assessments drives the iteration, so we
    # validate that changes and trend also have data for every company.
    changes_by_company = {c.company: c for c in changes.assessments}
    trend_by_company   = {r.company: r for r in trend.results}

    for company_stats in stats.assessments:
        company = company_stats.company

        # Guard: all three sources must cover the same set of companies.
        if company not in changes_by_company or company not in trend_by_company:
            missing = "changes" if company not in changes_by_company else "trend"
            raise KeyError(
                f"Company '{company}' found in stats but missing from {missing} data — "
                "check that all three data sources cover the same companies."
            )

        company_change = changes_by_company[company]
        company_trend  = trend_by_company[company]

        # C1 and C4 are evaluated together because C4 modifies C1's outcome.
        c1, c4 = _condition1_and_4(company_stats)

        c2 = _condition2(
            company_trend.verdict.value,
            company_trend.modelling_change_pct,
            company_trend.market_change_pct,
        )

        # C3 receives the other conditions' outcomes so it can apply the
        # green-override exception when all other conditions are clean.
        c3 = _condition3(company_change, c1.met, c2.met, c4.met)

        color, justification = _assign_color(c1, c2, c3, c4)

        results.append(RAGResult(
            company                    = company,
            prod_period                = stats.prod_period,
            stat_range_condition       = c1,
            market_trend_condition     = c2,
            relative_change_condition  = c3,
            data_share_condition       = c4,
            # Recount from the evaluated objects rather than trusting a cached
            # value — avoids drift if the conditions are modified above.
            conditions_not_met         = sum(1 for c in (c1, c2, c3, c4) if not c.met),
            color                      = color,
            justification              = justification,
        ))

    return RAGAssessment(prod_period=stats.prod_period, results=results)
