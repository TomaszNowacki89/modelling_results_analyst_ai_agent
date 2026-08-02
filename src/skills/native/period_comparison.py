"""
Skill: period_comparison — side-by-side comparison of two arbitrary periods.

The weekly review always compares the production period with the week
immediately before it.  This skill lifts that restriction: any two periods
can be compared — e.g. this year's Christmas peak (2551) against last
year's (2451) to check whether an elevated value is normal *seasonal*
behaviour rather than degradation.  That seasonal same-week-last-year
comparison is something the fixed observe pipeline cannot do today.
"""

import sqlite3

from pydantic import BaseModel, Field

from skills.base import Skill, SkillContext, SkillResult
from skills.registry import register_skill

# Metric columns shown in the comparison, in the same order the rest of the
# project iterates them (stats._METRICS) for output consistency.
_METRICS = ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total")


class PeriodComparisonArgs(BaseModel):
    """Validated arguments for the period_comparison skill."""

    period_a: int = Field(
        description="First YYWW period (the baseline of the comparison), "
        "e.g. 2451 for 2024 week 51."
    )
    period_b: int = Field(
        description="Second YYWW period (compared against period_a), "
        "e.g. 2551 for 2025 week 51."
    )
    company: str | None = Field(
        default=None,
        description="Restrict the comparison to one company. Omit to compare "
        "all companies present in both periods.",
    )


@register_skill
class PeriodComparisonSkill(Skill[PeriodComparisonArgs]):
    """Compare every metric across two periods, per company."""

    name = "period_comparison"
    description = (
        "Compare all five metrics between two arbitrary YYWW periods, side "
        "by side with percentage differences, for one company or all "
        "companies. Use this for seasonal context (e.g. compare the current "
        "week against the same ISO week last year to check whether an "
        "elevated value is normal for the season) or to contrast the current "
        "period with a specific known-good week. Do not use it for the "
        "current-vs-previous-week comparison — that is already in the "
        "period-on-period changes you were given."
    )
    input_schema = PeriodComparisonArgs

    def run(self, args: PeriodComparisonArgs, ctx: SkillContext) -> SkillResult:
        # Optional company filter: translate a possible alias to the real
        # name before it reaches SQL (identity in Phase 1).
        company = ctx.anon.to_real(args.company) if args.company else None

        rows = _fetch_periods(ctx, args.period_a, args.period_b, company)

        # Validate coverage per period, not just overall, so the error tells
        # the caller exactly which period is missing (a mistyped YYWW is the
        # most likely failure mode of this skill).
        missing = [
            p
            for p in (args.period_a, args.period_b)
            if not any(pr == p for _, pr in rows)
        ]
        if missing:
            scope = f"company '{company}'" if company else "any company"
            return self.fail(
                summary=f"period_comparison missing data for {missing}",
                error=f"No rows for period(s) {missing} ({scope}). "
                "Check the YYWW values — the database may not cover them.",
            )

        # Pivot the flat rows into {company: {period: {metric: value}}} so
        # the formatter can walk companies → metrics and look both periods
        # up in O(1).
        by_company: dict[str, dict[int, dict[str, float]]] = {}
        for values, period in rows:
            name = values.pop("company_name")
            by_company.setdefault(name, {})[period] = values

        # Companies present in only one of the two periods cannot be
        # compared; collect them for a note instead of failing the skill.
        comparable = {
            name: periods
            for name, periods in by_company.items()
            if args.period_a in periods and args.period_b in periods
        }
        skipped = sorted(set(by_company) - set(comparable))

        if not comparable:
            return self.fail(
                summary="period_comparison found no company in both periods",
                error=f"No company has data in both {args.period_a} and "
                f"{args.period_b}; cannot compare.",
            )

        content = _format(args.period_a, args.period_b, comparable, skipped, ctx)

        return SkillResult(
            skill=self.name,
            ok=True,
            summary=(
                f"period_comparison: {args.period_a} vs {args.period_b} for "
                f"{len(comparable)} company(ies)"
            ),
            content=content,
            data={
                "period_a": args.period_a,
                "period_b": args.period_b,
                "companies": {
                    name: {
                        metric: {
                            "a": periods[args.period_a][metric],
                            "b": periods[args.period_b][metric],
                            "pct_diff": _pct_diff(
                                periods[args.period_a][metric],
                                periods[args.period_b][metric],
                            ),
                        }
                        for metric in _METRICS
                    }
                    for name, periods in comparable.items()
                },
                "skipped_companies": skipped,
            },
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _fetch_periods(
    ctx: SkillContext, period_a: int, period_b: int, company: str | None
) -> list[tuple[dict, int]]:
    """Fetch all metric columns for both periods (optionally one company).

    Returns a list of ``(values_dict, period)`` tuples where ``values_dict``
    contains ``company_name`` plus one entry per metric.  Both periods are
    fetched in a single query round-trip.
    """
    # Base query covers both periods; the company filter is appended only
    # when requested so the same statement serves both call shapes.
    sql = (
        "SELECT company_name, period, "
        + ", ".join(_METRICS)
        + " FROM modelling_results WHERE period IN (?, ?)"
    )
    params: list = [period_a, period_b]
    if company:
        sql += " AND company_name = ?"
        params.append(company)

    with sqlite3.connect(ctx.db_path) as conn:
        cur = conn.execute(sql, params)
        result = []
        for row in cur.fetchall():
            # Rebuild a named dict from the positional row so downstream
            # code never depends on column positions.
            values = {"company_name": row[0]}
            values.update(
                {metric: float(row[2 + i]) for i, metric in enumerate(_METRICS)}
            )
            result.append((values, row[1]))
        return result


def _pct_diff(a: float, b: float) -> float:
    """Percentage difference of b relative to a; 0.0 when a is zero.

    Same zero-guard convention as ``trend._pct_change`` — a division by a
    zero baseline is reported as 0.0 rather than raising, because a zero
    baseline week means "no meaningful comparison", not an error.
    """
    if a == 0:
        return 0.0
    return round((b - a) / abs(a) * 100, 2)


def _format(
    period_a: int,
    period_b: int,
    comparable: dict[str, dict],
    skipped: list[str],
    ctx: SkillContext,
) -> str:
    """Render the comparison as aligned plain text, one block per company.

    Company names are passed through ``ctx.anon.to_alias`` so the output is
    LLM-safe in Phase 2 (identity in Phase 1).
    """
    lines = [f"PERIOD COMPARISON — {period_a} (A) vs {period_b} (B):"]
    for name in sorted(comparable):
        periods = comparable[name]
        lines.append(f"  {ctx.anon.to_alias(name)}:")
        # Header row aligns with the value rows below it.
        lines.append(f"    {'metric':20s} {'A':>12s} {'B':>12s} {'diff B vs A':>12s}")
        for metric in _METRICS:
            a = periods[period_a][metric]
            b = periods[period_b][metric]
            lines.append(
                f"    {metric:20s} {a:>12.4f} {b:>12.4f} {_pct_diff(a, b):>+11.2f}%"
            )
    if skipped:
        aliased = ", ".join(ctx.anon.to_alias(s) for s in skipped)
        lines.append(f"  (skipped — data in only one period: {aliased})")
    return "\n".join(lines)
