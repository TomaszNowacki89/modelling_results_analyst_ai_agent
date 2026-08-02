"""
Skill: metric_history — N-week trajectory of one metric for one company.

Answers the analyst question *"is this week's value a one-off spike, or the
latest point of a longer drift?"*.  The weekly review only ever sees two
periods (current + previous) plus aggregate 26-week statistics; this skill
exposes the actual week-by-week series so a borderline verdict can be
grounded in trajectory, not just in a snapshot.

This is the reference implementation for native skills — new skills should
copy its structure (schema → skill class → private helpers).
"""

import sqlite3
import statistics

from pydantic import BaseModel, Field

from data.db_fetcher import _current_yyww, _offset_period
from skills.base import Skill, SkillContext, SkillResult
from skills.registry import register_skill

# The five metric columns a caller may request — identical to the list the
# observe phase tracks (see stats._METRICS).  A typing.Literal on the schema
# field (below) turns this into an enum in the generated JSON schema, so in
# Phase 2 the LLM physically cannot request an unknown metric.
_VALID_METRICS = ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total")


class MetricHistoryArgs(BaseModel):
    """Validated arguments for the metric_history skill.

    Field(...) descriptions matter here: they are emitted into the JSON
    schema and become the per-argument documentation the LLM reads when
    deciding how to call the tool in Phase 2.
    """

    company: str = Field(
        description="Company name exactly as it appears in the review."
    )
    metric: str = Field(
        description="Which metric to fetch the history for.",
        # json_schema_extra injects an enum constraint into the generated
        # schema without changing the Python type (str keeps validation
        # simple; the explicit check in run() gives a friendlier error).
        json_schema_extra={"enum": list(_VALID_METRICS)},
    )
    weeks: int = Field(
        default=12,
        ge=2,
        le=52,
        description="How many weeks of history to fetch, ending at the "
        "production period (2-52, default 12).",
    )
    period: int | None = Field(
        default=None,
        description="YYWW period the window ends at (inclusive). Omit to use "
        "the production period under review.",
    )


@register_skill
class MetricHistorySkill(Skill[MetricHistoryArgs]):
    """Fetch and characterise the recent weekly trajectory of one metric."""

    name = "metric_history"
    # Written for the LLM (Phase 2 tool description): says what question the
    # skill answers and when calling it is worthwhile.
    description = (
        "Fetch the week-by-week history of a single metric for a single "
        "company over the last N weeks, with a drift analysis (window mean, "
        "half-window comparison, and end-of-window streak). Use this when a "
        "current value looks borderline or anomalous and you need to know "
        "whether it is a one-week spike or part of a sustained trend. Do not "
        "use it to re-fetch the current period's value — that is already in "
        "the metrics you were given."
    )
    input_schema = MetricHistoryArgs

    def run(self, args: MetricHistoryArgs, ctx: SkillContext) -> SkillResult:
        # Defensive re-check of the metric name.  Pydantic accepted any str
        # (the enum lives only in the JSON schema), so an out-of-band caller
        # — CLI typo, badly-behaved model — is caught here with a clear,
        # recoverable error instead of an empty SQL result.
        if args.metric not in _VALID_METRICS:
            return self.fail(
                summary=f"metric_history rejected unknown metric '{args.metric}'",
                error=f"Unknown metric '{args.metric}'. "
                f"Valid metrics: {', '.join(_VALID_METRICS)}.",
            )

        # Translate a possible alias to the real DB name.  Identity in Phase 1
        # (no mapping loaded); in Phase 2 this is where "AmberFalcon" becomes
        # "Babyfun" before the query runs.
        company = ctx.anon.to_real(args.company)

        # Resolve the anchor period with the same precedence the agent uses:
        # explicit argument > context's period > "current week - 1" from the
        # system clock (the standard production-period derivation).
        end_period = args.period or ctx.prod_period
        if end_period is None:
            end_period = _offset_period(_current_yyww(), -1)

        # Build the inclusive window [end - weeks + 1, end] as explicit YYWW
        # values.  Each period is computed via _offset_period so windows that
        # straddle a year boundary (e.g. 2601 back into 2552) are correct —
        # naive integer arithmetic would produce nonexistent periods like 2600.
        window = [
            _offset_period(end_period, -(args.weeks - 1 - i)) for i in range(args.weeks)
        ]

        rows = _fetch_series(ctx, company, args.metric, window)
        if not rows:
            return self.fail(
                summary=f"metric_history found no data for {company}",
                error=f"No rows for company '{company}' in periods "
                f"{window[0]}-{window[-1]}. Check the company name and period.",
            )

        # rows is {period: value} for the periods that exist; keep the window
        # order and drop missing weeks (the DB may not cover the full range,
        # e.g. a window reaching before the dataset start).
        series = [(p, rows[p]) for p in window if p in rows]
        analysis = _analyse(series)

        # Alias the company name on the way OUT so the formatted content is
        # safe to show the LLM in Phase 2 (identity pass-through in Phase 1).
        display_name = ctx.anon.to_alias(company)
        content = _format(display_name, args.metric, series, analysis)

        return SkillResult(
            skill=self.name,
            ok=True,
            summary=(
                f"metric_history: {args.metric} for {company}, "
                f"{len(series)} week(s) ending {end_period} — {analysis['drift']}"
            ),
            content=content,
            # Structured copy for traces.db; real company name is fine here
            # (all audit databases store real names by convention).
            data={
                "company": company,
                "metric": args.metric,
                "series": [{"period": p, "value": v} for p, v in series],
                **analysis,
            },
        )


# ---------------------------------------------------------------------------
# Private helpers (kept module-level so they are unit-testable in isolation)
# ---------------------------------------------------------------------------


def _fetch_series(
    ctx: SkillContext, company: str, metric: str, window: list[int]
) -> dict[int, float]:
    """Query one metric column for one company across a list of periods.

    Returns ``{period: value}`` for the periods that have a row.  The metric
    name is interpolated into the SQL (a column name cannot be a bound
    parameter) — this is safe because the caller has already validated it
    against the closed ``_VALID_METRICS`` tuple.
    """
    placeholders = ",".join("?" * len(window))
    with sqlite3.connect(ctx.db_path) as conn:
        cur = conn.execute(
            f"""SELECT period, {metric} FROM modelling_results
                WHERE company_name = ? AND period IN ({placeholders})""",
            (company, *window),
        )
        return {period: float(value) for period, value in cur.fetchall()}


def _analyse(series: list[tuple[int, float]]) -> dict:
    """Characterise a weekly series: window stats, drift, and end streak.

    Three complementary views, because each answers a different analyst
    question:

    * **window stats** (mean/min/max) — "what is normal in this window?"
    * **half-window drift** — mean of the first half vs mean of the second
      half; a difference > 5 % of the first-half mean is labelled drift.
      This catches slow sustained movement that week-on-week deltas hide.
    * **end streak** — how many consecutive weeks the series has been moving
      in the same direction at its end; "4 weeks rising" is exactly the
      "trend, not noise" evidence a borderline verdict needs.
    """
    values = [v for _, v in series]
    mean = statistics.mean(values)

    # -- Half-window drift -------------------------------------------------
    # Split at the midpoint; with fewer than 4 points halves are too small
    # to compare meaningfully, so drift is reported as indeterminate.
    if len(values) >= 4:
        mid = len(values) // 2
        first_mean = statistics.mean(values[:mid])
        second_mean = statistics.mean(values[mid:])
        # Relative threshold mirrors the stats-module stable band (5 %);
        # guard the division for metrics that can average to ~0 (wpse).
        if (
            abs(first_mean) > 1e-9
            and abs(second_mean - first_mean) / abs(first_mean) > 0.05
        ):
            drift = "upward drift" if second_mean > first_mean else "downward drift"
        else:
            drift = "no material drift"
    else:
        first_mean = second_mean = mean
        drift = "window too short to assess drift"

    # -- End-of-window streak ----------------------------------------------
    # Walk backwards from the last value counting consecutive same-direction
    # steps.  A streak of 1 means the last move; equal values break the
    # streak (no direction).
    streak = 0
    direction = "flat"
    for i in range(len(values) - 1, 0, -1):
        step = values[i] - values[i - 1]
        if step == 0:
            break
        step_dir = "rising" if step > 0 else "falling"
        if streak == 0:
            direction = step_dir
            streak = 1
        elif step_dir == direction:
            streak += 1
        else:
            break

    return {
        "mean": round(mean, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "first_half_mean": round(first_mean, 4),
        "second_half_mean": round(second_mean, 4),
        "drift": drift,
        "streak_direction": direction,
        "streak_weeks": streak,
    }


def _format(
    company: str, metric: str, series: list[tuple[int, float]], analysis: dict
) -> str:
    """Render the series + analysis as aligned plain text.

    Follows the prompt formatting convention of ``agent._fmt_stats``:
    aligned columns, no Markdown tables.  The last row is marked so the
    reader (human or LLM) can locate the period under review at a glance.
    """
    lines = [
        f"METRIC HISTORY — {metric} for {company} "
        f"({len(series)} weeks, ending {series[-1][0]}):"
    ]
    for i, (period, value) in enumerate(series):
        marker = "  ◀ current" if i == len(series) - 1 else ""
        lines.append(f"  {period}  {value:>12.4f}{marker}")

    lines.append("")
    lines.append(
        f"  window mean={analysis['mean']:.4f}  "
        f"min={analysis['min']:.4f}  max={analysis['max']:.4f}"
    )
    lines.append(
        f"  first-half mean={analysis['first_half_mean']:.4f}  "
        f"second-half mean={analysis['second_half_mean']:.4f}  "
        f"→ {analysis['drift']}"
    )
    lines.append(
        f"  end of window: {analysis['streak_weeks']} consecutive week(s) "
        f"{analysis['streak_direction']}"
    )
    return "\n".join(lines)
