"""
Entry point for the Modelling Results AI Agent.

Usage
-----
Run the full observe → think → act cycle (defaults to last week):
    python -m agent.main

Analyse a specific historical period (YYWW format, e.g. 2519 = 2025 week 19):
    python -m agent.main --period 2519

Backfill a range of historical periods (inclusive, no HITL available):
    python -m agent.main --backfill-range 2501 2519

Prompt a human analyst to review verdicts after the run:
    python -m agent.main --review

Print the four-level MLOps leaderboard and exit (no LLM call):
    python -m agent.main --leaderboard

Analyse historical patterns and propose amendments to rules.md:
    python -m agent.main --refine-rules

Print token usage and cost statistics from all past sessions:
    python -m agent.main --usage

List registered analysis skills (read-only, no API key needed):
    python -m agent.main --list-skills

Run one skill deterministically and print its result:
    python -m agent.main --skill metric_history \
        --skill-args '{"company": "Babyfun", "metric": "wrmsle", "weeks": 12}' \
        --period 2519

The ``--review`` flag activates the Human-in-the-Loop (HITL) path: after
the agent prints its RAG verdicts, the CLI prompts an analyst to confirm or
override each company's colour. Those responses are written to
``data/session.db`` and surface in the L4 leaderboard tier.

The ``--refine-rules`` flag runs the rules governance cycle: it queries
``human_reviews``, ``rag_audit``, and ``tags.db`` for evidence of LLM drift
and analyst disagreement, calls a Sonnet-class model to propose amendments,
and presents them interactively for analyst approval before writing any change.
Accepted amendments are applied to ``rules.md`` and logged to
``docs/rules_refinement_log.md``.

Note: ``--review`` is not supported with ``--backfill-range`` because
interactive prompts per-period are impractical at scale.
"""

import argparse
import os
import sqlite3
import sys
import textwrap
from pathlib import Path

from dotenv import load_dotenv

# Allow ``python -m agent.main`` to resolve sibling package ``data.*`` by
# inserting the ``src/`` directory at the front of the module search path.
# This is needed because ``src`` is not an installed package — it's a plain
# directory on disk, so Python won't find it automatically.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Load .env before reading any env vars.  agent.py also calls load_dotenv(),
# but it hasn't been imported yet at this point, so we do it here first.
load_dotenv()

# ── Environment-variable defaults ─────────────────────────────────────────────
# CLI flags always take precedence; these are only used when no corresponding
# flag is supplied, so a scheduled BAU run needs no CLI arguments at all.
_ENV_MODE = os.getenv("RUN_MODE", "").strip().lower()
_ENV_PERIOD = os.getenv("RUN_PERIOD", "").strip()
_ENV_BF_START = os.getenv("BACKFILL_START", "").strip()
_ENV_BF_END = os.getenv("BACKFILL_END", "").strip()
_ENV_REVIEWER = os.getenv("REVIEWER_ID", "").strip()

from agent.agent import ModellingAgent  # noqa: E402
from agent.leaderboard_report import print_leaderboard, print_usage_report  # noqa: E402
from agent.refine_rules import run_refine_rules  # noqa: E402
from data.db_fetcher import _offset_period  # noqa: E402
from data.human_feedback import prompt_human_review  # noqa: E402


def _run_single(
    period: int | None,
    review: bool,
    reviewer_id: str | None = None,
    dry_run: bool = False,
    use_skills: bool | None = None,
) -> None:
    """Run one full agent cycle for ``period`` (or the current period if None).

    ``use_skills`` is the per-run override for the agentic skill loop:
    ``True``/``False`` from the --skills/--no-skills CLI flags, ``None`` to
    defer to ``config.SKILLS_ENABLED`` (which per decision D5 defaults off).
    """
    agent = ModellingAgent(dry_run=dry_run, use_skills=use_skills)
    decision = agent.run(period=period)

    if review and not dry_run:
        llm_verdicts = [
            {"company": v.company, "color": v.color.value} for v in decision.verdicts
        ]
        python_verdicts = []
        prod_period = 0

        from data.rag_audit import DB_PATH as AUDIT_DB

        if AUDIT_DB.exists():
            with sqlite3.connect(AUDIT_DB) as conn:
                rows = conn.execute(
                    "SELECT company, python_color FROM rag_audit ORDER BY id DESC LIMIT ?",
                    (len(llm_verdicts),),
                ).fetchall()
                row = conn.execute(
                    "SELECT prod_period FROM rag_audit ORDER BY id DESC LIMIT 1"
                ).fetchone()
            python_verdicts = [{"company": r[0], "color": r[1]} for r in rows]
            prod_period = row[0] if row else 0

        prompt_human_review(
            session_id=agent._store.session_id,
            prod_period=prod_period,
            llm_verdicts=llm_verdicts,
            python_verdicts=python_verdicts,
            reviewer_id=reviewer_id,
        )


def _periods_in_range(start: int, end: int) -> list[int]:
    """Return the ordered list of YYWW periods from ``start`` to ``end`` inclusive.

    Uses ``_offset_period`` for correct year-boundary wrapping.
    """
    periods = []
    current = start
    while current <= end:
        periods.append(current)
        current = _offset_period(current, +1)
    return periods


def _print_skill_list() -> None:
    """Print every registered skill with its description (``--list-skills``).

    Discovery happens inside ``get_registry()``, so simply calling it here
    is enough to import and register every module in ``src/skills/native/``.
    """
    from skills import get_registry

    registry = get_registry()
    print(f"\nRegistered skills ({len(registry)}):\n")
    for skill in registry.all():
        # Mark write-capable skills so an operator can see at a glance which
        # ones are gated behind config.SKILL_ALLOW_WRITE.
        mode = "read-only" if skill.read_only else "WRITE-CAPABLE"
        print(f"  {skill.name}  [{mode}]")
        # Wrap the (LLM-oriented) description to keep terminal output tidy.
        for line in textwrap.wrap(skill.description, width=76):
            print(f"      {line}")
        print()


def _run_skill_cli(name: str, raw_args_json: str, period: int | None) -> None:
    """Run one skill deterministically from the CLI (``--skill``).

    This is the Phase 1 invocation path: no LLM, no anonymisation (the
    ``SkillContext`` defaults to an identity ``AnonView``), no DB writes.
    The same ``validate_args → run`` sequence will be reused by the Phase 2
    tool loop, which is exactly why it lives in the skill contract rather
    than here.

    Exit codes: ``sys.exit(1)`` on any failure (unknown skill, invalid
    JSON, schema violation, or a skill-level ``ok=False`` result) so shell
    scripts and CI can detect a failed invocation.

    Parameters
    ----------
    name :
        Registered skill name (see ``--list-skills``).
    raw_args_json :
        JSON object string from ``--skill-args``.
    period :
        Optional YYWW from ``--period``; becomes the context's default
        production period (individual skills may override it via their own
        ``period`` argument).
    """
    import json

    from pydantic import ValidationError

    from skills import SkillContext, get_registry

    registry = get_registry()

    # Step 1: look up the skill.  KeyError's message already lists all
    # registered names, so it is printed verbatim as the CLI error.
    try:
        skill = registry.get(name)
    except KeyError as exc:
        print(f"Error: {exc.args[0]}")
        sys.exit(1)

    # Step 2: parse the raw JSON string into a dict before validation.
    try:
        raw_args = json.loads(raw_args_json)
    except json.JSONDecodeError as exc:
        print(f"Error: --skill-args is not valid JSON: {exc}")
        sys.exit(1)
    if not isinstance(raw_args, dict):
        print("Error: --skill-args must be a JSON object, e.g. '{\"weeks\": 8}'")
        sys.exit(1)

    # Step 3: validate against the skill's Pydantic schema.  On failure,
    # print Pydantic's error report plus the expected fields so the user
    # can fix the call without reading source code.
    try:
        validated = skill.validate_args(raw_args)
    except ValidationError as exc:
        print(f"Error: invalid arguments for skill '{name}':\n{exc}\n")
        fields = ", ".join(skill.input_schema.model_fields)
        print(f"Expected fields: {fields}")
        sys.exit(1)

    # Step 4: run with a default (identity-anonymisation) context.  --period
    # provides the production period; skills fall back to "current week - 1"
    # when both are absent, matching the agent's own behaviour.
    result = skill.run(validated, SkillContext(prod_period=period))

    # Step 5: report.  Success prints the prompt-ready content block —
    # the same text the LLM would receive in Phase 2.
    if result.ok:
        print(f"\n[skill: {result.skill}] {result.summary}\n")
        print(result.content)
        print()
    else:
        print(f"\n[skill: {result.skill}] FAILED — {result.error}\n")
        sys.exit(1)


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate workflow.

    Three top-level modes:
      * ``--leaderboard``        — read-only; prints stats and exits immediately.
      * ``--backfill-range``     — runs the agent for every period in a YYWW range.
      * (default / ``--period``) — runs the agent for one period and optionally HITL.

    Examples
    --------
    Run for the most recent completed week:
        $ python -m agent.main

    Analyse a specific historical period:
        $ python -m agent.main --period 2519

    Backfill weeks 1–19 of 2025:
        $ python -m agent.main --backfill-range 2501 2519

    Run with HITL review after the agent finishes:
        $ python -m agent.main --review

    Print leaderboard without running the agent:
        $ python -m agent.main --leaderboard
    """
    parser = argparse.ArgumentParser(description="Modelling Results AI Agent")
    parser.add_argument(
        "--review",
        action="store_true",
        help="Prompt for human RAG review after the agent run (HITL feedback)",
    )
    parser.add_argument(
        "--leaderboard",
        action="store_true",
        help="Print the MLOps leaderboard and exit (no agent run)",
    )
    parser.add_argument(
        "--period",
        type=int,
        metavar="YYWW",
        help=(
            "Analyse a specific historical production period instead of the "
            "most recent week (e.g. --period 2519 for 2025 week 19)"
        ),
    )
    parser.add_argument(
        "--backfill-range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help=(
            "Run the agent for every period from START to END inclusive "
            "(YYWW format, e.g. --backfill-range 2501 2519). "
            "--review is not supported in this mode."
        ),
    )
    parser.add_argument(
        "--refine-rules",
        action="store_true",
        help=(
            "Run the rules refinement cycle: analyse LLM/Python disagreements "
            "and human overrides, call Sonnet to propose amendments to rules.md, "
            "then interactively approve or reject each proposal."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run observe + think but skip all DB writes. Useful for testing "
            "the agent without polluting audit logs or the leaderboard."
        ),
    )
    parser.add_argument(
        "--usage",
        action="store_true",
        help=(
            "Print token usage and cost statistics from all past sessions "
            "(queries traces.db) and exit. No agent run is performed."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Override the interpretation model for this run (e.g. "
            "claude-haiku-4-5-20251001 to compare against the cheaper "
            "model). Defaults to config.THINK_MODEL (Sonnet, decision D2)."
        ),
    )
    # Skills are mutually exclusive per-run overrides: --skills turns the
    # agentic investigation loop ON, --no-skills forces it OFF (e.g. for
    # holdout backfills that must stay comparable to pre-skills labels).
    # Neither flag → config.SKILLS_ENABLED decides (D5 default: off).
    skills_group = parser.add_mutually_exclusive_group()
    skills_group.add_argument(
        "--skills",
        action="store_true",
        help=(
            "Enable the agentic skill loop in think(): the LLM may run "
            "analysis skills (metric history, period comparison, condition "
            "drill-down) before submitting its verdict. Bounded by "
            "config.SKILL_MAX_TURNS and the spend cap."
        ),
    )
    skills_group.add_argument(
        "--no-skills",
        action="store_true",
        help=(
            "Force the pre-skills single-shot think() even if "
            "config.SKILLS_ENABLED is true. Use for backfills/evaluations "
            "that must stay comparable to non-skills runs."
        ),
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        help=(
            "List all registered analysis skills with their descriptions "
            "and exit. Read-only; no LLM call and no API key required."
        ),
    )
    parser.add_argument(
        "--skill",
        type=str,
        metavar="NAME",
        help=(
            "Run one skill deterministically and print its result (e.g. "
            "--skill metric_history). Arguments are passed via --skill-args; "
            "--period sets the default production period. Read-only; no LLM "
            "call and no API key required."
        ),
    )
    parser.add_argument(
        "--skill-args",
        type=str,
        default="{}",
        metavar="JSON",
        help=(
            "JSON object of arguments for --skill, e.g. "
            '\'{"company": "Babyfun", "metric": "wrmsle", "weeks": 12}\'. '
            "Defaults to {} (the skill's own defaults apply)."
        ),
    )
    args = parser.parse_args()

    if args.model:
        import config as _config

        _config.THINK_MODEL = args.model
        print(f"[main] Think-model override: {args.model}")

    # Collapse the two mutually-exclusive flags into the tri-state that
    # ModellingAgent expects: True / False / None (= config default).
    use_skills: bool | None = None
    if args.skills:
        use_skills = True
    elif args.no_skills:
        use_skills = False

    # ── Apply .env defaults where CLI flags weren't explicitly supplied ────────

    # RUN_PERIOD → --period default (ignored if --period was already given)
    if args.period is None and _ENV_PERIOD:
        try:
            args.period = int(_ENV_PERIOD)
        except ValueError:
            print(
                f"Warning: RUN_PERIOD={_ENV_PERIOD!r} is not a valid YYWW integer — ignoring."
            )

    # BACKFILL_START / BACKFILL_END → --backfill-range default
    if args.backfill_range is None and _ENV_BF_START and _ENV_BF_END:
        try:
            args.backfill_range = [int(_ENV_BF_START), int(_ENV_BF_END)]
        except ValueError:
            print(
                f"Warning: BACKFILL_START={_ENV_BF_START!r} or "
                f"BACKFILL_END={_ENV_BF_END!r} is not a valid integer — ignoring."
            )

    # RUN_MODE is applied only when no explicit mode flag was passed via CLI.
    # Explicit CLI flags (--leaderboard, --backfill-range, --review) always win.
    _cli_mode_set = (
        args.leaderboard
        or (args.backfill_range is not None)
        or args.review
        or args.refine_rules
    )
    if not _cli_mode_set and _ENV_MODE and _ENV_MODE != "bau":
        if _ENV_MODE == "leaderboard":
            args.leaderboard = True
        elif _ENV_MODE == "backfill":
            if args.backfill_range is None:
                parser.error(
                    "RUN_MODE=backfill requires BACKFILL_START and BACKFILL_END to be set in .env"
                )
        elif _ENV_MODE == "review":
            args.review = True
        else:
            print(f"Warning: unknown RUN_MODE={_ENV_MODE!r} — defaulting to bau.")

    # REVIEWER_ID → passed to prompt_human_review to skip the interactive prompt
    reviewer_id: str | None = _ENV_REVIEWER or None

    # ── Dispatch ──────────────────────────────────────────────────────────────

    # Short-circuit: skills modes are purely read-only Python — no LLM call,
    # no API key, no DB writes.  Handled first so a skill can be run on a
    # machine with no .env at all.  Imported lazily (inside the branch) so
    # the ordinary agent path pays no import cost for the skills package.
    if args.list_skills:
        _print_skill_list()
        return

    if args.skill:
        _run_skill_cli(args.skill, args.skill_args, args.period)
        return

    # Short-circuit: leaderboard is purely read-only — no LLM call needed.
    if args.leaderboard:
        print_leaderboard()
        return

    # Short-circuit: usage report is purely read-only — no LLM call needed.
    if args.usage:
        print_usage_report()
        return

    # Rules refinement: interactive cycle — no agent run, just analysis +
    # proposal + approval.  Reviewer ID from .env skips the initials prompt.
    if args.refine_rules:
        run_refine_rules(reviewer_id=reviewer_id)
        return

    # Backfill mode: iterate over every period in the specified range.
    if args.backfill_range:
        if args.review:
            parser.error("--review is not supported with --backfill-range")
        start, end = args.backfill_range
        if start > end:
            parser.error(f"START ({start}) must be <= END ({end})")
        periods = _periods_in_range(start, end)
        print(f"Backfilling {len(periods)} period(s): {periods[0]} -> {periods[-1]}")
        for p in periods:
            print(f"\n{'─' * 40}")
            print(f"  Backfilling period {p} ...")
            print(f"{'─' * 40}")
            _run_single(
                period=p,
                review=False,
                reviewer_id=None,
                dry_run=args.dry_run,
                use_skills=use_skills,
            )
        print(f"\nBackfill complete. {len(periods)} period(s) written to the database.")
        return

    # Single-period mode (default: current week - 1, or --period override).
    _run_single(
        period=args.period,
        review=args.review,
        reviewer_id=reviewer_id,
        dry_run=args.dry_run,
        use_skills=use_skills,
    )


if __name__ == "__main__":
    main()
