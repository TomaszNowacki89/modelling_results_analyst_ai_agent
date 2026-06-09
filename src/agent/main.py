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
) -> None:
    """Run one full agent cycle for ``period`` (or the current period if None)."""
    agent = ModellingAgent(dry_run=dry_run)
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
            "Override the agent model (e.g. claude-sonnet-4-6). Useful for "
            "one-shot holdout backfills where Sonnet's stronger schema "
            "compliance is worth the extra cost. Defaults to config.MODEL."
        ),
    )
    args = parser.parse_args()

    if args.model:
        import config as _config

        _config.MODEL = args.model
        print(f"[main] Model override: {args.model}")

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
            _run_single(period=p, review=False, reviewer_id=None, dry_run=args.dry_run)
        print(f"\nBackfill complete. {len(periods)} period(s) written to the database.")
        return

    # Single-period mode (default: current week - 1, or --period override).
    _run_single(
        period=args.period,
        review=args.review,
        reviewer_id=reviewer_id,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
