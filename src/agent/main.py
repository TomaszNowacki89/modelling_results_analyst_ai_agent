"""
Entry point for the Modelling Results AI Agent.

Usage
-----
Run the full observe → think → act cycle:
    python -m agent.main

Prompt a human analyst to review verdicts after the run:
    python -m agent.main --review

Print the four-level MLOps leaderboard and exit (no LLM call):
    python -m agent.main --leaderboard

The ``--review`` flag activates the Human-in-the-Loop (HITL) path: after
the agent prints its RAG verdicts, the CLI prompts an analyst to confirm or
override each company's colour. Those responses are written to
``data/session.db`` and surface in the L4 leaderboard tier.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

# Allow ``python -m agent.main`` to resolve sibling package ``data.*`` by
# inserting the ``src/`` directory at the front of the module search path.
# This is needed because ``src`` is not an installed package — it's a plain
# directory on disk, so Python won't find it automatically.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.agent import ModellingAgent
from agent.leaderboard_report import print_leaderboard
from data.human_feedback import prompt_human_review


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate workflow.

    Two top-level modes:
      * ``--leaderboard``  — read-only; prints stats and exits immediately.
      * (default)          — runs the full agent and optionally triggers HITL.

    Examples
    --------
    Run the agent silently (no human review prompt):
        $ python -m agent.main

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
    args = parser.parse_args()

    # Short-circuit: leaderboard is purely read-only — no LLM call needed.
    if args.leaderboard:
        print_leaderboard()
        return

    # Run the full observe → think → act cycle.
    agent    = ModellingAgent()
    decision = agent.run()

    if args.review:
        # Convert Pydantic verdict objects to plain dicts for the HITL prompt.
        llm_verdicts    = [{"company": v.company, "color": v.color.value} for v in decision.verdicts]
        python_verdicts = []  # populated below from the agent's stored rag_audit rows

        # Re-fetch the Python RAG verdicts from the most-recently-written
        # rag_audit rows.  We read from the DB rather than carrying them in
        # memory so the HITL path works even if main() is split across
        # process boundaries in future.
        from data.rag_audit import DB_PATH as AUDIT_DB
        if AUDIT_DB.exists():
            conn = sqlite3.connect(AUDIT_DB)
            # LIMIT matches the number of companies so we only grab the
            # rows just written by this run (newest rows = highest IDs).
            rows = conn.execute(
                "SELECT company, python_color FROM rag_audit ORDER BY id DESC LIMIT ?",
                (len(llm_verdicts),)
            ).fetchall()
            conn.close()
            python_verdicts = [{"company": r[0], "color": r[1]} for r in rows]

        # The prod_period is stored in rag_audit at write time; we derive it
        # here instead of passing it through the call stack to keep main()
        # self-contained.
        prod_period = 0
        if AUDIT_DB.exists():
            conn = sqlite3.connect(AUDIT_DB)
            row  = conn.execute("SELECT prod_period FROM rag_audit ORDER BY id DESC LIMIT 1").fetchone()
            conn.close()
            prod_period = row[0] if row else 0

        prompt_human_review(
            session_id      = agent._store.session_id,
            prod_period     = prod_period,
            llm_verdicts    = llm_verdicts,
            python_verdicts = python_verdicts,
        )


if __name__ == "__main__":
    main()
