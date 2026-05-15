import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.agent import ModellingAgent
from agent.leaderboard_report import print_leaderboard
from data.human_feedback import prompt_human_review


def main() -> None:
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

    if args.leaderboard:
        print_leaderboard()
        return

    agent    = ModellingAgent()
    decision = agent.run()

    if args.review:
        llm_verdicts    = [{"company": v.company, "color": v.color.value} for v in decision.verdicts]
        python_verdicts = []  # populated below from the agent's stored state
        # Re-fetch python verdicts from the last rag_audit entry
        import sqlite3
        from data.rag_audit import DB_PATH as AUDIT_DB
        if AUDIT_DB.exists():
            conn = sqlite3.connect(AUDIT_DB)
            rows = conn.execute(
                "SELECT company, python_color FROM rag_audit ORDER BY id DESC LIMIT ?",
                (len(llm_verdicts),)
            ).fetchall()
            conn.close()
            python_verdicts = [{"company": r[0], "color": r[1]} for r in rows]

        # Derive prod_period from the most recent audit row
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
