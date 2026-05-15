"""
Human-in-the-loop feedback storage.

Adds a human_reviews table to session.db. Each row captures a human
analyst's verdict for one company in one session, alongside what the
LLM and Python RAG said. This becomes the "ground-ish truth" signal
used by the leaderboard to measure agent accuracy over time.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from data.session_store import SESSION_DB

_DDL = """
CREATE TABLE IF NOT EXISTS human_reviews (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         TEXT    NOT NULL,
    prod_period        INTEGER NOT NULL,
    company            TEXT    NOT NULL,
    reviewed_at        TEXT    NOT NULL,
    reviewer_id        TEXT    NOT NULL,
    llm_color          TEXT    NOT NULL,
    python_color       TEXT    NOT NULL,
    human_color        TEXT    NOT NULL,
    agrees_with_llm    INTEGER NOT NULL,   -- 1 / 0
    agrees_with_python INTEGER NOT NULL,   -- 1 / 0
    override           INTEGER NOT NULL,   -- 1 if human_color != llm_color
    reasoning          TEXT,
    confidence         INTEGER             -- 1 (low) … 5 (high)
);
CREATE INDEX IF NOT EXISTS idx_hr_session ON human_reviews(session_id);
CREATE INDEX IF NOT EXISTS idx_hr_period  ON human_reviews(prod_period);
"""

VALID_COLORS = {"green", "yellow", "special_yellow", "red"}


def _ensure_table(db_path: Path = SESSION_DB) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(_DDL)
    conn.commit()
    conn.close()


def log_human_review(
    session_id: str,
    prod_period: int,
    company: str,
    reviewer_id: str,
    llm_color: str,
    python_color: str,
    human_color: str,
    reasoning: str = "",
    confidence: int = 3,
    db_path: Path = SESSION_DB,
) -> None:
    """Persist one human verdict for one company."""
    _ensure_table(db_path)
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(db_path)
    conn.execute(
        """INSERT INTO human_reviews
           (session_id, prod_period, company, reviewed_at, reviewer_id,
            llm_color, python_color, human_color,
            agrees_with_llm, agrees_with_python, override, reasoning, confidence)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            session_id, prod_period, company, now, reviewer_id,
            llm_color, python_color, human_color,
            int(human_color == llm_color),
            int(human_color == python_color),
            int(human_color != llm_color),
            reasoning, confidence,
        ),
    )
    conn.commit()
    conn.close()


def prompt_human_review(
    session_id: str,
    prod_period: int,
    llm_verdicts: list[dict],   # [{"company": ..., "color": ...}]
    python_verdicts: list[dict],
    db_path: Path = SESSION_DB,
) -> None:
    """Interactive CLI prompt for a human analyst to review the agent's verdicts."""
    print("\n── Human Review ──────────────────────────────────────────")
    reviewer_id = input("Reviewer ID (initials / username): ").strip() or "unknown"

    python_by_company = {v["company"]: v["color"] for v in python_verdicts}

    for verdict in llm_verdicts:
        company     = verdict["company"]
        llm_color   = verdict["color"]
        python_color = python_by_company.get(company, "n/a")

        print(f"\n  {company}")
        print(f"    Agent (LLM) : {llm_color.upper()}")
        print(f"    Python RAG  : {python_color.upper()}")

        agree = input("  Do you agree with the LLM verdict? (y/n): ").strip().lower()

        if agree == "y":
            human_color = llm_color
            reasoning   = input("  Any notes? (Enter to skip): ").strip()
        else:
            while True:
                human_color = input(
                    "  Your verdict (green / yellow / special_yellow / red): "
                ).strip().lower()
                if human_color in VALID_COLORS:
                    break
                print("  Invalid colour — please try again.")
            reasoning = input("  Why did you override? ").strip()

        while True:
            try:
                confidence = int(input("  Confidence 1–5: ").strip())
                if 1 <= confidence <= 5:
                    break
            except ValueError:
                pass
            print("  Please enter a number between 1 and 5.")

        log_human_review(
            session_id   = session_id,
            prod_period  = prod_period,
            company      = company,
            reviewer_id  = reviewer_id,
            llm_color    = llm_color,
            python_color = python_color,
            human_color  = human_color,
            reasoning    = reasoning,
            confidence   = confidence,
            db_path      = db_path,
        )
        print(f"  ✓ Saved — {company}: human={human_color.upper()}")

    print("── Review complete ───────────────────────────────────────\n")
