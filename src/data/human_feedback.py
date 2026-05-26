"""
Human-in-the-loop (HITL) feedback storage.

Adds a ``human_reviews`` table to ``session.db``.  Each row captures a human
analyst's verdict for one company in one session, alongside what the LLM and
Python RAG said.  This becomes the "ground-ish truth" signal used by the L4
leaderboard tier to measure agent accuracy over time.

The word "ground-ish" is intentional: a human analyst reviewing the same data
is closer to ground truth than either the LLM or the Python engine, but
humans can also be wrong or inconsistent.  The confidence column (1–5) lets
callers weight high-confidence reviews more heavily in analytics.

Table: ``human_reviews``
------------------------
  session_id         — links to sessions table in session.db
  prod_period        — YYWW integer of the reviewed period
  company            — company name
  reviewed_at        — UTC ISO timestamp of the review
  reviewer_id        — analyst's initials or username
  llm_color          — the LLM's verdict colour
  python_color       — the Python RAG's verdict colour
  human_color        — the analyst's verdict colour
  agrees_with_llm    — 1 if human_color == llm_color, else 0
  agrees_with_python — 1 if human_color == python_color, else 0
  override           — 1 if the analyst changed the LLM's verdict
  reasoning          — free-text explanation (empty string if analyst agreed)
  confidence         — integer 1 (low) … 5 (high)
"""

import sqlite3
import time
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

# Allowed RAG colour strings; validated at the CLI prompt so invalid values
# never reach the database.
VALID_COLORS = {"green", "yellow", "special_yellow", "red"}


def _ensure_table(db_path: Path = SESSION_DB) -> None:
    """Create the ``human_reviews`` table if it does not already exist.

    ``executescript`` is used (rather than ``execute``) because the DDL
    string contains multiple statements separated by semicolons, including
    the ``CREATE INDEX`` statements.  ``executescript`` handles multi-statement
    DDL correctly and commits automatically.

    Parameters
    ----------
    db_path :
        Path to the session SQLite database.
    """
    with sqlite3.connect(db_path) as conn:
        conn.executescript(_DDL)


# Call once at module load so log_human_review and fetch_recent_overrides
# never hit the hot path with a schema-creation round-trip.
_ensure_table()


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
    """Persist one human verdict for one company to the database.

    The derived columns ``agrees_with_llm``, ``agrees_with_python``, and
    ``override`` are computed here rather than in SQL so the storage format
    is self-contained — the leaderboard can aggregate them with simple
    ``SUM()`` without ``CASE`` expressions.

    Parameters
    ----------
    session_id :
        The 12-char hex session identifier from ``SessionStore``.
    prod_period :
        YYWW integer of the production period being reviewed.
    company :
        Company name (must match the name used in agent runs).
    reviewer_id :
        Analyst's initials or username (free text, no validation).
    llm_color :
        RAG colour string assigned by the LLM for this company.
    python_color :
        RAG colour string assigned by the Python engine.
    human_color :
        RAG colour string chosen by the human analyst.
    reasoning :
        Free-text explanation (empty string if the analyst agreed with LLM).
    confidence :
        Analyst confidence in their verdict, 1 (low) to 5 (high), default 3.
    db_path :
        Path to the SQLite database (default: ``data/session.db``).

    Examples
    --------
    >>> log_human_review(
    ...     session_id="a3f8c12de901",
    ...     prod_period=2523,
    ...     company="Babyfun",
    ...     reviewer_id="JD",
    ...     llm_color="green",
    ...     python_color="green",
    ...     human_color="green",
    ...     reasoning="",
    ...     confidence=4,
    ... )
    """
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT INTO human_reviews
               (session_id, prod_period, company, reviewed_at, reviewer_id,
                llm_color, python_color, human_color,
                agrees_with_llm, agrees_with_python, override, reasoning, confidence)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                session_id,
                prod_period,
                company,
                now,
                reviewer_id,
                llm_color,
                python_color,
                human_color,
                int(human_color == llm_color),
                int(human_color == python_color),
                int(
                    human_color != llm_color
                ),  # override = analyst changed the LLM verdict
                reasoning,
                confidence,
            ),
        )
        conn.commit()


def fetch_recent_overrides(n: int = 5, db_path: Path = SESSION_DB) -> list[dict]:
    """Return the N most recent cases where an analyst changed the LLM's verdict.

    Only rows with ``override = 1`` are returned — agreed verdicts carry no
    correction signal for the LLM.  Results are ordered newest-first so the
    most recent analyst judgement appears first in the few-shot block.

    Parameters
    ----------
    n :
        Maximum number of overrides to return (default 5).
    db_path :
        Path to the session SQLite database.

    Returns
    -------
    list[dict]
        Each dict has keys: prod_period, company, llm_color, human_color,
        reasoning, confidence.  Empty list if no overrides exist yet.

    Examples
    --------
    >>> overrides = fetch_recent_overrides(n=3)
    >>> overrides[0]["llm_color"]   # e.g. "green"
    'green'
    >>> overrides[0]["human_color"] # e.g. "yellow"
    'yellow'
    """
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """SELECT prod_period, company, llm_color, human_color, reasoning, confidence
               FROM human_reviews
               WHERE override = 1
               ORDER BY reviewed_at DESC
               LIMIT ?""",
            (n,),
        ).fetchall()
    return [
        {
            "prod_period": r[0],
            "company": r[1],
            "llm_color": r[2],
            "human_color": r[3],
            "reasoning": r[4] or "",
            "confidence": r[5],
        }
        for r in rows
    ]


def prompt_human_review(
    session_id: str,
    prod_period: int,
    llm_verdicts: list[dict],  # [{"company": ..., "color": ...}]
    python_verdicts: list[dict],
    db_path: Path = SESSION_DB,
    reviewer_id: str | None = None,
) -> None:
    """Run an interactive CLI prompt for a human analyst to review agent verdicts.

    For each company in ``llm_verdicts``, the analyst is shown the LLM and
    Python verdicts, then asked:
      1. Do you agree with the LLM? (y/n)
      2. If no: what is your verdict? (must be a valid colour)
      3. Any reasoning / notes?
      4. Confidence rating (1–5)

    All responses are immediately written to the database via
    ``log_human_review`` so a partial review is preserved if the process
    is interrupted mid-way.

    Parameters
    ----------
    session_id :
        The 12-char hex session identifier from the current agent run.
    prod_period :
        YYWW integer of the production period just reviewed by the agent.
    llm_verdicts :
        List of dicts from ``main.py``: ``[{"company": str, "color": str}]``.
    python_verdicts :
        Same structure, for the Python RAG engine's verdicts.
    db_path :
        Path to the session SQLite database.

    Examples
    --------
    Typical interactive flow (terminal I/O):
        ── Human Review ──────────────────────────────────────────
        Reviewer ID (initials / username): JD

          Babyfun
            Agent (LLM) : GREEN
            Python RAG  : GREEN
          Do you agree with the LLM verdict? (y/n): y
          Any notes? (Enter to skip): Looks good.
          Confidence 1–5: 5
          ✓ Saved — Babyfun: human=GREEN
        ── Review complete ───────────────────────────────────────
    """
    print("\n── Human Review ──────────────────────────────────────────")

    # Use the pre-supplied reviewer ID (from REVIEWER_ID in .env) if available;
    # otherwise fall back to the interactive prompt.
    if reviewer_id:
        print(f"Reviewer: {reviewer_id}")
    else:
        reviewer_id = input("Reviewer ID (initials / username): ").strip() or "unknown"

    # Build lookup for Python verdicts so we can display them per company
    # without a linear scan for each LLM verdict.
    python_by_company = {v["company"]: v["color"] for v in python_verdicts}

    review_start = time.monotonic()

    for verdict in llm_verdicts:
        company = verdict["company"]
        llm_color = verdict["color"]
        python_color = python_by_company.get(company, "n/a")

        print(f"\n  {company}")
        print(f"    Agent (LLM) : {llm_color.upper()}")
        print(f"    Python RAG  : {python_color.upper()}")

        agree = input("  Do you agree with the LLM verdict? (y/n): ").strip().lower()

        if agree == "y":
            human_color = llm_color
            reasoning = input("  Any notes? (Enter to skip): ").strip()
        else:
            # Loop until the analyst enters a recognised colour string.
            while True:
                human_color = (
                    input("  Your verdict (green / yellow / special_yellow / red): ")
                    .strip()
                    .lower()
                )
                if human_color in VALID_COLORS:
                    break
                print("  Invalid colour — please try again.")
            reasoning = input("  Why did you override? ").strip()

        # Loop until the analyst enters an integer in [1, 5].
        while True:
            try:
                confidence = int(input("  Confidence 1–5: ").strip())
                if 1 <= confidence <= 5:
                    break
            except ValueError:
                pass
            print("  Please enter a number between 1 and 5.")

        log_human_review(
            session_id=session_id,
            prod_period=prod_period,
            company=company,
            reviewer_id=reviewer_id,
            llm_color=llm_color,
            python_color=python_color,
            human_color=human_color,
            reasoning=reasoning,
            confidence=confidence,
            db_path=db_path,
        )
        print(f"  ✓ Saved — {company}: human={human_color.upper()}")

    review_duration = round(time.monotonic() - review_start)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE sessions SET review_duration_seconds = ? WHERE session_id = ?",
            (review_duration, session_id),
        )
        conn.commit()

    mins, secs = divmod(review_duration, 60)
    print(
        f"── Review complete — {mins}m {secs:02d}s  (KPI: analyst review time) ────\n"
    )
