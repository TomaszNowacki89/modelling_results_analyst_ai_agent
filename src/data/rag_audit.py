"""
Audit log for LLM vs Python RAG verdicts.

Writes one row per company per agent run to ``data/rag_audit.db`` so that
LLM and Python verdicts can be compared over time.  This data is the primary
source for the leaderboard's agreement-rate statistics and condition failure
rates.

Table: ``rag_audit``
--------------------
  id                   — auto-increment primary key
  logged_at            — UTC ISO timestamp of the run
  prod_period          — YYWW period being reviewed
  company              — company name
  llm_color            — RAG colour assigned by the LLM
  python_color         — RAG colour assigned by the Python engine
  agreed               — 1 if colours match, 0 if they differ
  llm_justification    — LLM's one-sentence explanation
  python_justification — Python engine's one-sentence explanation
  llm_conditions       — JSON dict {c1, c2, c3, c4} booleans from LLM
  python_conditions    — JSON dict {c1, c2, c3, c4} booleans from Python

The ``agreed`` column is denormalised (could be computed from the colours)
but is stored explicitly for fast aggregate queries in the leaderboard.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# Absolute path so the module works regardless of the working directory.
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "rag_audit.db"

_DDL = """
CREATE TABLE IF NOT EXISTS rag_audit (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at            TEXT    NOT NULL,
    prod_period          INTEGER NOT NULL,
    company              TEXT    NOT NULL,
    llm_color            TEXT    NOT NULL,
    python_color         TEXT    NOT NULL,
    agreed               INTEGER NOT NULL,   -- 1 = agree, 0 = disagree
    llm_justification    TEXT,
    python_justification TEXT,
    llm_conditions       TEXT,               -- JSON: {c1, c2, c3, c4}
    python_conditions    TEXT                -- JSON: {c1, c2, c3, c4}
);
"""


def _ensure_db(conn: sqlite3.Connection) -> None:
    """Create the ``rag_audit`` table if it does not already exist.

    ``CREATE TABLE IF NOT EXISTS`` is idempotent, so calling this on every
    ``log_rag_run`` invocation is safe and avoids a separate schema-migration
    layer for this simple single-table database.

    Parameters
    ----------
    conn :
        Open SQLite connection (not yet committed).
    """
    conn.execute(_DDL)
    conn.commit()


def log_rag_run(
    prod_period:    int,
    llm_results:    list[dict],
    python_results: list[dict],
    db_path:        Path = DB_PATH,
) -> None:
    """Persist one audit row per company for a single agent run.

    The function joins ``llm_results`` and ``python_results`` by company name
    and writes a single INSERT per company.  If a company appears in the LLM
    results but not in the Python results (e.g. data alignment issue), the
    Python fields are stored as ``"unknown"`` / empty.

    Parameters
    ----------
    prod_period :
        YYWW integer of the production period being logged.
    llm_results :
        List of dicts, one per company.  Required keys:
          - ``company``       (str)  — company name
          - ``color``         (str)  — RAG colour string
          - ``justification`` (str)  — one-sentence explanation
          - ``conditions``    (dict) — ``{c1: bool, c2: bool, c3: bool, c4: bool}``
    python_results :
        Same structure as ``llm_results`` for the Python RAG engine output.
    db_path :
        Path to the audit SQLite database (default: ``data/rag_audit.db``).

    Examples
    --------
    >>> log_rag_run(
    ...     prod_period=2523,
    ...     llm_results=[{
    ...         "company": "Babyfun", "color": "green",
    ...         "justification": "All conditions met.",
    ...         "conditions": {"c1": True, "c2": True, "c3": True, "c4": True},
    ...     }],
    ...     python_results=[{
    ...         "company": "Babyfun", "color": "green",
    ...         "justification": "All four conditions met.",
    ...         "conditions": {"c1": True, "c2": True, "c3": True, "c4": True},
    ...     }],
    ... )
    """
    # Build a lookup dict for Python results so we can join by company name
    # in O(1) rather than scanning the list for each LLM result.
    python_by_company = {r["company"]: r for r in python_results}
    now               = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(db_path)
    _ensure_db(conn)

    rows = []
    for llm in llm_results:
        company = llm["company"]
        py      = python_by_company.get(company, {})
        rows.append((
            now,
            prod_period,
            company,
            llm["color"],
            py.get("color", "unknown"),
            # Store the agreement flag as an integer (1/0) so SQL COUNT and
            # SUM aggregates work natively without a CASE expression.
            int(llm["color"] == py.get("color")),
            llm.get("justification"),
            py.get("justification"),
            # Serialise the conditions dicts as JSON strings; SQLite has no
            # native dict type, but JSON strings are queryable via json_extract().
            json.dumps(llm.get("conditions", {})),
            json.dumps(py.get("conditions", {})),
        ))

    conn.executemany(
        """INSERT INTO rag_audit
           (logged_at, prod_period, company,
            llm_color, python_color, agreed,
            llm_justification, python_justification,
            llm_conditions, python_conditions)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )
    conn.commit()
    conn.close()
