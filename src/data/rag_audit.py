"""
Logs every RAG run to data/rag_audit.db so that LLM vs Python verdicts
can be compared over time and used to improve the rules.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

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
    conn.execute(_DDL)
    conn.commit()


def log_rag_run(
    prod_period: int,
    llm_results: list[dict],
    python_results: list[dict],
    db_path: Path = DB_PATH,
) -> None:
    """
    Persists one row per company per run.

    Each element of `llm_results` and `python_results` must be a dict with keys:
      company, color, justification, conditions (dict with c1..c4 bool values)
    """
    python_by_company = {r["company"]: r for r in python_results}
    now = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(db_path)
    _ensure_db(conn)

    rows = []
    for llm in llm_results:
        company = llm["company"]
        py = python_by_company.get(company, {})
        rows.append((
            now,
            prod_period,
            company,
            llm["color"],
            py.get("color", "unknown"),
            int(llm["color"] == py.get("color")),
            llm.get("justification"),
            py.get("justification"),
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
