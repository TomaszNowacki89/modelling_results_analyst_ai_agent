"""
Holdout evaluation set: database setup and access helpers.

The holdout_set table stores analyst-labelled ground-truth RAG verdicts for
periods 2401-2452.  These labels are used to measure agent accuracy via
precision/recall per colour once the evaluation harness is built.

Storing the four condition flags alongside the colour lets you separately
audit whether the agent's condition assessments match the analyst's, not
just whether the final colour agrees.
"""

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

HOLDOUT_DB = Path(__file__).resolve().parents[2] / "data" / "holdout.db"

_CREATE_TABLE = """
    CREATE TABLE IF NOT EXISTS holdout_set (
        period                          INTEGER NOT NULL,
        company                         TEXT    NOT NULL,
        analyst_color                   TEXT    NOT NULL,
        condition_1_stat_range_met      INTEGER NOT NULL,
        condition_2_market_trend_met    INTEGER NOT NULL,
        condition_3_relative_change_met INTEGER NOT NULL,
        condition_4_data_share_met      INTEGER NOT NULL,
        notes                           TEXT,
        labelled_at                     TEXT    NOT NULL,
        PRIMARY KEY (period, company)
    )
"""


def _ensure_db(db_path: Path = HOLDOUT_DB) -> None:
    os.makedirs(db_path.parent, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(_CREATE_TABLE)
        conn.commit()


def save_holdout_label(
    period: int,
    company: str,
    analyst_color: str,
    condition_1: bool,
    condition_2: bool,
    condition_3: bool,
    condition_4: bool,
    notes: str | None = None,
    db_path: Path = HOLDOUT_DB,
) -> None:
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO holdout_set
               (period, company, analyst_color,
                condition_1_stat_range_met, condition_2_market_trend_met,
                condition_3_relative_change_met, condition_4_data_share_met,
                notes, labelled_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                period,
                company,
                analyst_color,
                int(condition_1),
                int(condition_2),
                int(condition_3),
                int(condition_4),
                notes or None,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def already_labelled(period: int, company: str, db_path: Path = HOLDOUT_DB) -> bool:
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM holdout_set WHERE period = ? AND company = ?",
            (period, company),
        ).fetchone()
    return row is not None


def fetch_holdout_labels(db_path: Path = HOLDOUT_DB) -> list[dict]:
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM holdout_set ORDER BY period, company"
        ).fetchall()
    return [dict(r) for r in rows]
