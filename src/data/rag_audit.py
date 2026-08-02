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

Agreement-rate alerting
-----------------------
``check_agreement_alert()`` examines the ``agreed`` column across the most
recent N rows (configurable window) and emits a console warning when the
LLM/Python agreement rate falls below a configurable threshold.

Why this matters: a sustained drop in agreement is the earliest observable
signal that the LLM's reasoning has drifted from the deterministic Python
rules — either because the rules.md was edited, the underlying data
distribution shifted, or the model began interpreting a rule differently.
Catching this drift early (before it accumulates into unreliable verdicts)
allows analysts to trigger the ``--refine-rules`` cycle or investigate
specific periods in the period-analysis notebook.

Configuration (via .env or environment variables):
  AGREEMENT_ALERT_THRESHOLD — float 0–1, default 0.70 (70 %)
  AGREEMENT_ALERT_WINDOW    — int, default 10 (last 10 company-verdict rows)
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# Absolute path so the module works regardless of the working directory.
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "rag_audit.db"

# ── Agreement-alert defaults ───────────────────────────────────────────────
# These are read at call time (not import time) so .env changes take effect
# without restarting the process.  CLI callers can also pass overrides.
_DEFAULT_ALERT_THRESHOLD = 0.70  # warn if agreement drops below 70 %
_DEFAULT_ALERT_WINDOW = 10  # examine the last 10 company-verdict rows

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

    Also applies the Phase 2 ``skills_used`` migration: a JSON array of the
    skill names invoked during think() for this run's verdicts.  Recording it
    per row is what lets the leaderboard SEGMENT agreement rates into
    skills-assisted vs plain runs (plan §4.3) — a skills-assisted LLM sees
    more than the Python cross-check does, so its disagreements mean
    something different and must not be pooled blindly.

    Parameters
    ----------
    conn :
        Open SQLite connection (not yet committed).
    """
    conn.execute(_DDL)
    # ALTER TABLE has no IF NOT EXISTS in SQLite — catch the OperationalError
    # that fires when the column already exists (same idiom as SessionStore).
    try:
        conn.execute("ALTER TABLE rag_audit ADD COLUMN skills_used TEXT")
    except sqlite3.OperationalError:
        pass  # column already exists
    conn.commit()


def log_rag_run(
    prod_period: int,
    llm_results: list[dict],
    python_results: list[dict],
    db_path: Path = DB_PATH,
    skills_used: list[str] | None = None,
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
    skills_used :
        Names of the skills the LLM invoked during think() for this run,
        in call order (may contain repeats).  Stored as a JSON array on every
        row of the run; ``None``/empty means a plain (non-skills) run and is
        stored as NULL so segmentation queries can use ``skills_used IS NULL``.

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
    now = datetime.now(timezone.utc).isoformat()

    # Serialise once for the whole run: skills apply to the run, not to one
    # company, so every row of this run carries the same value.  NULL (not
    # "[]") for plain runs keeps segmentation queries simple.
    skills_json = json.dumps(skills_used) if skills_used else None

    rows = []
    for llm in llm_results:
        company = llm["company"]
        py = python_by_company.get(company, {})
        rows.append(
            (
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
                skills_json,
            )
        )

    with sqlite3.connect(db_path) as conn:
        _ensure_db(conn)
        conn.executemany(
            """INSERT INTO rag_audit
               (logged_at, prod_period, company,
                llm_color, python_color, agreed,
                llm_justification, python_justification,
                llm_conditions, python_conditions, skills_used)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        conn.commit()


def check_agreement_alert(
    db_path: Path = DB_PATH,
    threshold: float | None = None,
    window: int | None = None,
) -> bool:
    """Check whether LLM/Python agreement has dropped below the alert threshold.

    Examines the ``agreed`` column for the most recent ``window`` rows in
    ``rag_audit.db`` and computes the agreement rate.  If the rate falls
    below ``threshold``, a warning is printed to stdout and this function
    returns ``True`` (alert fired).

    This is called automatically at the end of ``ModellingAgent.act()`` so
    every run self-monitors.  The warning text is designed to be actionable:
    it names the alert window and threshold so the analyst can cross-check
    in the leaderboard or trigger ``--refine-rules``.

    Why a sliding window instead of all-time agreement?
    A deteriorating model will drag the all-time rate down slowly, masking
    the recent trend.  A window of 10 rows (roughly 5 production periods for
    two companies) gives early warning while filtering single-period outliers.

    Parameters
    ----------
    db_path :
        Path to ``rag_audit.db`` (default: the project-level database file).
    threshold :
        Minimum acceptable agreement rate as a fraction (0–1).  Defaults to
        ``AGREEMENT_ALERT_THRESHOLD`` env var, or ``0.70`` if not set.
    window :
        Number of most-recent rows to examine.  Defaults to
        ``AGREEMENT_ALERT_WINDOW`` env var, or ``10`` if not set.

    Returns
    -------
    bool
        ``True`` if an alert was fired (agreement < threshold), ``False``
        if agreement is healthy or if there are not enough rows to evaluate.

    Examples
    --------
    >>> # Called automatically by ModellingAgent.act(); can also be run
    >>> # standalone for monitoring checks:
    >>> fired = check_agreement_alert()
    >>> fired
    False  # no alert when agreement is healthy
    """
    # Resolve threshold and window from env vars if not explicitly passed.
    # We read env at call time rather than import time so .env changes are
    # picked up without restarting the process.
    if threshold is None:
        try:
            threshold = float(
                os.getenv("AGREEMENT_ALERT_THRESHOLD", _DEFAULT_ALERT_THRESHOLD)
            )
        except (ValueError, TypeError):
            threshold = _DEFAULT_ALERT_THRESHOLD

    if window is None:
        try:
            window = int(os.getenv("AGREEMENT_ALERT_WINDOW", _DEFAULT_ALERT_WINDOW))
        except (ValueError, TypeError):
            window = _DEFAULT_ALERT_WINDOW

    if not db_path.exists():
        # Database has not been created yet — no data to evaluate.
        return False

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT agreed FROM (SELECT agreed FROM rag_audit ORDER BY id DESC LIMIT ?)",
            (window,),
        ).fetchall()

    if len(rows) < 2:
        # Not enough history to make a meaningful assessment.
        return False

    n_agreed = sum(r[0] for r in rows)
    actual_rate = n_agreed / len(rows)

    if actual_rate < threshold:
        pct_actual = round(actual_rate * 100, 1)
        pct_threshold = round(threshold * 100, 1)
        print(
            f"\n⚠️  AGREEMENT ALERT — LLM/Python agreement is {pct_actual}% "
            f"across the last {len(rows)} verdicts "
            f"(threshold: {pct_threshold}%).\n"
            f"   Consider running '--leaderboard' to inspect the trend, or\n"
            f"   '--refine-rules' to review rules alignment.\n"
        )
        return True

    return False
