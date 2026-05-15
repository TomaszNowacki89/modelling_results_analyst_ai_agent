"""
Three-tier session logging:

  Tier 1  tags.db     — deterministic tags, near-zero fetch cost
  Tier 2  session.db  — LLM-generated summaries + step outcomes
  Tier 3  traces.db   — full prompts, responses, and step I/O

All three tables share the same session_id so any tier can be joined
or fetched independently. Retrieval order: tags → summaries → traces.
"""

import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TAGS_DB    = DATA_DIR / "tags.db"
SESSION_DB = DATA_DIR / "session.db"
TRACES_DB  = DATA_DIR / "traces.db"

_SUMMARY_MODEL  = "gpt-4o-mini"
_SUMMARY_TOKENS = 150

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_TAGS_DDL = """
CREATE TABLE IF NOT EXISTS tags (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    tag        TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tags_session ON tags(session_id);
CREATE INDEX IF NOT EXISTS idx_tags_tag     ON tags(tag);
"""

_SESSION_DDL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    prod_period INTEGER,
    status      TEXT DEFAULT 'running',
    summary     TEXT
);
CREATE TABLE IF NOT EXISTS step_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT NOT NULL,
    step_name      TEXT NOT NULL,
    started_at     TEXT NOT NULL,
    ended_at       TEXT,
    duration_ms    INTEGER,
    status         TEXT,
    result_summary TEXT
);
"""

_TRACES_DDL = """
CREATE TABLE IF NOT EXISTS trace_steps (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    step_name   TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    input_data  TEXT,
    output_data TEXT,
    duration_ms INTEGER
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT    NOT NULL,
    step_name      TEXT    NOT NULL,
    timestamp      TEXT    NOT NULL,
    model          TEXT,
    prompt         TEXT,
    response       TEXT,
    input_tokens   INTEGER,
    output_tokens  INTEGER,
    duration_ms    INTEGER
);
"""


def _exec(db_path: Path, ddl: str) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(ddl)
    conn.commit()
    conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# SessionStore
# ---------------------------------------------------------------------------

class SessionStore:
    """Manages the three logging tiers for a single agent run."""

    def __init__(self) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self._started_at = _now()
        _exec(TAGS_DB, _TAGS_DDL)
        _exec(SESSION_DB, _SESSION_DDL)
        _exec(TRACES_DB, _TRACES_DDL)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start(self, prod_period: int) -> str:
        """Register the session. Returns session_id."""
        self._prod_period = prod_period
        conn = sqlite3.connect(SESSION_DB)
        conn.execute(
            "INSERT INTO sessions (session_id, started_at, prod_period, status) VALUES (?,?,?,?)",
            (self.session_id, self._started_at, prod_period, "running"),
        )
        conn.commit()
        conn.close()
        return self.session_id

    def finalize(self, state, llm_decision, client: OpenAI) -> None:
        """Generate summary (LLM), generate tags (deterministic), close session."""
        summary = _generate_summary(self.session_id, state, llm_decision, client)
        tags    = _generate_tags(state, llm_decision)
        now     = _now()

        # Write summary to session.db
        conn = sqlite3.connect(SESSION_DB)
        conn.execute(
            "UPDATE sessions SET ended_at=?, status=?, summary=? WHERE session_id=?",
            (now, "completed", summary, self.session_id),
        )
        conn.commit()
        conn.close()

        # Write tags to tags.db
        conn = sqlite3.connect(TAGS_DB)
        conn.executemany(
            "INSERT INTO tags (session_id, tag, created_at) VALUES (?,?,?)",
            [(self.session_id, tag, now) for tag in tags],
        )
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Tier 2 — step log (session.db)
    # ------------------------------------------------------------------

    def log_step(
        self,
        step_name: str,
        started_at: str,
        result_summary: str,
        status: str = "ok",
    ) -> None:
        ended_at = _now()
        start_ts = datetime.fromisoformat(started_at).timestamp()
        end_ts   = datetime.fromisoformat(ended_at).timestamp()
        duration = int((end_ts - start_ts) * 1000)

        conn = sqlite3.connect(SESSION_DB)
        conn.execute(
            """INSERT INTO step_log
               (session_id, step_name, started_at, ended_at, duration_ms, status, result_summary)
               VALUES (?,?,?,?,?,?,?)""",
            (self.session_id, step_name, started_at, ended_at, duration, status, result_summary),
        )
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Tier 3 — full traces (traces.db)
    # ------------------------------------------------------------------

    def log_trace(
        self,
        step_name: str,
        input_data: dict,
        output_data: dict,
        duration_ms: int,
    ) -> None:
        conn = sqlite3.connect(TRACES_DB)
        conn.execute(
            """INSERT INTO trace_steps
               (session_id, step_name, timestamp, input_data, output_data, duration_ms)
               VALUES (?,?,?,?,?,?)""",
            (
                self.session_id, step_name, _now(),
                json.dumps(input_data), json.dumps(output_data), duration_ms,
            ),
        )
        conn.commit()
        conn.close()

    def log_llm_call(
        self,
        step_name: str,
        model: str,
        prompt: str,
        response: str,
        input_tokens: int,
        output_tokens: int,
        duration_ms: int,
    ) -> None:
        conn = sqlite3.connect(TRACES_DB)
        conn.execute(
            """INSERT INTO llm_calls
               (session_id, step_name, timestamp, model, prompt, response,
                input_tokens, output_tokens, duration_ms)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                self.session_id, step_name, _now(), model,
                prompt, response, input_tokens, output_tokens, duration_ms,
            ),
        )
        conn.commit()
        conn.close()


# ---------------------------------------------------------------------------
# Tag generation (deterministic — no LLM)
# ---------------------------------------------------------------------------

def _generate_tags(state, llm_decision) -> list[str]:
    tags = [f"period:{state.python_rag.prod_period}"]

    python_by_company = {r.company: r for r in state.python_rag.results}

    for v in llm_decision.verdicts:
        company_key = v.company.lower().replace(" ", "_")
        tags.append(f"{company_key}:{v.color.value}")

        # LLM vs Python agreement
        py = python_by_company.get(v.company)
        if py:
            agree = "agreed" if v.color.value == py.color.value else "disagreed"
            tags.append(f"llm_python:{company_key}:{agree}")

        # Failed conditions
        c = v.conditions
        if not c.condition_1_stat_range_met:
            tags.append(f"stat_range_failed:{company_key}")
        if not c.condition_2_market_trend_met:
            tags.append(f"market_trend_failed:{company_key}")
        if not c.condition_3_relative_change_met:
            tags.append(f"large_change:{company_key}")
        if not c.condition_4_data_share_met:
            tags.append(f"data_share_failed:{company_key}")

    # Market trend per company
    for r in state.trend.results:
        company_key = r.company.lower().replace(" ", "_")
        tags.append(f"market:{company_key}:{r.verdict.value}")

    # Statistical range flags (outside only — range_2 is noise)
    for a in state.stats.assessments:
        company_key = a.company.lower().replace(" ", "_")
        for metric in ("wrmsle", "input_data_share", "wpse", "wpse_total"):
            m = getattr(a, metric)
            if m.range_category.value == "outside":
                tags.append(f"outside:{metric}:{company_key}")

    return tags


# ---------------------------------------------------------------------------
# Summary generation (cheap LLM call)
# ---------------------------------------------------------------------------

_SUMMARY_SYSTEM = (
    "Summarise this modelling results review session in 2-3 sentences. "
    "Cover: production period, RAG colours assigned per company, key issues "
    "flagged, and whether the LLM and Python RAG agreed."
)


def _generate_summary(session_id: str, state, llm_decision, client: OpenAI) -> str:
    python_by_company = {r.company: r for r in state.python_rag.results}

    lines = [
        f"Session: {session_id}",
        f"Period:  {state.python_rag.prod_period}",
    ]
    for v in llm_decision.verdicts:
        py       = python_by_company.get(v.company)
        agreed   = py and v.color.value == py.color.value
        py_color = py.color.value if py else "n/a"
        lines.append(
            f"{v.company}: LLM={v.color.value.upper()}  Python={py_color.upper()}  "
            f"{'✓ agreed' if agreed else '✗ DISAGREED'}"
        )

    for r in state.trend.results:
        lines.append(
            f"Market ({r.company}): {r.verdict.value}  "
            f"modelling {r.modelling_change_pct:+.1f}% / market {r.market_change_pct:+.1f}%"
        )

    for v in llm_decision.verdicts:
        failed = [
            name for name, met in [
                ("stat_range",    v.conditions.condition_1_stat_range_met),
                ("market_trend",  v.conditions.condition_2_market_trend_met),
                ("rel_change",    v.conditions.condition_3_relative_change_met),
                ("data_share",    v.conditions.condition_4_data_share_met),
            ] if not met
        ]
        if failed:
            lines.append(f"{v.company} failed conditions: {', '.join(failed)}")

    response = client.chat.completions.create(
        model=_SUMMARY_MODEL,
        messages=[
            {"role": "system", "content": _SUMMARY_SYSTEM},
            {"role": "user",   "content": "\n".join(lines)},
        ],
        max_tokens=_SUMMARY_TOKENS,
        temperature=0,
    )
    return response.choices[0].message.content.strip()
