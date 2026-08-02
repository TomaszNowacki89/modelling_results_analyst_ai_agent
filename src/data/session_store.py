"""
Three-tier session logging for every agent run.

All three tiers share the same ``session_id`` so any tier can be joined
or queried independently.  The recommended retrieval order — cheapest to
most expensive — is: tags → summaries → traces.

Tier 1  tags.db     — Deterministic keyword tags written at session end.
                       Near-zero storage cost; ideal for filtering and
                       aggregation without loading heavy payloads.
                       Example tags: ``"period:2523"``, ``"babyfun:green"``,
                       ``"market:babyfun:follows"``.

Tier 2  session.db  — Two tables:
                       * ``sessions``  — one row per run: start/end time,
                         prod_period, status, and an LLM-generated summary.
                       * ``step_log``  — one row per agent step (observe /
                         think / act): timing and a short result string.

Tier 3  traces.db   — Full prompt and response payloads.  Expensive to
                       query but necessary for debugging, replay, and
                       fine-tuning analysis.
                       * ``trace_steps`` — step-level I/O as JSON blobs.
                       * ``llm_calls``   — exact (anonymised) prompt text,
                         model response, token counts, and the anonymisation
                         mapping for every LLM call.
                       * ``token_usage`` — per-session token breakdown and
                         estimated cost; queried by ``--usage`` CLI flag.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import anthropic

import config

# Absolute paths derived from this file's location.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TAGS_DB = DATA_DIR / "tags.db"
SESSION_DB = DATA_DIR / "session.db"
TRACES_DB = DATA_DIR / "traces.db"


# ---------------------------------------------------------------------------
# DDL — table definitions created on first run if they don't exist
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
    session_id              TEXT PRIMARY KEY,
    started_at              TEXT NOT NULL,
    ended_at                TEXT,
    prod_period             INTEGER,
    status                  TEXT DEFAULT 'running',
    summary                 TEXT,
    review_duration_seconds INTEGER,
    estimated_cost_usd      REAL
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
    duration_ms    INTEGER,
    anon_mapping   TEXT
);
CREATE TABLE IF NOT EXISTS token_usage (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id            TEXT    NOT NULL,
    prod_period           INTEGER,
    logged_at             TEXT    NOT NULL,
    input_tokens          INTEGER NOT NULL,
    output_tokens         INTEGER NOT NULL,
    cache_read_tokens     INTEGER NOT NULL DEFAULT 0,
    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd    REAL    NOT NULL,
    model                 TEXT
);
CREATE INDEX IF NOT EXISTS idx_token_usage_session ON token_usage(session_id);
CREATE INDEX IF NOT EXISTS idx_token_usage_period  ON token_usage(prod_period);
"""


def _exec(db_path: Path, ddl: str) -> None:
    """Run a DDL script against a SQLite database, creating the file if absent.

    ``executescript`` wraps the entire script in a transaction; any syntax
    error aborts without partial changes.  This is only used for schema
    creation, never for data writes.

    Parameters
    ----------
    db_path :
        Path to the SQLite file (created automatically if it doesn't exist).
    ddl :
        Multi-statement DDL string (``CREATE TABLE IF NOT EXISTS …``).
    """
    with sqlite3.connect(db_path) as conn:
        conn.executescript(ddl)


def _now() -> str:
    """Return the current UTC time as an ISO 8601 string.

    All timestamps in the logging system use UTC to avoid DST ambiguity in
    duration calculations and to ensure consistent ordering across time zones.

    Returns
    -------
    str
        e.g. ``"2025-06-09T14:23:45.123456+00:00"``
    """
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# SessionStore
# ---------------------------------------------------------------------------


class SessionStore:
    """Manages the three logging tiers for a single agent run.

    Creating a ``SessionStore`` instance:
      - Generates a unique 12-character hex ``session_id``.
      - Ensures all three database files and their tables exist.
      - Records ``started_at`` immediately (before ``start()`` is called)
        so even failed runs have a meaningful start time in logs.

    The three-step lifecycle:
      1. ``__init__()``   — generate session_id, initialise databases.
      2. ``start()``      — write the session row once prod_period is known.
      3. ``finalize()``   — generate summary + tags, mark session complete.

    Examples
    --------
    >>> store = SessionStore()
    >>> store.session_id   # e.g. 'a3f8c12de901'
    'a3f8c12de901'
    >>> store.start(prod_period=2523)
    'a3f8c12de901'
    """

    def __init__(self) -> None:
        """Initialise session ID and ensure all database schemas exist.

        ``uuid.uuid4().hex[:12]`` gives 12 random hexadecimal characters —
        48 bits of entropy — which is more than enough to avoid collisions
        across thousands of runs while keeping log output readable.
        """
        # 12-char hex prefix of a UUID4: collision probability is negligible
        # (birthday problem: 50 % collision after ~4 billion sessions).
        self.session_id = uuid.uuid4().hex[:12]
        self._started_at = _now()

        # Create all three database files and their tables on first run.
        # ``IF NOT EXISTS`` makes these calls idempotent on subsequent runs.
        _exec(TAGS_DB, _TAGS_DDL)
        _exec(SESSION_DB, _SESSION_DDL)
        _exec(TRACES_DB, _TRACES_DDL)

        # Migrations: add columns to existing databases that pre-date them.
        # ALTER TABLE has no IF NOT EXISTS in SQLite, so we catch the
        # OperationalError that fires when the column already exists.
        with sqlite3.connect(SESSION_DB) as conn:
            for migration in (
                "ALTER TABLE sessions ADD COLUMN review_duration_seconds INTEGER",
                "ALTER TABLE sessions ADD COLUMN estimated_cost_usd REAL",
            ):
                try:
                    conn.execute(migration)
                    conn.commit()
                except sqlite3.OperationalError:
                    pass  # column already exists

        with sqlite3.connect(TRACES_DB) as conn:
            for migration in (
                "ALTER TABLE llm_calls ADD COLUMN anon_mapping TEXT",
                # Phase 2 (decision D2): think() and the summary now run on
                # different models, so each usage row records which model it
                # was billed against — --usage breaks cost down per model.
                "ALTER TABLE token_usage ADD COLUMN model TEXT",
                (
                    "CREATE TABLE IF NOT EXISTS token_usage ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "session_id TEXT NOT NULL, "
                    "prod_period INTEGER, "
                    "logged_at TEXT NOT NULL, "
                    "input_tokens INTEGER NOT NULL, "
                    "output_tokens INTEGER NOT NULL, "
                    "cache_read_tokens INTEGER NOT NULL DEFAULT 0, "
                    "cache_creation_tokens INTEGER NOT NULL DEFAULT 0, "
                    "estimated_cost_usd REAL NOT NULL"
                    ")"
                ),
            ):
                try:
                    conn.execute(migration)
                    conn.commit()
                except sqlite3.OperationalError:
                    pass  # column or table already exists

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start(self, prod_period: int) -> str:
        """Register the session in ``sessions`` table once prod_period is known.

        ``prod_period`` is not known at ``__init__`` time — it requires a DB
        query in the ``observe`` step.  This two-phase initialisation lets us
        create the ``SessionStore`` object eagerly while deferring the DB
        write until the period is available.

        Parameters
        ----------
        prod_period :
            YYWW integer of the production period being reviewed.

        Returns
        -------
        str
            The ``session_id`` (for the caller's convenience).

        Examples
        --------
        >>> store = SessionStore()
        >>> sid = store.start(2523)
        >>> sid == store.session_id
        True
        """
        self._prod_period = prod_period
        with sqlite3.connect(SESSION_DB) as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, started_at, prod_period, status) VALUES (?,?,?,?)",
                (self.session_id, self._started_at, prod_period, "running"),
            )
            conn.commit()
        return self.session_id

    def finalize(
        self,
        state,
        llm_decision,
        client: anthropic.Anthropic,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """Generate an LLM summary and deterministic tags, then close the session.

        This is always the last call in the agent lifecycle.  It:
          1. Calls ``_generate_summary`` (one cheap LLM API call).
          2. Calls ``_generate_tags`` (pure Python, no LLM).
          3. Updates the ``sessions`` row with ``ended_at``, ``status=completed``,
             and the summary text.
          4. Inserts all tags into ``tags.db``.

        Parameters
        ----------
        state :
            Fully populated ``AgentState`` from the ``observe`` step.
        llm_decision :
            ``LLMDecision`` returned by the ``think`` step.
        client :
            Initialised Anthropic client (shared with the main agent to avoid
            creating a second connection).
        """
        summary = _generate_summary(self.session_id, state, llm_decision, client)
        tags = _generate_tags(state, llm_decision)
        now = _now()

        # ── Update session row ───────────────────────────────────────
        with sqlite3.connect(SESSION_DB) as conn:
            conn.execute(
                "UPDATE sessions SET ended_at=?, status=?, summary=?, estimated_cost_usd=? WHERE session_id=?",
                (now, "completed", summary, estimated_cost_usd, self.session_id),
            )
            conn.commit()

        # ── Bulk-insert tags ─────────────────────────────────────────
        with sqlite3.connect(TAGS_DB) as conn:
            conn.executemany(
                "INSERT INTO tags (session_id, tag, created_at) VALUES (?,?,?)",
                [(self.session_id, tag, now) for tag in tags],
            )
            conn.commit()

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
        """Write a lightweight step summary to the ``step_log`` table.

        Duration is computed from the ``started_at`` ISO string (captured at
        the very beginning of the step) and the current time.  Converting
        both to Unix timestamps and subtracting avoids timezone arithmetic
        and works correctly across DST boundaries.

        Parameters
        ----------
        step_name :
            One of ``"observe"``, ``"think"``, ``"act"``.
        started_at :
            ISO timestamp captured at the start of the step (via ``_now()``).
        result_summary :
            One or two sentences describing what happened (used in the leaderboard
            and in manual debugging).
        status :
            Outcome code, default ``"ok"``; set to ``"error"`` on exceptions.

        Examples
        --------
        >>> store.log_step("observe", t0, "Fetched data for period 2523.", status="ok")
        """
        ended_at = _now()
        # Parse both ISO strings to Unix timestamps for millisecond arithmetic.
        start_ts = datetime.fromisoformat(started_at).timestamp()
        end_ts = datetime.fromisoformat(ended_at).timestamp()
        duration = int((end_ts - start_ts) * 1000)

        with sqlite3.connect(SESSION_DB) as conn:
            conn.execute(
                """INSERT INTO step_log
                   (session_id, step_name, started_at, ended_at, duration_ms, status, result_summary)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    step_name,
                    started_at,
                    ended_at,
                    duration,
                    status,
                    result_summary,
                ),
            )
            conn.commit()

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
        """Write full step I/O to the ``trace_steps`` table.

        Both ``input_data`` and ``output_data`` are serialised as JSON strings
        so they can be stored in a TEXT column and later parsed with
        ``json.loads`` or SQLite's ``json_extract()``.

        Parameters
        ----------
        step_name :
            Step identifier (``"observe"``, ``"think"``, or ``"act"``).
        input_data :
            Dict of inputs consumed by this step (e.g. prod_period, stat_weeks).
        output_data :
            Dict of outputs produced by this step (e.g. colour verdicts).
        duration_ms :
            Wall-clock duration of the step in milliseconds.

        Examples
        --------
        >>> store.log_trace(
        ...     "observe",
        ...     input_data={"prod_period": 2523, "stat_weeks": 26},
        ...     output_data={"python_rag": {"Babyfun": "green"}},
        ...     duration_ms=142,
        ... )
        """
        with sqlite3.connect(TRACES_DB) as conn:
            conn.execute(
                """INSERT INTO trace_steps
                   (session_id, step_name, timestamp, input_data, output_data, duration_ms)
                   VALUES (?,?,?,?,?,?)""",
                (
                    self.session_id,
                    step_name,
                    _now(),
                    json.dumps(input_data),
                    json.dumps(output_data),
                    duration_ms,
                ),
            )
            conn.commit()

    def log_llm_call(
        self,
        step_name: str,
        model: str,
        prompt: str,
        response: str,
        input_tokens: int,
        output_tokens: int,
        duration_ms: int,
        anon_mapping: dict | None = None,
    ) -> None:
        """Write the full LLM prompt and response to the ``llm_calls`` table.

        This is the most storage-intensive log entry: the full prompt can be
        several kilobytes, and the JSON response adds another few hundred bytes.
        All LLM calls are logged here, including the cheaper summary call in
        ``finalize()``.

        Parameters
        ----------
        step_name :
            Identifier of the agent step that triggered the LLM call.
        model :
            Model identifier string, e.g. ``"claude-haiku-4-5-20251001"``.
        prompt :
            The complete user-role prompt sent to the LLM (may contain
            anonymised company aliases rather than real names).
        response :
            The LLM response as a string (JSON for structured output calls,
            plain text for summary calls).
        input_tokens :
            Number of prompt tokens consumed (from ``response.usage``).
        output_tokens :
            Number of completion tokens generated.
        duration_ms :
            Wall-clock time for the API round-trip in milliseconds.
        anon_mapping :
            Forward mapping from real company name to alias used in this
            prompt (``{"Babyfun Ltd": "AmberFalcon", ...}``).  Stored as
            JSON so the anonymised prompt can be reconstructed during
            debugging without a re-run.  ``None`` when anonymisation is
            disabled.

        Examples
        --------
        >>> store.log_llm_call(
        ...     step_name="think", model="claude-haiku-4-5-20251001",
        ...     prompt="## Acceptance Rules\\n...",
        ...     response='{"verdicts": [...]}',
        ...     input_tokens=1200, output_tokens=300, duration_ms=850,
        ... )
        """
        with sqlite3.connect(TRACES_DB) as conn:
            conn.execute(
                """INSERT INTO llm_calls
                   (session_id, step_name, timestamp, model, prompt, response,
                    input_tokens, output_tokens, duration_ms, anon_mapping)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    step_name,
                    _now(),
                    model,
                    prompt,
                    response,
                    input_tokens,
                    output_tokens,
                    duration_ms,
                    json.dumps(anon_mapping) if anon_mapping else None,
                ),
            )
            conn.commit()

    def log_token_usage(
        self,
        prod_period: int,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int,
        cache_creation_tokens: int,
        estimated_cost_usd: float,
        model: str | None = None,
    ) -> None:
        """Persist one token-usage row per agent run to the ``token_usage`` table.

        Called by ``agent.py`` after each ``think()`` call so cumulative cost
        is recorded even if the session does not reach ``finalize()`` (e.g.
        a crash during ``act()``).  The ``--usage`` CLI flag queries this
        table to print aggregate statistics without re-running the agent.

        Parameters
        ----------
        prod_period :
            YYWW integer of the production period being reviewed.
        input_tokens :
            Total non-cached prompt tokens charged at the standard input rate.
        output_tokens :
            Completion tokens generated by the model.
        cache_read_tokens :
            Prompt tokens served from the Anthropic prompt cache (cheaper).
            Non-zero only when the stable system-prompt prefix exceeds
            Haiku's 4,096-token caching threshold.
        cache_creation_tokens :
            Tokens written into the cache on the first call of a session
            (one-off cost; cheaper than repeated full input).
        estimated_cost_usd :
            Computed cost in US dollars using the per-model rates from
            ``config.MODEL_PRICING`` (via ``config.compute_call_cost``).
        model :
            Model ID that served this call (e.g. ``config.THINK_MODEL``).
            ``None`` only for legacy rows written before the D2 model split.

        Examples
        --------
        >>> store.log_token_usage(
        ...     prod_period=2523,
        ...     input_tokens=1200, output_tokens=300,
        ...     cache_read_tokens=2600, cache_creation_tokens=0,
        ...     estimated_cost_usd=0.0014,
        ... )
        """
        with sqlite3.connect(TRACES_DB) as conn:
            conn.execute(
                """INSERT INTO token_usage
                   (session_id, prod_period, logged_at,
                    input_tokens, output_tokens,
                    cache_read_tokens, cache_creation_tokens,
                    estimated_cost_usd, model)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    prod_period,
                    _now(),
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_creation_tokens,
                    estimated_cost_usd,
                    model,
                ),
            )
            conn.commit()


# ---------------------------------------------------------------------------
# Token usage reporting (queried by --usage CLI flag)
# ---------------------------------------------------------------------------


def fetch_token_usage_report() -> dict:
    """Aggregate token usage statistics from all past sessions.

    Queries the ``token_usage`` table in ``traces.db`` and returns a
    summary dict with total spend, average cost per session, and the
    most recent N rows for trend display.

    Returns
    -------
    dict
        Keys: ``total_sessions``, ``total_cost_usd``, ``avg_cost_usd``,
        ``total_input_tokens``, ``total_output_tokens``,
        ``total_cache_read_tokens``, ``recent`` (list of dicts, newest first).
        All token counts are cumulative across all sessions.

    Examples
    --------
    >>> report = fetch_token_usage_report()
    >>> report["total_sessions"]
    12
    >>> report["avg_cost_usd"]  # e.g. 0.0021
    0.0021
    """
    if not TRACES_DB.exists():
        return {
            "total_sessions": 0,
            "total_cost_usd": 0.0,
            "avg_cost_usd": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cache_read_tokens": 0,
            "recent": [],
        }

    with sqlite3.connect(TRACES_DB) as conn:
        conn.row_factory = sqlite3.Row

        # Check table exists (traces.db may pre-date the token_usage table).
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "token_usage" not in tables:
            return {
                "total_sessions": 0,
                "total_cost_usd": 0.0,
                "avg_cost_usd": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_cache_read_tokens": 0,
                "recent": [],
            }

        totals = conn.execute("""SELECT
                COUNT(DISTINCT session_id)  AS sessions,
                SUM(estimated_cost_usd)     AS cost,
                SUM(input_tokens)           AS inp,
                SUM(output_tokens)          AS out,
                SUM(cache_read_tokens)      AS cached
               FROM token_usage""").fetchone()

        recent = conn.execute("""SELECT session_id, prod_period, logged_at,
                      input_tokens, output_tokens,
                      cache_read_tokens, estimated_cost_usd
               FROM token_usage
               ORDER BY id DESC LIMIT 10""").fetchall()

        # Per-model cost breakdown (D2: think() on Sonnet, summary on Haiku).
        # The model column arrived via migration, so a traces.db written by an
        # older version — and never touched by SessionStore since — may lack
        # it; degrade to an empty breakdown rather than crashing --usage.
        try:
            by_model_rows = conn.execute("""SELECT COALESCE(model, 'unknown') AS model,
                          COUNT(*)                 AS calls,
                          SUM(estimated_cost_usd)  AS cost
                   FROM token_usage GROUP BY model ORDER BY cost DESC""").fetchall()
        except sqlite3.OperationalError:
            by_model_rows = []

    n = totals["sessions"] or 0
    cost = totals["cost"] or 0.0
    return {
        "total_sessions": n,
        "total_cost_usd": cost,
        "avg_cost_usd": cost / n if n else 0.0,
        "total_input_tokens": totals["inp"] or 0,
        "total_output_tokens": totals["out"] or 0,
        "total_cache_read_tokens": totals["cached"] or 0,
        "by_model": [dict(r) for r in by_model_rows],
        "recent": [dict(r) for r in recent],
    }


# ---------------------------------------------------------------------------
# Tag generation (deterministic — no LLM)
# ---------------------------------------------------------------------------


def _generate_tags(state, llm_decision) -> list[str]:
    """Build a list of keyword tags from the session's data and verdicts.

    Tags are purely deterministic: given the same state and decision, the
    same tags are always produced.  This makes them reliable for filtering
    and aggregation in the leaderboard without any LLM-induced variability.

    Tag taxonomy (prefixed by category):
      ``period:<YYWW>``                    — production period
      ``<company_key>:<color>``            — LLM colour per company
      ``llm_python:<company_key>:agreed``  — LLM and Python matched
      ``llm_python:<company_key>:disagreed`` — LLM and Python differed
      ``stat_range_failed:<company_key>``  — Condition 1 failed
      ``market_trend_failed:<company_key>``— Condition 2 failed
      ``large_change:<company_key>``       — Condition 3 failed
      ``data_share_failed:<company_key>``  — Condition 4 failed
      ``market:<company_key>:<verdict>``   — trend verdict
      ``outside:<metric>:<company_key>``   — metric outside 2σ boundary

    Parameters
    ----------
    state :
        Fully populated ``AgentState``.
    llm_decision :
        ``LLMDecision`` from the ``think`` step.

    Returns
    -------
    list[str]
        Flat list of tag strings ready for bulk insert into ``tags.db``.

    Examples
    --------
    >>> tags = _generate_tags(state, decision)
    >>> "period:2523" in tags
    True
    >>> "babyfun:green" in tags  # if Babyfun was assigned green
    True
    """
    tags = [f"period:{state.python_rag.prod_period}"]

    # Skill-invocation tags (Phase 2, plan §1.4): one tag per DISTINCT skill
    # used during think(), preserving first-use order.  getattr with a default
    # keeps this backward-compatible with states that pre-date the field.
    seen_skills: set = set()
    for skill_name in getattr(state, "skills_used", []) or []:
        if skill_name not in seen_skills:
            seen_skills.add(skill_name)
            tags.append(f"skill:{skill_name}")

    # Build a Python-verdict lookup so we can tag agreement per company
    # without a nested loop.
    python_by_company = {r.company: r for r in state.python_rag.results}

    for v in llm_decision.verdicts:
        # Normalise company name for tag keys: lowercase + underscores so
        # "Happybaby Ltd" → "happybaby_ltd" and tags are shell-safe.
        company_key = v.company.lower().replace(" ", "_")
        tags.append(f"{company_key}:{v.color.value}")

        # Agreement tag: one of "agreed" or "disagreed" per company.
        py = python_by_company.get(v.company)
        if py:
            agree = "agreed" if v.color.value == py.color.value else "disagreed"
            tags.append(f"llm_python:{company_key}:{agree}")

        # Failed condition tags — used by the leaderboard to compute
        # per-condition failure rates without parsing JSON conditions blobs.
        c = v.conditions
        if not c.condition_1_stat_range_met:
            tags.append(f"stat_range_failed:{company_key}")
        if not c.condition_2_market_trend_met:
            tags.append(f"market_trend_failed:{company_key}")
        if not c.condition_3_relative_change_met:
            tags.append(f"large_change:{company_key}")
        if not c.condition_4_data_share_met:
            tags.append(f"data_share_failed:{company_key}")

    # Market trend verdict per company.
    for r in state.trend.results:
        company_key = r.company.lower().replace(" ", "_")
        tags.append(f"market:{company_key}:{r.verdict.value}")

    # Metrics outside the 2σ boundary: only "outside" is tagged; "range_2"
    # is too noisy (many normal weeks brush range_2) and would drown signal
    # in the leaderboard tag cloud.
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


def _generate_summary(
    session_id: str, state, llm_decision, client: anthropic.Anthropic
) -> str:
    """Generate a 2–3 sentence plain-English summary of the session using the LLM.

    The summary is stored in the ``sessions`` table and is the cheapest way
    to get a human-readable overview of a past session without loading the
    full trace payloads.

    The input to the LLM is a structured plain-text block (not the full
    prompt) so the summary call costs ~100–150 tokens — well under the
    limit set by ``_SUMMARY_TOKENS``.

    Parameters
    ----------
    session_id :
        The 12-char hex session identifier (included in the input so the
        LLM can reference it if needed).
    state :
        Fully populated ``AgentState``.
    llm_decision :
        ``LLMDecision`` from the ``think`` step.
    client :
        Shared Anthropic client instance.

    Returns
    -------
    str
        2–3 sentence summary, stripped of leading/trailing whitespace.

    Examples
    --------
    >>> summary = _generate_summary(session_id, state, decision, client)
    >>> len(summary) > 50
    True
    """
    python_by_company = {r.company: r for r in state.python_rag.results}

    # Build a compact structured context block — just enough for the LLM
    # to write a meaningful summary without seeing the full prompt.
    lines = [
        f"Session: {session_id}",
        f"Period:  {state.python_rag.prod_period}",
    ]
    for v in llm_decision.verdicts:
        py = python_by_company.get(v.company)
        agreed = py and v.color.value == py.color.value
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

    # Append failed conditions so the summary can mention specific issues
    # (e.g. "stat_range failed for Happybaby").
    for v in llm_decision.verdicts:
        failed = [
            name
            for name, met in [
                ("stat_range", v.conditions.condition_1_stat_range_met),
                ("market_trend", v.conditions.condition_2_market_trend_met),
                ("rel_change", v.conditions.condition_3_relative_change_met),
                ("data_share", v.conditions.condition_4_data_share_met),
            ]
            if not met
        ]
        if failed:
            lines.append(f"{v.company} failed conditions: {', '.join(failed)}")

    response = client.messages.create(
        model=config.SUMMARY_MODEL,
        max_tokens=config.SUMMARY_TOKENS,
        temperature=0,
        system=_SUMMARY_SYSTEM,
        messages=[{"role": "user", "content": "\n".join(lines)}],
    )
    block = response.content[0]
    # The summary call uses a plain text system + user message (no tool use),
    # so the first content block is always a TextBlock.
    return block.text.strip() if isinstance(block, anthropic.types.TextBlock) else ""
