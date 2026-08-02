"""
MLOps leaderboard — four levels of insight into agent performance.

Reads from all three runtime databases to build a comprehensive view of how
well the RAG agent has been performing across all historical runs.

Level overview
--------------
L1  Overall Health
      Colour distribution (how often GREEN / YELLOW / SPECIAL YELLOW / RED)
      Agreement rates between LLM, Python, and human verdicts
L2  Per-Colour Detail
      For each colour: session count, agreement rate, top failed conditions,
      most-recent periods, and common keyword tags
L3  Agent Quality
      Bias direction: is the LLM systematically stricter or looser than Python?
      Condition failure rates across all sessions
L4  Human Validation (ground-ish truth)
      How often does a human analyst agree with the LLM / Python?
      Override direction histogram (e.g. GREEN → YELLOW: 3 times)
      Average reviewer confidence

Data sources
------------
  rag_audit.db  — LLM vs Python verdicts (primary L1 / L2 / L3 source)
  session.db    — Human reviews (L4 source)
  tags.db       — Keyword tags for L2 tag cloud
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from data.rag_audit import DB_PATH as AUDIT_DB
from data.session_store import SESSION_DB, TAGS_DB

# Canonical colour order: from best to worst.
# Used to enforce consistent ordering in all output structures.
_COLORS = ("green", "yellow", "special_yellow", "red")

# Numeric rank for each colour, ascending = worse outcome.
# Used in the agent-quality calculation to determine which engine was
# "stricter" (assigned a worse/higher-rank colour).
_COLOR_RANK = {"green": 0, "yellow": 1, "special_yellow": 2, "red": 3}


# ---------------------------------------------------------------------------
# Pydantic models — the full leaderboard data model
# ---------------------------------------------------------------------------


class ColourCount(BaseModel):
    """Count and percentage for one RAG colour across all sessions.

    Attributes
    ----------
    color :
        RAG colour string (e.g. ``"green"``).
    count :
        Number of rag_audit rows with this LLM colour.
    pct :
        Percentage of total rows, rounded to 1 d.p.
    """

    color: str
    count: int
    pct: float


class AgreementStats(BaseModel):
    """Agreement rates between all three verdict sources.

    Optional fields are ``None`` when no human reviews exist yet.

    Attributes
    ----------
    llm_python_total :
        Total number of company-period rows compared.
    llm_python_agreed :
        Number of rows where LLM and Python colours matched.
    llm_python_rate :
        Agreement percentage (0–100).
    human_llm_total / human_llm_agreed / human_llm_rate :
        Same statistics for human vs LLM comparisons.
    human_python_total / human_python_agreed / human_python_rate :
        Same statistics for human vs Python comparisons.
    """

    llm_python_total: int
    llm_python_agreed: int
    llm_python_rate: float
    human_llm_total: Optional[int] = None
    human_llm_agreed: Optional[int] = None
    human_llm_rate: Optional[float] = None
    human_python_total: Optional[int] = None
    human_python_agreed: Optional[int] = None
    human_python_rate: Optional[float] = None
    # ── Skills segmentation (Phase 2, plan §4.3) ───────────────────────────
    # A skills-assisted LLM sees more than the Python cross-check, so its
    # disagreement rate means something different from a plain run's — the
    # two must be reportable separately.  None = no rows in that segment.
    skills_total: Optional[int] = None
    skills_agreed: Optional[int] = None
    skills_rate: Optional[float] = None
    plain_total: Optional[int] = None
    plain_agreed: Optional[int] = None
    plain_rate: Optional[float] = None


class ConditionFailure(BaseModel):
    """Failure statistics for one RAG condition.

    Attributes
    ----------
    condition :
        Human-readable condition label, e.g. ``"C1 stat_range"``.
    failures :
        Total number of rows where this condition was not met.
    rate :
        Failure percentage (0–100) over the relevant subset of rows.
    """

    condition: str
    failures: int
    rate: float


class Override(BaseModel):
    """One direction in the human override histogram.

    Records how many times a human analyst changed the LLM verdict from one
    colour to another (e.g. GREEN → YELLOW occurred 3 times).

    Attributes
    ----------
    from_color :
        The LLM's original colour.
    to_color :
        The colour the analyst overrode to.
    count :
        Number of times this direction occurred.
    """

    from_color: str
    to_color: str
    count: int


class ColourLeaderboard(BaseModel):
    """Per-colour breakdown for L2.

    Attributes
    ----------
    color :
        The RAG colour this entry describes.
    total_sessions :
        Number of rag_audit rows with this LLM colour.
    llm_python_agreement_rate :
        Agreement percentage (LLM vs Python) within this colour subset.
    human_llm_agreement_rate :
        Human vs LLM agreement within this colour subset (None if no reviews).
    top_failed_conditions :
        Conditions sorted by failure rate, highest first.
    top_tags :
        Most common keyword tags across sessions of this colour (period tags excluded).
    recent_prod_periods :
        Up to 5 most recent YYWW periods with this colour.
    """

    color: str
    total_sessions: int
    llm_python_agreement_rate: float
    human_llm_agreement_rate: Optional[float] = None
    top_failed_conditions: list[ConditionFailure]
    top_tags: list[str]
    recent_prod_periods: list[int]


class AgentQuality(BaseModel):
    """L3 — directional bias between LLM and Python engines.

    Attributes
    ----------
    llm_stricter_than_python :
        Rows where LLM assigned a worse colour (higher rank) than Python.
        Indicates systematic LLM conservatism.
    llm_looser_than_python :
        Rows where LLM assigned a better colour (lower rank) than Python.
        Indicates systematic LLM optimism.
    condition_failure_rates :
        Per-condition failure rates across all rag_audit rows.
    """

    llm_stricter_than_python: int
    llm_looser_than_python: int
    condition_failure_rates: list[ConditionFailure]


class HumanValidation(BaseModel):
    """L4 — human-review coverage and agreement statistics.

    Attributes
    ----------
    sessions_reviewed :
        Number of unique prod_period values that have at least one human review.
    total_sessions :
        Total number of unique prod_period values in rag_audit.
    review_coverage_pct :
        Percentage of periods that have been human-reviewed.
    human_llm_rate :
        Human vs LLM agreement percentage (None if no reviews).
    human_python_rate :
        Human vs Python agreement percentage (None if no reviews).
    overrides :
        Histogram of override directions, sorted by count descending.
    avg_confidence :
        Mean analyst confidence rating across all reviews (None if no reviews).
    """

    sessions_reviewed: int
    total_sessions: int
    review_coverage_pct: float
    human_llm_rate: Optional[float]
    human_python_rate: Optional[float]
    overrides: list[Override]
    avg_confidence: Optional[float]


class Leaderboard(BaseModel):
    """Top-level leaderboard model containing all four levels.

    Attributes
    ----------
    generated_at :
        UTC ISO timestamp of when the leaderboard was built.
    total_sessions :
        Number of unique production periods with at least one rag_audit row.
    colour_distribution :
        L1 colour distribution (one entry per colour).
    agreement :
        L1 agreement rates (LLM/Python and human comparisons).
    by_colour :
        L2 per-colour detail (one entry per colour, in canonical order).
    agent_quality :
        L3 agent bias and condition failure rates.
    human_validation :
        L4 human review coverage and agreement.
    """

    generated_at: str
    total_sessions: int
    colour_distribution: list[ColourCount]
    agreement: AgreementStats
    by_colour: list[ColourLeaderboard]
    agent_quality: AgentQuality
    human_validation: HumanValidation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rate(n: int, d: int) -> float:
    """Compute a percentage, returning 0.0 if the denominator is zero.

    Centralising the division-by-zero guard avoids repetitive ``if d else 0``
    expressions throughout the builder functions.

    Parameters
    ----------
    n :
        Numerator (number of matching items).
    d :
        Denominator (total items).

    Returns
    -------
    float
        ``round(n / d * 100, 1)``, or ``0.0`` if ``d == 0``.

    Examples
    --------
    >>> _rate(17, 20)
    85.0
    >>> _rate(0, 0)
    0.0
    """
    return round(n / d * 100, 1) if d else 0.0


def _parse_conditions(json_str: str | None) -> dict:
    """Safely parse a JSON conditions blob from the database.

    Condition columns are stored as JSON strings (e.g. ``'{"c1": true, "c2": false}'``).
    Invalid JSON (e.g. old rows written before the schema was stable) returns
    an empty dict rather than propagating an exception to the leaderboard builder.

    Parameters
    ----------
    json_str :
        JSON string from the ``llm_conditions`` or ``python_conditions`` column,
        or ``None`` for rows that predate the conditions column.

    Returns
    -------
    dict
        Parsed dict, or ``{}`` on any parse error.
    """
    try:
        return json.loads(json_str or "{}")
    except Exception:
        return {}


def _audit_rows(audit_db: Path) -> list[dict]:
    """Load all rows from ``rag_audit`` as a list of plain dicts.

    ``conn.row_factory = sqlite3.Row`` makes each row behave like a dict
    (column access by name) while still being indexable; we convert to
    plain ``dict`` via ``dict(r)`` so downstream code has no SQLite
    dependency and the rows are JSON-serialisable.

    Parameters
    ----------
    audit_db :
        Path to ``rag_audit.db``.  Returns ``[]`` if the file does not exist
        (first run before any agent has written data).

    Returns
    -------
    list[dict]
        All rows ordered by ``logged_at`` ascending.
    """
    if not audit_db.exists():
        return []
    with sqlite3.connect(audit_db) as conn:
        conn.row_factory = sqlite3.Row
        # skills_used arrived via migration (Phase 2); a database written by
        # an older version and never migrated lacks the column, so fall back
        # to the pre-Phase-2 column list and default the field to None.
        try:
            rows = conn.execute(
                """SELECT prod_period, company, llm_color, python_color, agreed,
                          llm_justification, python_justification,
                          llm_conditions, python_conditions, logged_at,
                          skills_used
                   FROM rag_audit ORDER BY logged_at"""
            ).fetchall()
        except sqlite3.OperationalError:
            rows = conn.execute(
                """SELECT prod_period, company, llm_color, python_color, agreed,
                          llm_justification, python_justification,
                          llm_conditions, python_conditions, logged_at
                   FROM rag_audit ORDER BY logged_at"""
            ).fetchall()
    return [{**dict(r), "skills_used": dict(r).get("skills_used")} for r in rows]


def _human_rows(session_db: Path) -> list[dict]:
    """Load all rows from the ``human_reviews`` table.

    ``OperationalError`` is caught because the ``human_reviews`` table is
    created lazily (only when the first ``--review`` run happens).  On a
    fresh install with no reviews, this returns ``[]`` instead of crashing.

    Parameters
    ----------
    session_db :
        Path to ``session.db``.

    Returns
    -------
    list[dict]
        All human review rows ordered by ``reviewed_at`` ascending.
    """
    if not session_db.exists():
        return []
    with sqlite3.connect(session_db) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("""SELECT session_id, prod_period, company,
                          llm_color, python_color, human_color,
                          agrees_with_llm, agrees_with_python,
                          override, reasoning, confidence
                   FROM human_reviews ORDER BY reviewed_at""").fetchall()
        except sqlite3.OperationalError:
            rows = []
    return [dict(r) for r in rows]


def _tag_rows(tags_db: Path) -> list[dict]:
    """Load all tag rows from ``tags.db``.

    Parameters
    ----------
    tags_db :
        Path to ``tags.db``.

    Returns
    -------
    list[dict]
        All tag rows with ``session_id`` and ``tag`` columns.
    """
    if not tags_db.exists():
        return []
    with sqlite3.connect(tags_db) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT session_id, tag FROM tags").fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Level builders
# ---------------------------------------------------------------------------


def _build_colour_distribution(audit: list[dict]) -> list[ColourCount]:
    """Build the L1 colour distribution from all rag_audit rows.

    Counts LLM colours (not Python) because the LLM verdict is the
    "official" output of the agent — Python is the cross-check.

    Parameters
    ----------
    audit :
        All rows from ``_audit_rows()``.

    Returns
    -------
    list[ColourCount]
        One entry per colour in canonical order (green → red).

    Examples
    --------
    >>> dist = _build_colour_distribution(audit)
    >>> dist[0].color
    'green'
    """
    total = len(audit)
    counts: dict[str, int] = {c: 0 for c in _COLORS}
    for row in audit:
        # ``.get(row["llm_color"], 0) + 1`` handles any unexpected colour
        # values gracefully, though in practice only the four defined colours
        # appear in the database.
        counts[row["llm_color"]] = counts.get(row["llm_color"], 0) + 1
    return [
        ColourCount(color=c, count=counts.get(c, 0), pct=_rate(counts.get(c, 0), total))
        for c in _COLORS
    ]


def _build_agreement(audit: list[dict], human: list[dict]) -> AgreementStats:
    """Build L1 agreement statistics across all three verdict sources.

    Parameters
    ----------
    audit :
        All rag_audit rows.
    human :
        All human_reviews rows.

    Returns
    -------
    AgreementStats

    Examples
    --------
    >>> stats = _build_agreement(audit, human)
    >>> stats.llm_python_rate  # e.g. 85.0
    85.0
    """
    total = len(audit)
    agreed = sum(1 for r in audit if r["agreed"])

    # Skills segmentation (Phase 2): a non-NULL skills_used marks a
    # skills-assisted verdict.  Rates are pooled overall AND per segment so
    # the drift alert's premise (LLM and Python saw the same inputs) can be
    # checked against the segment where it actually holds.
    skills_rows = [r for r in audit if r.get("skills_used")]
    plain_rows = [r for r in audit if not r.get("skills_used")]
    s_total, s_agreed = len(skills_rows), sum(1 for r in skills_rows if r["agreed"])
    p_total, p_agreed = len(plain_rows), sum(1 for r in plain_rows if r["agreed"])

    # Aggregate human agreement columns — these are stored as integers (0/1)
    # so SUM() equivalent is just Python's ``sum()``.
    h_llm_agreed = h_py_agreed = 0
    for r in human:
        h_llm_agreed += r["agrees_with_llm"]
        h_py_agreed += r["agrees_with_python"]
    h_total = len(human)

    return AgreementStats(
        llm_python_total=total,
        llm_python_agreed=agreed,
        llm_python_rate=_rate(agreed, total),
        # Segment fields stay None when a segment is empty (mirrors the
        # human-review Optional convention: "no data" ≠ "0% agreement").
        skills_total=s_total or None,
        skills_agreed=s_agreed if s_total else None,
        skills_rate=_rate(s_agreed, s_total) if s_total else None,
        plain_total=p_total or None,
        plain_agreed=p_agreed if p_total else None,
        plain_rate=_rate(p_agreed, p_total) if p_total else None,
        # Use ``or None`` so the Optional fields remain None (not 0) when
        # no human reviews exist — callers distinguish "zero reviews" from
        # "zero agreement" this way.
        human_llm_total=h_total or None,
        human_llm_agreed=h_llm_agreed if h_total else None,
        human_llm_rate=_rate(h_llm_agreed, h_total) if h_total else None,
        human_python_total=h_total or None,
        human_python_agreed=h_py_agreed if h_total else None,
        human_python_rate=_rate(h_py_agreed, h_total) if h_total else None,
    )


def _build_condition_failures(
    audit: list[dict], subset: list[dict] | None = None
) -> list[ConditionFailure]:
    """Compute per-condition failure rates from a set of rag_audit rows.

    Parses the ``llm_conditions`` JSON blob for each row and counts how often
    each condition key (c1–c4) is ``False`` or missing.

    ``not cond.get(k, True)`` treats a missing key the same as ``False``
    (failed) — this is conservative and handles rows written before the
    conditions column was added.

    Parameters
    ----------
    audit :
        Full list of rag_audit rows (used only for context; not directly read
        when ``subset`` is provided).
    subset :
        If given, compute failure rates over this subset rather than all of
        ``audit``.  Used for L2 per-colour breakdown.

    Returns
    -------
    list[ConditionFailure]
        Sorted by failure count descending; empty list if ``subset`` is empty.

    Examples
    --------
    >>> failures = _build_condition_failures(audit)
    >>> failures[0].condition  # most-failed condition
    'C3 relative_change'
    """
    rows = subset if subset is not None else audit
    total = len(rows)
    if not total:
        return []

    labels = {
        "c1": "C1 stat_range",
        "c2": "C2 market_trend",
        "c3": "C3 relative_change",
        "c4": "C4 data_share",
    }
    failures: dict[str, int] = {k: 0 for k in labels}
    for row in rows:
        cond = _parse_conditions(row.get("llm_conditions"))
        for k in labels:
            # ``True`` default means a missing key is assumed "met" → not counted
            # as a failure.  False or explicitly-False → count as failure.
            if not cond.get(k, True):
                failures[k] += 1

    return sorted(
        [
            ConditionFailure(condition=labels[k], failures=v, rate=_rate(v, total))
            for k, v in failures.items()
        ],
        key=lambda x: x.failures,
        reverse=True,
    )


def _build_colour_leaderboard(
    color: str,
    audit: list[dict],
    human: list[dict],
    tags: list[dict],
) -> ColourLeaderboard:
    """Build the L2 entry for one RAG colour.

    Parameters
    ----------
    color :
        RAG colour string (one of the four in ``_COLORS``).
    audit :
        All rag_audit rows.
    human :
        All human_review rows.
    tags :
        All tag rows.

    Returns
    -------
    ColourLeaderboard
    """
    # Subset to only the rows where the LLM assigned this colour.
    subset = [r for r in audit if r["llm_color"] == color]
    h_sub = [r for r in human if r["llm_color"] == color]

    # Most-recent 5 unique production periods for this colour.
    periods = sorted({r["prod_period"] for r in subset}, reverse=True)[:5]

    # LLM/Python agreement within this colour subset.
    lp_agreed = sum(1 for r in subset if r["agreed"])

    # Human/LLM agreement within this colour subset.
    h_agreed = sum(1 for r in h_sub if r["agrees_with_llm"])
    h_rate = _rate(h_agreed, len(h_sub)) if h_sub else None

    # Build a tag frequency map restricted to sessions of this colour.
    # Skip "period:XXXX" tags because they're unique per session and would
    # dominate the top-tags list with no analytical value.
    color_periods = {r["prod_period"] for r in subset}
    tag_counts: dict[str, int] = {}
    for t in tags:
        tag = t["tag"]
        # Exclude period tags by checking if the tag matches any period value
        # in this colour's sessions.
        if any(f"period:{p}" == tag for p in color_periods):
            continue
        tag_counts[tag] = tag_counts.get(tag, 0) + 1

    # Sort tags by frequency descending and take the top 5.
    top_tags = [
        t for t, _ in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    ]

    return ColourLeaderboard(
        color=color,
        total_sessions=len(subset),
        llm_python_agreement_rate=_rate(lp_agreed, len(subset)),
        human_llm_agreement_rate=h_rate,
        top_failed_conditions=_build_condition_failures(audit, subset),
        top_tags=top_tags,
        recent_prod_periods=periods,
    )


def _build_agent_quality(audit: list[dict]) -> AgentQuality:
    """Build the L3 agent-quality metrics.

    Compares LLM vs Python colour ranks to detect systematic bias:
    - ``stricter``: LLM rank > Python rank (LLM assigned a *worse* colour)
    - ``looser``:   LLM rank < Python rank (LLM assigned a *better* colour)

    Equal ranks (colours match) are not counted in either bucket.

    Parameters
    ----------
    audit :
        All rag_audit rows.

    Returns
    -------
    AgentQuality

    Examples
    --------
    >>> aq = _build_agent_quality(audit)
    >>> aq.llm_stricter_than_python  # e.g. 3
    3
    """
    stricter = looser = 0
    for r in audit:
        lr = _COLOR_RANK.get(r["llm_color"], -1)  # -1 for unknown/unexpected colours
        pr = _COLOR_RANK.get(r["python_color"], -1)
        if lr > pr:
            stricter += 1
        elif lr < pr:
            looser += 1

    return AgentQuality(
        llm_stricter_than_python=stricter,
        llm_looser_than_python=looser,
        condition_failure_rates=_build_condition_failures(audit),
    )


def _build_human_validation(audit: list[dict], human: list[dict]) -> HumanValidation:
    """Build the L4 human validation statistics.

    "Sessions" here means unique ``prod_period`` values, not ``session_id``
    values.  A production period can have multiple session_ids if the agent
    was re-run, but one human review per period is sufficient for coverage.

    Parameters
    ----------
    audit :
        All rag_audit rows (used to count total unique periods).
    human :
        All human_review rows (used for all agreement and override stats).

    Returns
    -------
    HumanValidation

    Examples
    --------
    >>> hv = _build_human_validation(audit, human)
    >>> hv.review_coverage_pct   # e.g. 60.0 (3 of 5 periods reviewed)
    60.0
    """
    total_sessions = len(set(r["prod_period"] for r in audit))
    reviewed_periods = len(set(r["prod_period"] for r in human))

    h_llm_total = len(human)
    h_llm_agreed = sum(1 for r in human if r["agrees_with_llm"])
    h_py_agreed = sum(1 for r in human if r["agrees_with_python"])

    # Build the override direction histogram: group overrides by
    # (llm_color → human_color) pair, count occurrences, sort by count.
    override_counts: dict[tuple, int] = {}
    for r in human:
        if r["override"]:
            key = (r["llm_color"], r["human_color"])
            override_counts[key] = override_counts.get(key, 0) + 1

    overrides = [
        Override(from_color=k[0], to_color=k[1], count=v)
        for k, v in sorted(override_counts.items(), key=lambda x: x[1], reverse=True)
    ]

    # Average confidence: filter out NULL values (rows with no confidence
    # recorded) before computing the mean to avoid skewing with zeros.
    confidences = [r["confidence"] for r in human if r["confidence"]]
    avg_conf = round(sum(confidences) / len(confidences), 2) if confidences else None

    return HumanValidation(
        sessions_reviewed=reviewed_periods,
        total_sessions=total_sessions,
        review_coverage_pct=_rate(reviewed_periods, total_sessions),
        human_llm_rate=_rate(h_llm_agreed, h_llm_total) if h_llm_total else None,
        human_python_rate=_rate(h_py_agreed, h_llm_total) if h_llm_total else None,
        overrides=overrides,
        avg_confidence=avg_conf,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fetch_leaderboard(
    audit_db: Path = AUDIT_DB,
    session_db: Path = SESSION_DB,
    tags_db: Path = TAGS_DB,
) -> Leaderboard:
    """Build the full four-level leaderboard from the three runtime databases.

    Reads all three databases once at the start and passes the in-memory
    lists to the level builders — no further DB round-trips are needed.
    This keeps the function fast (one read pass) and makes the builders
    easily testable with mock data.

    Parameters
    ----------
    audit_db :
        Path to ``rag_audit.db`` (default: repo ``data/`` directory).
    session_db :
        Path to ``session.db`` (contains human reviews).
    tags_db :
        Path to ``tags.db``.

    Returns
    -------
    Leaderboard
        Fully populated leaderboard model ready for display.

    Examples
    --------
    >>> lb = fetch_leaderboard()
    >>> lb.total_sessions   # e.g. 5
    5
    >>> lb.agreement.llm_python_rate   # e.g. 80.0
    80.0
    """
    # Single read pass: load all rows into memory once.
    audit = _audit_rows(audit_db)
    human = _human_rows(session_db)
    tags = _tag_rows(tags_db)

    return Leaderboard(
        generated_at=datetime.now(timezone.utc).isoformat(),
        # Count unique prod_period values — each period is one "session"
        # in leaderboard terms, even if the agent was run multiple times.
        total_sessions=len(set(r["prod_period"] for r in audit)),
        colour_distribution=_build_colour_distribution(audit),
        agreement=_build_agreement(audit, human),
        by_colour=[_build_colour_leaderboard(c, audit, human, tags) for c in _COLORS],
        agent_quality=_build_agent_quality(audit),
        human_validation=_build_human_validation(audit, human),
    )
