"""
MLOps leaderboard — four levels:

  L1  Overall health     : colour distribution, agreement rates, trend
  L2  Per-colour detail  : breakdown per GREEN / YELLOW / SPECIAL_YELLOW / RED
  L3  Agent quality      : disagreement direction, condition failure rates
  L4  Human validation   : human/LLM and human/Python agreement, overrides
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from data.rag_audit import DB_PATH as AUDIT_DB
from data.session_store import SESSION_DB, TAGS_DB

_COLORS = ("green", "yellow", "special_yellow", "red")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ColourCount(BaseModel):
    color:   str
    count:   int
    pct:     float


class AgreementStats(BaseModel):
    llm_python_total:          int
    llm_python_agreed:         int
    llm_python_rate:           float
    human_llm_total:           Optional[int]   = None
    human_llm_agreed:          Optional[int]   = None
    human_llm_rate:            Optional[float] = None
    human_python_total:        Optional[int]   = None
    human_python_agreed:       Optional[int]   = None
    human_python_rate:         Optional[float] = None


class ConditionFailure(BaseModel):
    condition: str
    failures:  int
    rate:      float


class Override(BaseModel):
    from_color: str
    to_color:   str
    count:      int


class ColourLeaderboard(BaseModel):
    color:                    str
    total_sessions:           int
    llm_python_agreement_rate: float
    human_llm_agreement_rate:  Optional[float] = None
    top_failed_conditions:    list[ConditionFailure]
    top_tags:                 list[str]
    recent_prod_periods:      list[int]


class AgentQuality(BaseModel):
    llm_stricter_than_python:  int   # LLM assigned a worse colour than Python
    llm_looser_than_python:    int   # LLM assigned a better colour than Python
    condition_failure_rates:   list[ConditionFailure]


class HumanValidation(BaseModel):
    sessions_reviewed:    int
    total_sessions:       int
    review_coverage_pct:  float
    human_llm_rate:       Optional[float]
    human_python_rate:    Optional[float]
    overrides:            list[Override]
    avg_confidence:       Optional[float]


class Leaderboard(BaseModel):
    generated_at:       str
    total_sessions:     int
    colour_distribution: list[ColourCount]
    agreement:          AgreementStats
    by_colour:          list[ColourLeaderboard]
    agent_quality:      AgentQuality
    human_validation:   HumanValidation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COLOR_RANK = {"green": 0, "yellow": 1, "special_yellow": 2, "red": 3}


def _rate(n: int, d: int) -> float:
    return round(n / d * 100, 1) if d else 0.0


def _parse_conditions(json_str: str | None) -> dict:
    try:
        return json.loads(json_str or "{}")
    except Exception:
        return {}


def _audit_rows(audit_db: Path) -> list[dict]:
    if not audit_db.exists():
        return []
    conn = sqlite3.connect(audit_db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT prod_period, company, llm_color, python_color, agreed,
                  llm_justification, python_justification,
                  llm_conditions, python_conditions, logged_at
           FROM rag_audit ORDER BY logged_at"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _human_rows(session_db: Path) -> list[dict]:
    if not session_db.exists():
        return []
    conn = sqlite3.connect(session_db)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """SELECT session_id, prod_period, company,
                      llm_color, python_color, human_color,
                      agrees_with_llm, agrees_with_python,
                      override, reasoning, confidence
               FROM human_reviews ORDER BY reviewed_at"""
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    conn.close()
    return [dict(r) for r in rows]


def _tag_rows(tags_db: Path) -> list[dict]:
    if not tags_db.exists():
        return []
    conn = sqlite3.connect(tags_db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT session_id, tag FROM tags").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Level builders
# ---------------------------------------------------------------------------

def _build_colour_distribution(audit: list[dict]) -> list[ColourCount]:
    total = len(audit)
    counts: dict[str, int] = {c: 0 for c in _COLORS}
    for row in audit:
        counts[row["llm_color"]] = counts.get(row["llm_color"], 0) + 1
    return [
        ColourCount(color=c, count=counts.get(c, 0), pct=_rate(counts.get(c, 0), total))
        for c in _COLORS
    ]


def _build_agreement(audit: list[dict], human: list[dict]) -> AgreementStats:
    total   = len(audit)
    agreed  = sum(1 for r in audit if r["agreed"])

    h_llm_agreed = h_py_agreed = 0
    for r in human:
        h_llm_agreed += r["agrees_with_llm"]
        h_py_agreed  += r["agrees_with_python"]
    h_total = len(human)

    return AgreementStats(
        llm_python_total   = total,
        llm_python_agreed  = agreed,
        llm_python_rate    = _rate(agreed, total),
        human_llm_total    = h_total or None,
        human_llm_agreed   = h_llm_agreed if h_total else None,
        human_llm_rate     = _rate(h_llm_agreed, h_total) if h_total else None,
        human_python_total = h_total or None,
        human_python_agreed= h_py_agreed if h_total else None,
        human_python_rate  = _rate(h_py_agreed, h_total) if h_total else None,
    )


def _build_condition_failures(audit: list[dict], subset: list[dict] | None = None) -> list[ConditionFailure]:
    rows  = subset if subset is not None else audit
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
            if not cond.get(k, True):   # False or missing = failed
                failures[k] += 1
    return sorted(
        [ConditionFailure(condition=labels[k], failures=v, rate=_rate(v, total))
         for k, v in failures.items()],
        key=lambda x: x.failures, reverse=True,
    )


def _build_colour_leaderboard(
    color: str,
    audit: list[dict],
    human: list[dict],
    tags:  list[dict],
) -> ColourLeaderboard:
    subset  = [r for r in audit if r["llm_color"] == color]
    h_sub   = [r for r in human if r["llm_color"] == color]
    periods = sorted({r["prod_period"] for r in subset}, reverse=True)[:5]

    # agreement
    lp_agreed = sum(1 for r in subset if r["agreed"])

    # human/llm agreement for this colour
    h_agreed  = sum(1 for r in h_sub if r["agrees_with_llm"])
    h_rate    = _rate(h_agreed, len(h_sub)) if h_sub else None

    # top tags for sessions of this colour
    color_periods = {r["prod_period"] for r in subset}
    tag_counts: dict[str, int] = {}
    for t in tags:
        tag = t["tag"]
        if any(f"period:{p}" == tag for p in color_periods):
            continue   # skip period tags — too noisy
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
    top_tags = [t for t, _ in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:5]]

    return ColourLeaderboard(
        color                     = color,
        total_sessions            = len(subset),
        llm_python_agreement_rate = _rate(lp_agreed, len(subset)),
        human_llm_agreement_rate  = h_rate,
        top_failed_conditions     = _build_condition_failures(audit, subset),
        top_tags                  = top_tags,
        recent_prod_periods       = periods,
    )


def _build_agent_quality(audit: list[dict]) -> AgentQuality:
    stricter = looser = 0
    for r in audit:
        lr = _COLOR_RANK.get(r["llm_color"], -1)
        pr = _COLOR_RANK.get(r["python_color"], -1)
        if lr > pr:
            stricter += 1
        elif lr < pr:
            looser += 1
    return AgentQuality(
        llm_stricter_than_python = stricter,
        llm_looser_than_python   = looser,
        condition_failure_rates  = _build_condition_failures(audit),
    )


def _build_human_validation(audit: list[dict], human: list[dict]) -> HumanValidation:
    total_sessions   = len(set(r["prod_period"] for r in audit))
    reviewed_periods = len(set(r["prod_period"] for r in human))

    h_llm_total = len(human)
    h_llm_agreed = sum(1 for r in human if r["agrees_with_llm"])
    h_py_agreed  = sum(1 for r in human if r["agrees_with_python"])

    # Override direction histogram
    override_counts: dict[tuple, int] = {}
    for r in human:
        if r["override"]:
            key = (r["llm_color"], r["human_color"])
            override_counts[key] = override_counts.get(key, 0) + 1
    overrides = [
        Override(from_color=k[0], to_color=k[1], count=v)
        for k, v in sorted(override_counts.items(), key=lambda x: x[1], reverse=True)
    ]

    confidences = [r["confidence"] for r in human if r["confidence"]]
    avg_conf    = round(sum(confidences) / len(confidences), 2) if confidences else None

    return HumanValidation(
        sessions_reviewed   = reviewed_periods,
        total_sessions      = total_sessions,
        review_coverage_pct = _rate(reviewed_periods, total_sessions),
        human_llm_rate      = _rate(h_llm_agreed, h_llm_total) if h_llm_total else None,
        human_python_rate   = _rate(h_py_agreed, h_llm_total) if h_llm_total else None,
        overrides           = overrides,
        avg_confidence      = avg_conf,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_leaderboard(
    audit_db:   Path = AUDIT_DB,
    session_db: Path = SESSION_DB,
    tags_db:    Path = TAGS_DB,
) -> Leaderboard:
    """Build the full four-level leaderboard from the three logging databases."""
    audit  = _audit_rows(audit_db)
    human  = _human_rows(session_db)
    tags   = _tag_rows(tags_db)

    return Leaderboard(
        generated_at        = datetime.now(timezone.utc).isoformat(),
        total_sessions      = len(set(r["prod_period"] for r in audit)),
        colour_distribution = _build_colour_distribution(audit),
        agreement           = _build_agreement(audit, human),
        by_colour           = [
            _build_colour_leaderboard(c, audit, human, tags) for c in _COLORS
        ],
        agent_quality       = _build_agent_quality(audit),
        human_validation    = _build_human_validation(audit, human),
    )
