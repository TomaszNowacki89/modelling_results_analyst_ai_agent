"""
Rules refinement cycle with human-in-the-loop sign-off.

Why this module exists
----------------------
The ``rules.md`` document is the source of truth for both the LLM and the
deterministic Python RAG engine.  Over time, three things can make the rules
drift out of alignment with reality:

1. **LLM/Python disagreement patterns** — when the LLM and Python engine
   consistently disagree on the same condition (e.g. C2 market trend), it
   may indicate that the written rule is ambiguous or that the LLM interprets
   a boundary case differently from the Python implementation.

2. **Human analyst overrides** — when a human analyst disagrees with the LLM
   verdict and provides reasoning, that is direct evidence that the rules (as
   applied by the LLM) do not match the analyst's mental model.

3. **Systematic condition failure patterns** — if a particular condition fails
   in the same way across many periods (e.g. C1 always fails because the data
   share threshold is set too strictly), the rule may need recalibration.

This module closes that feedback loop by:
  1. Querying ``human_reviews``, ``rag_audit``, and ``tags.db`` for evidence
     of the three drift signals above.
  2. Sending the evidence to ``claude-sonnet-4-6`` (a reasoning-capable model
     — Haiku is insufficient for this synthesis task) with a prompt asking it
     to identify specific, actionable amendments to ``rules.md``.
  3. Presenting each proposed amendment interactively in the CLI for the
     analyst to accept, reject, or edit before any change is made.
  4. On acceptance, applying the amendment to ``rules.md`` and appending a
     structured entry to ``docs/rules_refinement_log.md`` so the governance
     trail is version-controlled alongside the rules.

Design decisions
----------------
- **Why Sonnet?**  Analysing patterns across dozens of sessions and proposing
  coherent rule changes requires multi-step reasoning.  Haiku is optimised for
  fast classification; Sonnet is better at synthesis and long-context reasoning.

- **Why interactive approval?**  Rules are governance artefacts, not code.
  Applying machine-generated rule changes without human sign-off would
  undermine the auditability of the system.  Every change must be approved by
  a named analyst.

- **Why a log file?**  ``docs/rules_refinement_log.md`` is committed to git
  alongside ``rules.md``.  This means the full governance trail — what changed,
  why, when, and who approved it — is visible in the commit history and in PR
  diffs, without needing a separate change-management tool.

- **Configurable review window:**  ``REFINE_RULES_WINDOW`` controls how many
  recent periods are analysed.  The default (26 periods ≈ half a year) balances
  statistical significance with recency.  Teams that run more frequent reviews
  can set it to 13 (one quarter).
"""

import json
import os
import sqlite3
import textwrap
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

# Path constants — derived from this file's location so they work regardless
# of the working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_RULES_PATH = Path(__file__).parent / "rules.md"
_REFINE_LOG = _REPO_ROOT / "docs" / "rules_refinement_log.md"
_AUDIT_DB = _REPO_ROOT / "data" / "rag_audit.db"
_SESSION_DB = _REPO_ROOT / "data" / "session.db"
_TAGS_DB = _REPO_ROOT / "data" / "tags.db"
_HOLDOUT_DB = _REPO_ROOT / "data" / "holdout.db"
_SIM_DB = _REPO_ROOT / "data" / "simulation.db"

# Model for the synthesis / reasoning step.  Haiku is insufficient here —
# the model must reason across dozens of rows and produce coherent,
# specific rule amendments.
_REFINE_MODEL = "claude-sonnet-4-6"

# Default number of most-recent production periods to include in the
# analysis window.  Configurable via REFINE_RULES_WINDOW in .env.
_DEFAULT_WINDOW = 26


# ---------------------------------------------------------------------------
# Evidence gathering
# ---------------------------------------------------------------------------


def _gather_evidence(window: int) -> dict:
    """Collect LLM/Python disagreements, human overrides, and tag patterns.

    Queries all three runtime databases and returns a structured dict that
    the Sonnet model can reason about.  The window is applied to ``rag_audit``
    first (most recent ``window`` distinct prod_period values), and the human
    reviews and tags are then filtered to that same set of periods.

    Parameters
    ----------
    window :
        Number of most-recent distinct production periods to include.

    Returns
    -------
    dict
        Keys:
          ``periods``        — list of YYWW ints in the analysis window
          ``disagreements``  — list of dicts per disagreeing rag_audit row
          ``human_overrides`` — list of dicts per human override row
          ``tag_counts``     — Counter of condition-failure tags
          ``total_audit_rows`` — total row count across all periods
    """
    if not _AUDIT_DB.exists():
        return {
            "periods": [],
            "disagreements": [],
            "human_overrides": [],
            "tag_counts": {},
            "total_audit_rows": 0,
        }

    conn = sqlite3.connect(_AUDIT_DB)
    conn.row_factory = sqlite3.Row

    # Find the most recent ``window`` distinct production periods.
    period_rows = conn.execute(
        "SELECT DISTINCT prod_period FROM rag_audit ORDER BY prod_period DESC LIMIT ?",
        (window,),
    ).fetchall()
    periods = sorted(r["prod_period"] for r in period_rows)

    if not periods:
        conn.close()
        return {
            "periods": [],
            "disagreements": [],
            "human_overrides": [],
            "tag_counts": {},
            "total_audit_rows": 0,
        }

    # Fetch all rows for those periods; extract disagreements.
    placeholders = ",".join("?" * len(periods))
    audit_rows = conn.execute(
        f"""SELECT prod_period, company, llm_color, python_color, agreed,
                   llm_justification, python_justification,
                   llm_conditions, python_conditions
            FROM rag_audit
            WHERE prod_period IN ({placeholders})
            ORDER BY prod_period, company""",
        periods,
    ).fetchall()
    conn.close()

    total_audit_rows = len(audit_rows)
    disagreements = []
    for row in audit_rows:
        if not row["agreed"]:
            llm_cond = {}
            py_cond = {}
            try:
                llm_cond = json.loads(row["llm_conditions"] or "{}")
            except Exception:
                pass
            try:
                py_cond = json.loads(row["python_conditions"] or "{}")
            except Exception:
                pass
            # Find which conditions differ between LLM and Python.
            differing_conditions = [
                k for k in ("c1", "c2", "c3", "c4") if llm_cond.get(k) != py_cond.get(k)
            ]
            disagreements.append(
                {
                    "period": row["prod_period"],
                    "company": row["company"],
                    "llm_color": row["llm_color"],
                    "python_color": row["python_color"],
                    "differing_conditions": differing_conditions,
                    "llm_justification": row["llm_justification"],
                }
            )

    # Human overrides — only for the same period window.
    human_overrides = []
    if _SESSION_DB.exists():
        hconn = sqlite3.connect(_SESSION_DB)
        hconn.row_factory = sqlite3.Row
        try:
            hrows = hconn.execute(
                f"""SELECT prod_period, company, llm_color, human_color,
                           reasoning, confidence
                    FROM human_reviews
                    WHERE override = 1
                      AND prod_period IN ({placeholders})
                    ORDER BY prod_period, company""",
                periods,
            ).fetchall()
            human_overrides = [dict(r) for r in hrows]
        except sqlite3.OperationalError:
            pass  # human_reviews table may not exist yet
        hconn.close()

    # Tag-level condition failure counts.
    tag_counts: Counter = Counter()
    if _TAGS_DB.exists():
        tconn = sqlite3.connect(_TAGS_DB)
        tconn.row_factory = sqlite3.Row
        tag_rows = tconn.execute(
            "SELECT tag FROM tags WHERE tag LIKE '%_failed:%' OR tag LIKE 'outside:%'"
        ).fetchall()
        tconn.close()
        for r in tag_rows:
            tag_counts[r["tag"]] += 1

    return {
        "periods": periods,
        "disagreements": disagreements,
        "human_overrides": human_overrides,
        "tag_counts": dict(tag_counts.most_common(20)),
        "total_audit_rows": total_audit_rows,
    }


# ---------------------------------------------------------------------------
# Proposal generation (Sonnet)
# ---------------------------------------------------------------------------


def _generate_proposals(
    evidence: dict, rules_text: str, client: anthropic.Anthropic
) -> list[dict]:
    """Call Sonnet to analyse the evidence and propose rule amendments.

    Sends the full evidence summary and current ``rules.md`` to the model
    and asks it to propose specific, actionable amendments.  The model is
    constrained to return structured output (JSON list of proposals) via a
    tool call.

    Parameters
    ----------
    evidence :
        Output of ``_gather_evidence()``.
    rules_text :
        Current content of ``rules.md``.
    client :
        Authenticated Anthropic client.

    Returns
    -------
    list[dict]
        Each proposal has keys:
          ``rule_section``  — which rule/section the amendment affects
          ``current_text``  — the exact text to replace (empty string for additions)
          ``proposed_text`` — the replacement or addition
          ``rationale``     — why this change is warranted, citing the evidence
    """
    n_periods = len(evidence["periods"])
    n_disagreements = len(evidence["disagreements"])
    n_overrides = len(evidence["human_overrides"])

    # Summarise disagreement patterns by condition pair.
    condition_disagreement: Counter = Counter()
    for d in evidence["disagreements"]:
        for cond in d["differing_conditions"]:
            condition_disagreement[cond] += 1

    override_summary = []
    for row in evidence["human_overrides"]:
        override_summary.append(
            f"Period {row['period']}, {row['company']}: "
            f"LLM={row['llm_color']} → Human={row['human_color']} "
            f"(confidence={row['confidence']}, reason: {row['reasoning'] or 'not given'})"
        )

    evidence_text = textwrap.dedent(f"""\
        Analysis window: {n_periods} production periods
          ({evidence['periods'][0] if evidence['periods'] else 'n/a'}
           to {evidence['periods'][-1] if evidence['periods'] else 'n/a'})

        Total audit rows: {evidence['total_audit_rows']}
        LLM/Python disagreements: {n_disagreements}
        Human overrides of LLM verdict: {n_overrides}

        Condition-level disagreement counts (where LLM and Python differed):
        {json.dumps(dict(condition_disagreement), indent=2)}

        Top condition-failure tags across all sessions:
        {json.dumps(evidence['tag_counts'], indent=2)}

        Human override details:
        {chr(10).join(override_summary) if override_summary else '  None in this window.'}
    """)

    prompt = textwrap.dedent(f"""\
        You are reviewing evidence from a toy sales modelling results agent to
        identify whether the rules document needs updating.

        ## Evidence Summary
        {evidence_text}

        ## Current rules.md
        {rules_text}

        ## Task
        Based on the evidence above, identify specific, actionable amendments to
        the rules document that would:
        1. Resolve systematic LLM/Python disagreements (especially repeated
           disagreements on the same condition).
        2. Align the rules with human analyst judgement (based on override patterns).
        3. Clarify any ambiguous wording that could explain inconsistent application.

        Propose ONLY changes that are clearly justified by the evidence.
        If the evidence does not warrant any changes, return an empty list.

        For each proposal, specify:
        - The exact rule section it affects (e.g. "Rule 2 — Statistical Range Assessment")
        - The current text to replace (verbatim excerpt, or empty string for new text)
        - The proposed replacement text
        - A concise rationale citing the specific evidence (e.g. "C2 disagreed in
          8/10 sessions; Python treats stable+not_follows identically but the LLM
          distinguishes them, suggesting the wording is ambiguous")

        Be precise and conservative — rules are governance artefacts, not code.
        Vague or speculative amendments are worse than no amendment.
    """)

    # Use tool_choice to force a structured JSON response.
    tool_schema = {
        "name": "submit_rule_proposals",
        "description": "Submit a list of proposed amendments to rules.md.",
        "input_schema": {
            "type": "object",
            "properties": {
                "proposals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "rule_section": {"type": "string"},
                            "current_text": {"type": "string"},
                            "proposed_text": {"type": "string"},
                            "rationale": {"type": "string"},
                        },
                        "required": [
                            "rule_section",
                            "current_text",
                            "proposed_text",
                            "rationale",
                        ],
                    },
                }
            },
            "required": ["proposals"],
        },
    }

    response = client.messages.create(  # type: ignore[call-overload]
        model=_REFINE_MODEL,
        max_tokens=4096,
        tools=[tool_schema],
        tool_choice={"type": "tool", "name": "submit_rule_proposals"},
        messages=[{"role": "user", "content": prompt}],
    )

    tool_block = next(b for b in response.content if b.type == "tool_use")
    return tool_block.input.get("proposals", [])


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------


def _interactive_review(
    proposals: list[dict],
    rules_text: str,
    reviewer_id: str,
) -> tuple[str, list[dict]]:
    """Walk the analyst through each proposed amendment interactively.

    For each proposal the analyst can:
      a — accept as-is
      e — edit the proposed text before accepting
      r — reject (skip this proposal entirely)

    Returns the updated rules text (with accepted changes applied) and a
    list of accepted amendment records for the log file.

    Parameters
    ----------
    proposals :
        List of proposal dicts from ``_generate_proposals()``.
    rules_text :
        Current ``rules.md`` content to modify.
    reviewer_id :
        Analyst's name / initials (written to the log entry).

    Returns
    -------
    tuple[str, list[dict]]
        ``(updated_rules_text, accepted_amendments)``
    """
    if not proposals:
        print("\n── No rule amendments proposed ──────────────────────────────")
        print("  The evidence did not warrant any changes to rules.md.")
        print("─────────────────────────────────────────────────────────────\n")
        return rules_text, []

    print(f"\n── Rules Refinement — {len(proposals)} proposal(s) ─────────────────")
    accepted = []

    for i, p in enumerate(proposals, start=1):
        print(f"\nProposal {i}/{len(proposals)}")
        print(f"  Section : {p['rule_section']}")
        print(f"  Rationale: {p['rationale']}")
        if p["current_text"]:
            print(f"\n  CURRENT TEXT:\n  {p['current_text']!r}")
        else:
            print("\n  (New text — no existing text to replace)")
        print(f"\n  PROPOSED TEXT:\n  {p['proposed_text']!r}")

        while True:
            choice = input("\n  Accept (a) / Edit (e) / Reject (r)? ").strip().lower()
            if choice in ("a", "e", "r"):
                break
            print("  Please enter 'a', 'e', or 'r'.")

        if choice == "r":
            print("  Skipped.")
            continue

        final_text = p["proposed_text"]
        if choice == "e":
            print(
                "  Enter the amended text (end with a line containing only '---END---'):"
            )
            lines = []
            while True:
                line = input()
                if line == "---END---":
                    break
                lines.append(line)
            final_text = "\n".join(lines)

        # Apply the change to the rules text.
        if p["current_text"] and p["current_text"] in rules_text:
            rules_text = rules_text.replace(p["current_text"], final_text, 1)
        else:
            # Append to the end of the document (for new text or if the
            # current text was not found verbatim — may happen if the
            # model paraphrased rather than quoted exactly).
            rules_text = rules_text.rstrip("\n") + "\n\n" + final_text + "\n"

        print(f"  ✓ Applied — proposal {i} accepted.")
        accepted.append(
            {
                "rule_section": p["rule_section"],
                "current_text": p["current_text"],
                "accepted_text": final_text,
                "rationale": p["rationale"],
                "reviewer_id": reviewer_id,
            }
        )

    return rules_text, accepted


# ---------------------------------------------------------------------------
# Log file management
# ---------------------------------------------------------------------------


def _append_log_entry(
    accepted: list[dict],
    periods: list[int],
    reviewer_id: str,
) -> None:
    """Append a structured entry to ``docs/rules_refinement_log.md``.

    Creates the log file if it does not exist.  Each entry records what
    changed, why, when, and who approved it — the full governance trail.

    Parameters
    ----------
    accepted :
        List of accepted amendment dicts from ``_interactive_review()``.
    periods :
        List of YYWW periods that were analysed.
    reviewer_id :
        Analyst's name / initials.
    """
    if not accepted:
        return

    _REFINE_LOG.parent.mkdir(parents=True, exist_ok=True)

    # Initialise the log file with a header if it is brand new.
    if not _REFINE_LOG.exists():
        _REFINE_LOG.write_text(
            "# Rules Refinement Log\n\n"
            "Each entry records one accepted rules amendment: what changed, why,\n"
            "when, and who approved it.  Committed to git alongside rules.md so\n"
            "the full governance trail is version-controlled.\n\n"
            "---\n",
            encoding="utf-8",
        )

    now = datetime.now(timezone.utc)
    iso_date = now.strftime("%Y-%m-%d %H:%M UTC")
    yyww_range = (
        (f"{periods[0]}–{periods[-1]}" if len(periods) > 1 else str(periods[0]))
        if periods
        else "n/a"
    )

    lines = [
        f"\n## {iso_date}",
        f"**Reviewer:** {reviewer_id}  ",
        f"**Periods analysed:** {yyww_range}  ",
        f"**Amendments applied:** {len(accepted)}",
        "",
    ]

    for i, a in enumerate(accepted, start=1):
        lines += [
            f"### Amendment {i} — {a['rule_section']}",
            "",
            "**Rationale:**",
            a["rationale"],
            "",
        ]
        if a["current_text"]:
            lines += [
                "**Before:**",
                "```",
                a["current_text"],
                "```",
                "",
                "**After:**",
                "```",
                a["accepted_text"],
                "```",
                "",
            ]
        else:
            lines += [
                "**Added text:**",
                "```",
                a["accepted_text"],
                "```",
                "",
            ]

    lines.append("---")

    with open(_REFINE_LOG, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"\n  ✓ Log entry appended to {_REFINE_LOG.relative_to(_REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Shadow backtest gate
# ---------------------------------------------------------------------------


def _score_holdout(labels: list[dict], result: dict) -> None:
    """Run the Python RAG engine against every holdout label and populate result.

    Uses late imports so that this module can be imported without pulling in
    all data dependencies at module load time.

    Parameters
    ----------
    labels :
        Rows from ``fetch_holdout_labels()`` — one dict per (period, company).
    result :
        Dict to populate in-place (``total``, ``agreed``, ``agreement_rate``,
        ``by_colour``, ``by_condition``).
    """
    from agent.rag import compute_rag
    from data.change import compute_period_change
    from data.db_fetcher import fetch_production_data
    from data.stats import fetch_statistical_assessment
    from data.trend import compute_market_trend

    # Cache {period: {company: RAGResult}} to avoid re-fetching per period.
    period_cache: dict[int, dict] = {}

    total = 0
    agreed = 0
    by_colour: Counter = Counter()
    by_condition: dict[str, dict[str, int]] = {
        f"c{i}": {"analyst_met": 0, "python_met": 0, "agreed": 0} for i in range(1, 5)
    }
    _analyst_cond_keys = [
        "condition_1_stat_range_met",
        "condition_2_market_trend_met",
        "condition_3_relative_change_met",
        "condition_4_data_share_met",
    ]

    for label in labels:
        period: int = label["period"]
        company: str = label["company"]
        analyst_color: str = label["analyst_color"]

        if period not in period_cache:
            try:
                prod_data = fetch_production_data(db_path=_SIM_DB, prod_period=period)
                stats = fetch_statistical_assessment(
                    weeks=26, db_path=_SIM_DB, prod_period=period
                )
                changes = compute_period_change(prod_data)
                trend = compute_market_trend(prod_data)
                rag = compute_rag(stats, changes, trend)
                period_cache[period] = {r.company: r for r in rag.results}
            except Exception:
                period_cache[period] = {}

        rag_result = period_cache[period].get(company)
        if rag_result is None:
            continue

        python_color: str = rag_result.color.value
        total += 1
        if python_color == analyst_color:
            agreed += 1
        by_colour[analyst_color] += 1

        # Condition-level agreement.
        python_conds = [
            rag_result.stat_range_condition.met,
            rag_result.market_trend_condition.met,
            rag_result.relative_change_condition.met,
            rag_result.data_share_condition.met,
        ]
        for i, (ak, py_met) in enumerate(
            zip(_analyst_cond_keys, python_conds), start=1
        ):
            ckey = f"c{i}"
            analyst_met = bool(label[ak])
            if analyst_met:
                by_condition[ckey]["analyst_met"] += 1
            if py_met:
                by_condition[ckey]["python_met"] += 1
            if analyst_met == py_met:
                by_condition[ckey]["agreed"] += 1

    result["total"] = total
    result["agreed"] = agreed
    result["agreement_rate"] = round(agreed / total * 100, 1) if total > 0 else 0.0
    result["by_colour"] = dict(by_colour)
    result["by_condition"] = by_condition


def _shadow_backtest(audit_periods: list[int]) -> dict:
    """Score the current Python RAG rules against analyst-labelled holdout data.

    Requires both ``data/holdout.db`` (analyst labels) and
    ``data/simulation.db`` (historical data to re-run the engine against).
    If either is absent, or if the holdout set is empty, the function still
    returns a valid dict — the ``available`` flag will be ``False`` so the
    caller can display an informative message instead of metrics.

    Parameters
    ----------
    audit_periods :
        The analysis window periods (passed in from ``_gather_evidence`` for
        context, e.g. printing in the report header).

    Returns
    -------
    dict
        ``holdout`` sub-dict with keys:
          ``available``      — True if scoring was possible
          ``total``          — number of (period, company) pairs scored
          ``agreed``         — number where Python colour == analyst colour
          ``agreement_rate`` — percentage (0-100, 1 dp)
          ``by_colour``      — {colour: count} from analyst labels
          ``by_condition``   — {c1..c4: {analyst_met, python_met, agreed}}
    """
    holdout: dict = {
        "available": False,
        "total": 0,
        "agreed": 0,
        "agreement_rate": 0.0,
        "by_colour": {},
        "by_condition": {},
    }

    if not _HOLDOUT_DB.exists() or not _SIM_DB.exists():
        return {"holdout": holdout}

    try:
        from data.holdout import fetch_holdout_labels

        labels = fetch_holdout_labels(db_path=_HOLDOUT_DB)
    except Exception:
        return {"holdout": holdout}

    if not labels:
        return {"holdout": holdout}

    _score_holdout(labels, holdout)
    holdout["available"] = True
    return {"holdout": holdout}


def _print_backtest_and_confirm(backtest: dict, n_amendments: int) -> bool:
    """Print the shadow backtest report and ask the analyst to confirm or abort.

    Parameters
    ----------
    backtest :
        Output of ``_shadow_backtest()``.
    n_amendments :
        Number of accepted amendments about to be written to rules.md.

    Returns
    -------
    bool
        True  — analyst confirmed, proceed with writing rules.md.
        False — analyst aborted, leave rules.md unchanged.
    """
    h = backtest.get("holdout", {})

    print("\n── Shadow Backtest ──────────────────────────────────────────────")

    if not h.get("available"):
        if not _HOLDOUT_DB.exists():
            print("  Holdout database not found — skipping accuracy check.")
        elif not _SIM_DB.exists():
            print("  Simulation database not found — skipping accuracy check.")
        else:
            print("  Holdout set is empty — no labels to score against.")
    else:
        total = h["total"]
        agreed = h["agreed"]
        rate = h["agreement_rate"]
        print(f"  Python RAG vs analyst labels: {agreed}/{total} agreed  ({rate}%)")

        # Per-colour breakdown (sorted by count descending).
        if h["by_colour"]:
            print("\n  By analyst colour:")
            for colour, count in sorted(h["by_colour"].items(), key=lambda x: -x[1]):
                print(f"    {colour:<16} {count} label(s)")

        # Condition-level agreement.
        cond_labels = {
            "c1": "C1 stat_range  ",
            "c2": "C2 market_trend",
            "c3": "C3 rel_change  ",
            "c4": "C4 data_share  ",
        }
        if h["by_condition"] and total > 0:
            print("\n  Condition agreement (Python vs analyst):")
            for ckey, lbl in cond_labels.items():
                cd = h["by_condition"].get(ckey, {})
                cag = cd.get("agreed", 0)
                pct = round(cag / total * 100, 1) if total > 0 else 0.0
                print(f"    {lbl}: {cag}/{total}  ({pct}%)")

    print("─────────────────────────────────────────────────────────────────")
    print(f"\n  {n_amendments} amendment(s) ready to apply to rules.md.")

    while True:
        answer = input("\n  Apply amendments? (y/n): ").strip().lower()
        if answer in ("y", "n"):
            break
        print("  Please enter 'y' or 'n'.")

    return answer == "y"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_refine_rules(reviewer_id: str | None = None) -> None:
    """Run the full rules refinement cycle: gather → propose → review → apply.

    This is the function called by ``main.py`` when ``--refine-rules`` is
    passed on the CLI.  It orchestrates the four-step cycle described in the
    module docstring.

    Parameters
    ----------
    reviewer_id :
        Analyst's name or initials.  If ``None``, the user is prompted
        interactively (same pattern as ``prompt_human_review``).

    Examples
    --------
    Typical analyst flow:
        $ python -m agent.main --refine-rules
        Reviewer ID (initials / username): JD
        Gathering evidence from last 26 periods...
        Calling claude-sonnet-4-6 for rule proposals...
        ── Rules Refinement — 2 proposal(s) ─────────────────
        ...
    """
    client = anthropic.Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        max_retries=3,
    )

    # Resolve reviewer ID — same pattern as prompt_human_review.
    if not reviewer_id:
        reviewer_id = input("Reviewer ID (initials / username): ").strip() or "unknown"

    # Resolve window from env.
    try:
        window = int(os.getenv("REFINE_RULES_WINDOW", _DEFAULT_WINDOW))
    except (ValueError, TypeError):
        window = _DEFAULT_WINDOW

    print(f"\nGathering evidence from last {window} production periods...")
    evidence = _gather_evidence(window)

    n_periods = len(evidence["periods"])
    n_disagree = len(evidence["disagreements"])
    n_override = len(evidence["human_overrides"])

    if n_periods == 0:
        print(
            "  No audit data found. Run the agent at least once before refining rules."
        )
        return

    print(
        f"  Periods: {evidence['periods'][0]}–{evidence['periods'][-1]}  |  "
        f"Disagreements: {n_disagree}  |  Human overrides: {n_override}"
    )

    rules_text = _RULES_PATH.read_text(encoding="utf-8")

    print(f"\nCalling {_REFINE_MODEL} for rule proposals...")
    proposals = _generate_proposals(evidence, rules_text, client)
    print(f"  {len(proposals)} proposal(s) generated.")

    updated_rules, accepted = _interactive_review(proposals, rules_text, reviewer_id)

    if not accepted:
        print("\nNo amendments applied. rules.md unchanged.")
        return

    # Shadow backtest gate: score the current Python rules against holdout
    # labels so the analyst can see the accuracy baseline before committing.
    backtest = _shadow_backtest(evidence["periods"])
    confirmed = _print_backtest_and_confirm(backtest, len(accepted))
    if not confirmed:
        print("\nAmendments not applied. rules.md unchanged.")
        return

    # Write the updated rules.md.
    _RULES_PATH.write_text(updated_rules, encoding="utf-8")
    print(f"\n  ✓ rules.md updated ({len(accepted)} amendment(s) applied).")

    # Append to the governance log.
    _append_log_entry(accepted, evidence["periods"], reviewer_id)

    print(
        f"\n── Refinement complete ──────────────────────────────────────────\n"
        f"  {len(accepted)} amendment(s) applied to rules.md.\n"
        f"  Remember to commit both rules.md and docs/rules_refinement_log.md\n"
        f"  so the governance trail is version-controlled.\n"
    )
