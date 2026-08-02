"""Prints the four-level MLOps leaderboard to stdout.

The leaderboard is read-only: it queries the three runtime databases
(rag_audit.db, session.db, tags.db) and formats the results for the
terminal.  No writes are performed.

Levels rendered
---------------
L1  Overall Health     — colour distribution bar chart + agreement rates
L2  Per-Colour Detail  — per-RAG-colour breakdown with top failed conditions
L3  Agent Quality      — LLM-vs-Python strictness bias, condition failure rates
L4  Human Validation   — human review coverage, human/LLM/Python agreement,
                          override direction histogram

Example
-------
    $ python -m agent.main --leaderboard
"""

from data.leaderboard import Leaderboard, fetch_leaderboard
from data.session_store import fetch_token_usage_report

# Emoji symbols mapped from the RAG colour string stored in the database.
# Keeps display logic centralised so changing a symbol only touches this dict.
_SYMBOL = {
    "green": "🟢 GREEN",
    "yellow": "🟡 YELLOW",
    "special_yellow": "🟡 SPECIAL YELLOW",
    "red": "🔴 RED",
}

# Fixed display width for all section dividers.
_W = 64
_DIV = "─" * _W


def _bar(pct: float, width: int = 20) -> str:
    """Render a filled Unicode block-character progress bar.

    Uses ``round`` rather than ``int`` so 50 % fills exactly half the bar
    rather than being truncated to 49 %.

    Parameters
    ----------
    pct :
        Percentage value in [0, 100].
    width :
        Total character width of the bar (default 20).

    Returns
    -------
    str
        A string of length ``width`` made of ``█`` (filled) and ``░`` (empty).

    Examples
    --------
    >>> _bar(50.0, width=10)
    '█████░░░░░'
    >>> _bar(100.0, width=4)
    '████'
    >>> _bar(0.0, width=4)
    '░░░░'
    """
    filled = round(pct / 100 * width)
    return "█" * filled + "░" * (width - filled)


def _agreement_line(
    label: str, rate: float | None, agreed: int | None, total: int | None
) -> str:
    """Format a single agreement-rate row for display.

    When ``rate`` is ``None`` (no data yet), a placeholder message is shown
    instead of a percentage and bar — avoids ZeroDivisionError on fresh installs.

    Parameters
    ----------
    label :
        Left-hand label, e.g. ``"LLM / Python"``.
    rate :
        Agreement percentage in [0, 100], or ``None`` if no data.
    agreed :
        Number of agreed verdicts (shown in parentheses), or ``None``.
    total :
        Total verdicts compared, or ``None``.

    Returns
    -------
    str
        Formatted line ready for ``print()``.

    Examples
    --------
    >>> _agreement_line("LLM / Python", 85.0, 17, 20)
    '  LLM / Python                85.0%  █████████████████░░░  (17/20)'
    >>> _agreement_line("Human / LLM", None, None, None)
    '  Human / LLM                   no data yet'
    """
    if rate is None:
        return f"  {label:<28}  no data yet"
    return f"  {label:<28}  {rate:>5.1f}%  {_bar(rate)}  ({agreed}/{total})"


def print_leaderboard(lb: Leaderboard | None = None) -> None:
    """Print the full four-level MLOps leaderboard to stdout.

    Parameters
    ----------
    lb :
        Pre-built ``Leaderboard`` object (used in tests to inject mock data).
        If ``None`` (the default), ``fetch_leaderboard()`` is called to
        read from the three runtime databases.

    Examples
    --------
    Print live leaderboard from the databases:
        >>> print_leaderboard()

    Inject a mock leaderboard (useful in tests):
        >>> print_leaderboard(lb=mock_leaderboard)
    """
    # Allow callers (e.g. tests) to pass a pre-built Leaderboard so they
    # don't need real database files on disk.
    if lb is None:
        lb = fetch_leaderboard()

    print(f"\n{'=' * _W}")
    print("  MLOps Leaderboard — Modelling Results Agent")
    # Trim the ISO timestamp to seconds (drop microseconds) and replace the
    # 'T' separator with a space for readability: "2025-06-01T12:34:56.789" → "2025-06-01 12:34:56"
    print(f"  Generated : {lb.generated_at[:19].replace('T', ' ')} UTC")
    print(f"  Sessions  : {lb.total_sessions}")
    print(f"{'=' * _W}")

    if lb.total_sessions == 0:
        print("\n  No sessions recorded yet. Run the agent first.\n")
        print("=" * _W)
        return

    # ── Level 1: Overall Health ──────────────────────────────────────
    # The divider trick: _DIV is 64 chars; slicing from position 22 gives a
    # line that starts right after the section label, keeping all sections
    # visually aligned at the same total width.
    print(f"\n── L1  Overall Health  {_DIV[22:]}")
    print("\n  Colour distribution:")
    for cc in lb.colour_distribution:
        symbol = _SYMBOL.get(cc.color, cc.color.upper())
        bar = _bar(cc.pct)
        print(f"    {symbol:<18}  {cc.count:>4}  ({cc.pct:>5.1f}%)  {bar}")

    print("\n  Agreement rates:")
    a = lb.agreement
    print(
        _agreement_line(
            "LLM / Python", a.llm_python_rate, a.llm_python_agreed, a.llm_python_total
        )
    )
    # Segmented view (Phase 2): shown only once skills-assisted verdicts
    # exist, because until then the segments are just the overall rate.
    # A skills-assisted LLM sees more data than the Python cross-check, so
    # its disagreement is not pure drift — compare segments, don't pool them.
    if a.skills_total:
        print(
            _agreement_line(
                "  · skills-assisted",
                a.skills_rate,
                a.skills_agreed,
                a.skills_total,
            )
        )
        print(
            _agreement_line(
                "  · plain (no skills)",
                a.plain_rate,
                a.plain_agreed,
                a.plain_total,
            )
        )
    print(
        _agreement_line(
            "Human / LLM", a.human_llm_rate, a.human_llm_agreed, a.human_llm_total
        )
    )
    print(
        _agreement_line(
            "Human / Python",
            a.human_python_rate,
            a.human_python_agreed,
            a.human_python_total,
        )
    )

    # ── Level 2: Per-Colour Detail ───────────────────────────────────
    print(f"\n── L2  Per-Colour Detail  {_DIV[24:]}")
    for cl in lb.by_colour:
        # Skip colours with zero sessions to avoid cluttering the output.
        if cl.total_sessions == 0:
            continue
        symbol = _SYMBOL.get(cl.color, cl.color.upper())
        print(f"\n  {symbol}  ({cl.total_sessions} sessions)")
        print(f"    LLM/Python agreement : {cl.llm_python_agreement_rate:.1f}%")
        if cl.human_llm_agreement_rate is not None:
            print(f"    Human/LLM agreement  : {cl.human_llm_agreement_rate:.1f}%")
        if cl.top_failed_conditions:
            # Only show conditions that actually failed at least once; cap at 3
            # to keep the output scannable.
            top = [c for c in cl.top_failed_conditions if c.failures > 0][:3]
            if top:
                cond_str = "  |  ".join(f"{c.condition} {c.rate:.0f}%" for c in top)
                print(f"    Top failed conditions: {cond_str}")
        if cl.recent_prod_periods:
            print(
                f"    Recent periods       : {', '.join(str(p) for p in cl.recent_prod_periods)}"
            )
        if cl.top_tags:
            print(f"    Common tags          : {', '.join(cl.top_tags[:4])}")

    # ── Level 3: Agent Quality ───────────────────────────────────────
    print(f"\n── L3  Agent Quality  {_DIV[20:]}")
    q = lb.agent_quality
    # "Stricter" = LLM assigned a worse colour (higher rank in the severity
    # order green < yellow < special_yellow < red) than Python did.
    print(
        f"\n  LLM stricter than Python : {q.llm_stricter_than_python} sessions "
        f"(LLM assigned a worse colour)"
    )
    print(
        f"  LLM looser than Python   : {q.llm_looser_than_python} sessions "
        f"(LLM assigned a better colour)"
    )
    print("\n  Overall condition failure rates:")
    for cf in q.condition_failure_rates:
        bar = _bar(cf.rate, width=15)
        print(
            f"    {cf.condition:<26}  {cf.rate:>5.1f}%  {bar}  ({cf.failures} failures)"
        )

    # ── Level 4: Human Validation ────────────────────────────────────
    print(f"\n── L4  Human Validation (ground-ish truth)  {_DIV[42:]}")
    hv = lb.human_validation
    print(
        f"\n  Sessions reviewed : {hv.sessions_reviewed} / {hv.total_sessions} "
        f"({hv.review_coverage_pct:.1f}%)"
    )
    # Pass None for agreed/total here because the leaderboard HumanValidation
    # model only carries the rate (not the raw counts) for the L4 lines.
    print(_agreement_line("Human / LLM", hv.human_llm_rate, None, None).rstrip())
    print(_agreement_line("Human / Python", hv.human_python_rate, None, None).rstrip())

    if hv.avg_confidence is not None:
        print(f"  Avg reviewer confidence : {hv.avg_confidence:.1f} / 5")

    if hv.overrides:
        print("\n  Override directions (LLM → Human):")
        for ov in hv.overrides:
            # Inline import inside the loop is intentional: _SYMBOL is already
            # imported at module level; the local names just alias it for brevity.
            from_sym = _SYMBOL.get(ov.from_color, ov.from_color)
            to_sym = _SYMBOL.get(ov.to_color, ov.to_color)
            print(f"    {from_sym}  →  {to_sym}  :  {ov.count}×")
    else:
        print("\n  No human overrides recorded yet.")

    print(f"\n{'=' * _W}\n")


def print_usage_report() -> None:
    """Print a token-usage and cost summary from all past sessions.

    Queries the ``token_usage`` table in ``traces.db`` and prints:
      * Aggregate totals (sessions, tokens, cost).
      * Average cost per session.
      * A rolling list of the 10 most recent sessions (newest first) showing
        production period, token breakdown, and per-session cost.

    The ``cache_read_tokens`` figure is the observable signal that the
    think-model's prompt-cache threshold has been crossed (1,024 tokens on
    Sonnet 4.6); a non-zero value means the stable system-prompt prefix
    (rules + few-shot) is being served from cache, reducing per-call input
    costs by ~90 %.

    Examples
    --------
    Print the usage report from the CLI:
        >>> print_usage_report()
    """
    report = fetch_token_usage_report()

    print(f"\n{'=' * _W}")
    print("  Token Usage & Cost Report")
    print(f"{'=' * _W}")

    if report["total_sessions"] == 0:
        print("\n  No token usage recorded yet. Run the agent first.\n")
        print("=" * _W)
        return

    print(f"\n  Sessions tracked : {report['total_sessions']}")
    print(f"  Total cost       : ${report['total_cost_usd']:.4f} USD")
    print(f"  Avg cost/session : ${report['avg_cost_usd']:.4f} USD")
    print("\n  Cumulative tokens:")
    print(f"    Input (non-cached) : {report['total_input_tokens']:,}")
    print(f"    Output             : {report['total_output_tokens']:,}")
    cache_tok = report["total_cache_read_tokens"]
    cache_label = (
        f"{cache_tok:,}" if cache_tok else "0  (cache threshold not yet crossed)"
    )
    print(f"    Cache reads        : {cache_label}")

    # Per-model cost breakdown (Phase 2 / D2: think() on Sonnet, summary on
    # Haiku).  Rows logged before the model column existed show as 'unknown'.
    if report.get("by_model"):
        print("\n  Cost by model:")
        for row in report["by_model"]:
            cost = row["cost"] or 0.0
            print(f"    {row['model']:<32} {row['calls']:>5} call(s)  ${cost:.4f}")

    print(f"\n{'─' * _W}")
    print("  Recent sessions (newest first):")
    print(
        f"  {'Period':<8}  {'In tok':>8}  {'Out tok':>8}  {'Cached':>8}  {'Cost USD':>10}  Session"
    )
    print(f"  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 10}  {'─' * 12}")
    for row in report["recent"]:
        period = str(row.get("prod_period") or "—")
        inp = row.get("input_tokens", 0)
        out = row.get("output_tokens", 0)
        cached = row.get("cache_read_tokens", 0)
        cost = row.get("estimated_cost_usd", 0.0)
        sid = row.get("session_id", "")
        print(
            f"  {period:<8}  {inp:>8,}  {out:>8,}  {cached:>8,}  {cost:>10.4f}  {sid}"
        )

    print(f"\n{'=' * _W}\n")
