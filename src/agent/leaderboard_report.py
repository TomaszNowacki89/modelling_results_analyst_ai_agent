"""Prints the four-level MLOps leaderboard to stdout."""

from data.leaderboard import Leaderboard, fetch_leaderboard

_SYMBOL = {
    "green":          "🟢 GREEN",
    "yellow":         "🟡 YELLOW",
    "special_yellow": "🟡 SPECIAL YELLOW",
    "red":            "🔴 RED",
}

_W = 64
_DIV = "─" * _W


def _bar(pct: float, width: int = 20) -> str:
    filled = round(pct / 100 * width)
    return "█" * filled + "░" * (width - filled)


def _agreement_line(label: str, rate: float | None, agreed: int | None, total: int | None) -> str:
    if rate is None:
        return f"  {label:<28}  no data yet"
    return f"  {label:<28}  {rate:>5.1f}%  {_bar(rate)}  ({agreed}/{total})"


def print_leaderboard(lb: Leaderboard | None = None) -> None:
    if lb is None:
        lb = fetch_leaderboard()

    print(f"\n{'=' * _W}")
    print(f"  MLOps Leaderboard — Modelling Results Agent")
    print(f"  Generated : {lb.generated_at[:19].replace('T', ' ')} UTC")
    print(f"  Sessions  : {lb.total_sessions}")
    print(f"{'=' * _W}")

    if lb.total_sessions == 0:
        print("\n  No sessions recorded yet. Run the agent first.\n")
        print("=" * _W)
        return

    # ── Level 1: Overall Health ──────────────────────────────────────
    print(f"\n── L1  Overall Health  {_DIV[22:]}")
    print("\n  Colour distribution:")
    for cc in lb.colour_distribution:
        symbol = _SYMBOL.get(cc.color, cc.color.upper())
        bar    = _bar(cc.pct)
        print(f"    {symbol:<18}  {cc.count:>4}  ({cc.pct:>5.1f}%)  {bar}")

    print("\n  Agreement rates:")
    a = lb.agreement
    print(_agreement_line("LLM / Python",   a.llm_python_rate, a.llm_python_agreed,  a.llm_python_total))
    print(_agreement_line("Human / LLM",    a.human_llm_rate,  a.human_llm_agreed,   a.human_llm_total))
    print(_agreement_line("Human / Python", a.human_python_rate, a.human_python_agreed, a.human_python_total))

    # ── Level 2: Per-Colour Detail ───────────────────────────────────
    print(f"\n── L2  Per-Colour Detail  {_DIV[24:]}")
    for cl in lb.by_colour:
        if cl.total_sessions == 0:
            continue
        symbol = _SYMBOL.get(cl.color, cl.color.upper())
        print(f"\n  {symbol}  ({cl.total_sessions} sessions)")
        print(f"    LLM/Python agreement : {cl.llm_python_agreement_rate:.1f}%")
        if cl.human_llm_agreement_rate is not None:
            print(f"    Human/LLM agreement  : {cl.human_llm_agreement_rate:.1f}%")
        if cl.top_failed_conditions:
            top = [c for c in cl.top_failed_conditions if c.failures > 0][:3]
            if top:
                cond_str = "  |  ".join(f"{c.condition} {c.rate:.0f}%" for c in top)
                print(f"    Top failed conditions: {cond_str}")
        if cl.recent_prod_periods:
            print(f"    Recent periods       : {', '.join(str(p) for p in cl.recent_prod_periods)}")
        if cl.top_tags:
            print(f"    Common tags          : {', '.join(cl.top_tags[:4])}")

    # ── Level 3: Agent Quality ───────────────────────────────────────
    print(f"\n── L3  Agent Quality  {_DIV[20:]}")
    q = lb.agent_quality
    print(f"\n  LLM stricter than Python : {q.llm_stricter_than_python} sessions "
          f"(LLM assigned a worse colour)")
    print(f"  LLM looser than Python   : {q.llm_looser_than_python} sessions "
          f"(LLM assigned a better colour)")
    print("\n  Overall condition failure rates:")
    for cf in q.condition_failure_rates:
        bar = _bar(cf.rate, width=15)
        print(f"    {cf.condition:<26}  {cf.rate:>5.1f}%  {bar}  ({cf.failures} failures)")

    # ── Level 4: Human Validation ────────────────────────────────────
    print(f"\n── L4  Human Validation (ground-ish truth)  {_DIV[42:]}")
    hv = lb.human_validation
    print(f"\n  Sessions reviewed : {hv.sessions_reviewed} / {hv.total_sessions} "
          f"({hv.review_coverage_pct:.1f}%)")
    print(_agreement_line("Human / LLM",    hv.human_llm_rate,    None, None).rstrip())
    print(_agreement_line("Human / Python", hv.human_python_rate, None, None).rstrip())

    if hv.avg_confidence is not None:
        print(f"  Avg reviewer confidence : {hv.avg_confidence:.1f} / 5")

    if hv.overrides:
        print("\n  Override directions (LLM → Human):")
        for ov in hv.overrides:
            from_sym = _SYMBOL.get(ov.from_color, ov.from_color)
            to_sym   = _SYMBOL.get(ov.to_color,   ov.to_color)
            print(f"    {from_sym}  →  {to_sym}  :  {ov.count}×")
    else:
        print("\n  No human overrides recorded yet.")

    print(f"\n{'=' * _W}\n")
