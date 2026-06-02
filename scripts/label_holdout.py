"""
Interactive blind-labelling CLI for the holdout evaluation set.

For each (period, company) pair in 2401-2452 you are shown the raw metric
data with NO agent verdict and asked to:
  1. Assess each of the four RAG conditions (y / n)
  2. Assign a final colour (g / y / sy / r)
  3. Optionally add a note explaining your reasoning

Labels are saved to data/holdout.db after each decision, so the session
can be interrupted and resumed at any time — already-labelled pairs are
skipped automatically.

Prerequisites
-------------
Run these two scripts first (once each):
    $ python scripts/create_database.py       # 2025-2026 data
    $ python scripts/create_holdout_data.py   # 2023-2024 data (holdout baseline)

Usage
-----
Label from the beginning (or resume automatically):
    $ python scripts/label_holdout.py

Skip to a specific starting period:
    $ python scripts/label_holdout.py --start 2415
"""

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.change import ChangeCategory, compute_period_change
from data.db_fetcher import fetch_production_data
from data.holdout import already_labelled, save_holdout_label
from data.stats import RangeCategory, fetch_statistical_assessment
from data.trend import TrendVerdict, compute_market_trend

HOLDOUT_START = 2401
HOLDOUT_END   = 2452
COMPANIES     = ["Babyfun", "Happybaby"]

_COLOUR_ALIASES = {
    "g":              "green",
    "y":              "yellow",
    "sy":             "special_yellow",
    "r":              "red",
    "green":          "green",
    "yellow":         "yellow",
    "special_yellow": "special_yellow",
    "red":            "red",
}

_CONDITION_GUIDE = """\
CONDITION REFERENCE
  C1 stat range  : All metrics in_range or range_1.  range_2 fails C1 unless C4 applies.
  C2 market trend: Company direction matches UK market direction, or both ≤5% (stable).
  C3 rel. change : No metric with a large_positive or large_negative WoW change.
                   Exception: if all other conditions are green, C3 can be overridden.
  C4 data share  : input_data_share provides valid context for range_2 deviations in C1.\
"""

_COLOUR_GUIDE = """\
COLOUR GUIDE
  g  → green          : C1 + C2 + C3 all met (or C3 override when all else green)
  y  → yellow         : C1 met but C2 fails; or C2 met but C1 has range_1 deviations only
  sy → special_yellow : C1 fails (range_2) but C4 gives valid context AND C3 met
  r  → red            : C1 fails (range_2) without C4 context; or C3 fails without override\
"""


def _weeks_in_year(year: int) -> int:
    return date(year, 12, 28).isocalendar().week


def _all_periods() -> list[int]:
    periods, p = [], HOLDOUT_START
    while p <= HOLDOUT_END:
        periods.append(p)
        yy, ww = divmod(p, 100)
        year   = 2000 + yy
        if ww >= _weeks_in_year(year):
            p = (yy + 1) * 100 + 1
        else:
            p += 1
    return periods


def _range_label(rc: RangeCategory) -> str:
    return {
        RangeCategory.range_1:  "range_1 ",
        RangeCategory.range_2:  "range_2 ",
        RangeCategory.outside:  "outside ← OUT",
    }.get(rc, str(rc))


def _large_change(cat: ChangeCategory) -> bool:
    return cat in (ChangeCategory.large_positive, ChangeCategory.large_negative)


def _display(period: int, company: str, idx: int, total: int) -> bool:
    """Render the metric display for one (period, company). Returns False if data missing."""
    width = 68
    yy, ww = divmod(period, 100)
    print(f"\n{'═' * width}")
    print(f"  Period {period}  (20{yy:02d} week {ww:02d})  —  {company:<12}  [{idx} / {total}]")
    print(f"{'═' * width}")

    try:
        data    = fetch_production_data(prod_period=period)
        stats   = fetch_statistical_assessment(weeks=26, prod_period=period)
        trend   = compute_market_trend(data)
        changes = compute_period_change(data)
    except Exception as exc:
        print(f"\n  [ERROR] Could not load data for {period}/{company}: {exc}")
        return False

    comp_stats   = next((a for a in stats.assessments   if a.company == company), None)
    comp_trend   = next((r for r in trend.results       if r.company == company), None)
    comp_changes = next((c for c in changes.assessments if c.company == company), None)

    if comp_stats is None:
        print(f"\n  [WARNING] No statistical data found — was create_holdout_data.py run?")
        return False

    # ── Statistical assessment ─────────────────────────────────────────
    print(f"\nSTATISTICAL ASSESSMENT  (baseline: last {stats.weeks_analysed} weeks)")
    for name in ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"):
        m = getattr(comp_stats, name)
        print(
            f"  {name:<20} value={m.value:>8.4f}  mean={m.mean:>8.4f}  "
            f"1σ=[{m.range_1_lower:.4f},{m.range_1_upper:.4f}]  "
            f"2σ=[{m.range_2_lower:.4f},{m.range_2_upper:.4f}]  "
            f"{_range_label(m.range_category)}  dir={m.direction.value}"
        )

    # ── Market trend ───────────────────────────────────────────────────
    print("\nMARKET TREND")
    if comp_trend:
        verdict_str = {
            TrendVerdict.follows:     "FOLLOWS market",
            TrendVerdict.stable:      "STABLE (both ≤5%)",
            TrendVerdict.not_follows: "DOES NOT FOLLOW market",
        }.get(comp_trend.verdict, comp_trend.verdict.value)
        print(
            f"  UK market : {comp_trend.market_change_pct:+.1f}% WoW   "
            f"{company} : {comp_trend.modelling_change_pct:+.1f}% WoW   "
            f"→ {verdict_str}"
        )
    else:
        print("  [no trend data]")

    # ── Period-on-period changes ───────────────────────────────────────
    print("\nPERIOD-ON-PERIOD CHANGES")
    if comp_changes:
        for name in ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"):
            m    = getattr(comp_changes, name)
            flag = "  ← LARGE" if _large_change(m.category) else ""
            print(
                f"  {name:<20} {m.relative_change:>+7.1f}%  "
                f"({m.previous_value:.4f} → {m.current_value:.4f})  "
                f"{m.category.value}{flag}"
            )
    else:
        print("  [no change data]")

    print()
    return True


def _ask_condition(label: str) -> bool:
    while True:
        raw = input(f"  {label} (y=met / n=not met): ").strip().lower()
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  Please enter y or n.")


def _ask_colour() -> str:
    print()
    print(_COLOUR_GUIDE)
    while True:
        raw = input("\nColour (g / y / sy / r): ").strip().lower()
        if raw in _COLOUR_ALIASES:
            return _COLOUR_ALIASES[raw]
        print("  Valid inputs: g, y, sy, r  (or full names: green, yellow, special_yellow, red)")


def _ask_notes() -> str | None:
    raw = input("Notes (optional, press Enter to skip): ").strip()
    return raw if raw else None


def label_all(start_period: int = HOLDOUT_START) -> None:
    all_periods = [p for p in _all_periods() if p >= start_period]
    pairs       = [(p, c) for p in all_periods for c in COMPANIES]
    total       = len(pairs)

    done_before = sum(1 for p, c in pairs if already_labelled(p, c))
    print(f"\nHoldout labelling session — {total} pairs total, {done_before} already done.")
    if done_before == total:
        print("All periods labelled. Run the evaluation harness to compute accuracy.")
        return

    for idx, (period, company) in enumerate(pairs, start=1):
        if already_labelled(period, company):
            print(f"  [skip] {period} / {company} — already labelled")
            continue

        data_ok = _display(period, company, idx, total)
        if not data_ok:
            skip = input("Skip this period? (y to skip, Enter to retry): ").strip().lower()
            if skip == "y":
                continue
            _display(period, company, idx, total)

        print(_CONDITION_GUIDE)
        print("\nAssess each condition:")
        c1 = _ask_condition("C1 (statistical range)")
        c2 = _ask_condition("C2 (market trend)")
        c3 = _ask_condition("C3 (relative change)")
        c4 = _ask_condition("C4 (data share context)")

        colour = _ask_colour()
        notes  = _ask_notes()

        save_holdout_label(
            period=period,
            company=company,
            analyst_color=colour,
            condition_1=c1,
            condition_2=c2,
            condition_3=c3,
            condition_4=c4,
            notes=notes,
        )
        print(f"  ✓ Saved: {period} / {company} → {colour}  (C1={c1} C2={c2} C3={c3} C4={c4})")

    labelled_now = sum(1 for p, c in pairs if already_labelled(p, c))
    print(f"\nSession complete. {labelled_now}/{total} pairs labelled in holdout.db.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind-label holdout periods 2401-2452.")
    parser.add_argument(
        "--start",
        type=int,
        default=HOLDOUT_START,
        metavar="YYWW",
        help=f"Resume from this period (default: {HOLDOUT_START})",
    )
    args = parser.parse_args()
    label_all(start_period=args.start)


if __name__ == "__main__":
    main()
