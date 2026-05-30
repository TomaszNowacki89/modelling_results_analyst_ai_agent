"""
Evaluation harness — Python RAG engine accuracy against analyst ground-truth labels.

Reads analyst labels from data/holdout.db, re-runs the deterministic Python
engine on each labelled period, and produces:
  - Overall accuracy
  - Confusion matrix (analyst label → Python colour)
  - Per-colour precision / recall / F1
  - Condition-level agreement (C1-C4)
  - LLM vs analyst comparison if rag_audit.db has matching rows

Prerequisites
-------------
  python scripts/create_database.py      # 2025-2026 data
  python scripts/create_holdout_data.py  # 2023-2024 holdout data
  python scripts/label_holdout.py        # analyst ground-truth labels

Usage
-----
  python scripts/evaluate.py
  python scripts/evaluate.py --json
  python scripts/evaluate.py --verbose   # show per-row disagreements
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.rag import RAGResult, compute_rag
from data.change import compute_period_change
from data.db_fetcher import fetch_production_data
from data.holdout import HOLDOUT_DB, fetch_holdout_labels
from data.rag_audit import DB_PATH as AUDIT_DB
from data.stats import fetch_statistical_assessment
from data.trend import compute_market_trend

COLOURS = ["green", "yellow", "special_yellow", "red"]

_SHORT = {
    "green": "green  ",
    "yellow": "yellow ",
    "special_yellow": "sp_yel ",
    "red": "red    ",
}


def _short(colour: str) -> str:
    return _SHORT.get(colour, colour[:7])


def _fetch_llm_verdicts() -> dict[tuple[int, str], str]:
    """Return {(period, company): llm_color} from rag_audit.db, or {} if absent."""
    if not Path(AUDIT_DB).exists():
        return {}
    try:
        with sqlite3.connect(AUDIT_DB) as conn:
            rows = conn.execute(
                "SELECT prod_period, company, llm_color FROM rag_audit"
            ).fetchall()
        return {(int(p), c): color for p, c, color in rows}
    except sqlite3.Error:
        return {}


def _run_python_rag(period: int) -> dict[str, RAGResult] | None:
    """Re-run the Python RAG engine for one holdout period.

    Returns {company: RAGResult}, or None when simulation data is unavailable.
    """
    try:
        data = fetch_production_data(prod_period=period)
        if not data.modelling_results:
            return None
        stats = fetch_statistical_assessment(weeks=26, prod_period=period)
        changes = compute_period_change(data)
        trend = compute_market_trend(data)
        rag = compute_rag(stats, changes, trend)
        return {r.company: r for r in rag.results}
    except Exception:
        return None


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return round(p, 3), round(r, 3), round(f1, 3)


def run_evaluation(verbose: bool = False) -> dict:
    """Run the full evaluation and return a results dict."""
    labels = fetch_holdout_labels()
    if not labels:
        print(
            "No labels found in holdout.db.\n"
            "Run: python scripts/label_holdout.py"
        )
        return {}

    llm_verdicts = _fetch_llm_verdicts()

    # confusion[analyst_colour][python_colour] = count
    confusion: dict[str, dict[str, int]] = {c: {pc: 0 for pc in COLOURS} for c in COLOURS}

    # condition agreement: {c1..c4: [bool — did Python agree with analyst?]}
    cond_match: dict[str, list[bool]] = {f"c{i}": [] for i in range(1, 5)}

    # LLM comparison (only rows where rag_audit has a matching verdict)
    llm_confusion: dict[str, dict[str, int]] = {c: {pc: 0 for pc in COLOURS} for c in COLOURS}
    llm_total = 0

    evaluated = 0
    correct = 0
    skipped = 0

    # Cache per period so we don't re-run the pipeline for every company row.
    rag_cache: dict[int, dict[str, RAGResult] | None] = {}

    for row in labels:
        period = int(row["period"])
        company = row["company"]
        analyst_colour = row["analyst_color"]

        if period not in rag_cache:
            rag_cache[period] = _run_python_rag(period)

        result_map = rag_cache[period]
        if result_map is None or company not in result_map:
            skipped += 1
            if verbose:
                print(f"  [skip] {period}/{company} — no simulation data")
            continue

        rag_result = result_map[company]
        python_colour = rag_result.color.value

        # Confusion matrix
        if analyst_colour in confusion:
            pc = python_colour if python_colour in COLOURS else python_colour
            if pc in confusion[analyst_colour]:
                confusion[analyst_colour][pc] += 1

        evaluated += 1
        if python_colour == analyst_colour:
            correct += 1
        elif verbose:
            print(
                f"  [diff] {period}/{company}: "
                f"analyst={analyst_colour!r}  python={python_colour!r}"
            )

        # Condition-level agreement
        analyst_cond = {
            "c1": bool(row["condition_1_stat_range_met"]),
            "c2": bool(row["condition_2_market_trend_met"]),
            "c3": bool(row["condition_3_relative_change_met"]),
            "c4": bool(row["condition_4_data_share_met"]),
        }
        python_cond = {
            "c1": rag_result.stat_range_condition.met,
            "c2": rag_result.market_trend_condition.met,
            "c3": rag_result.relative_change_condition.met,
            "c4": rag_result.data_share_condition.met,
        }
        for key in ("c1", "c2", "c3", "c4"):
            cond_match[key].append(analyst_cond[key] == python_cond[key])

        # LLM comparison
        llm_colour = llm_verdicts.get((period, company))
        if llm_colour and analyst_colour in llm_confusion:
            lc = llm_colour if llm_colour in COLOURS else llm_colour
            if lc in llm_confusion[analyst_colour]:
                llm_confusion[analyst_colour][lc] += 1
            llm_total += 1

    # Per-colour precision / recall / F1
    per_colour: dict[str, dict[str, float]] = {}
    for colour in COLOURS:
        tp = confusion[colour][colour]
        fp = sum(confusion[ac][colour] for ac in COLOURS if ac != colour)
        fn = sum(confusion[colour][pc] for pc in COLOURS if pc != colour)
        p, r, f1 = _prf(tp, fp, fn)
        per_colour[colour] = {"precision": p, "recall": r, "f1": f1}

    # Condition agreement summary
    conditions = {
        key: {
            "agreed": sum(vals),
            "total": len(vals),
            "rate": round(sum(vals) / len(vals), 3) if vals else 0.0,
        }
        for key, vals in cond_match.items()
    }

    llm_correct = sum(llm_confusion[ac][ac] for ac in COLOURS) if llm_total > 0 else 0

    return {
        "evaluated": evaluated,
        "skipped": skipped,
        "correct": correct,
        "accuracy": round(correct / evaluated, 3) if evaluated > 0 else 0.0,
        "confusion": confusion,
        "per_colour": per_colour,
        "conditions": conditions,
        "llm": {
            "total": llm_total,
            "correct": llm_correct,
            "accuracy": round(llm_correct / llm_total, 3) if llm_total > 0 else None,
            "confusion": llm_confusion,
        },
    }


def _print_report(results: dict, verbose: bool = False) -> None:
    if not results:
        return

    evaluated = results["evaluated"]
    correct = results["correct"]
    accuracy = results["accuracy"]
    skipped = results["skipped"]
    confusion = results["confusion"]

    print("\n=== Evaluation Harness — Python RAG vs Analyst Ground Truth ===\n")
    print(f"  Labels evaluated : {evaluated}")
    if skipped:
        print(f"  Skipped          : {skipped}  (no simulation data — run create_holdout_data.py)")
    print(f"\n  Overall accuracy : {accuracy:.1%}  ({correct}/{evaluated})\n")

    # Confusion matrix
    print("--- Confusion Matrix (rows = analyst label, cols = Python colour) ---\n")
    header = "              " + "  ".join(f"{_short(c)}" for c in COLOURS)
    print(header)
    for ac in COLOURS:
        row_str = (
            f"  {_short(ac)}  |"
            + "  ".join(f"{confusion[ac][pc]:>7}" for pc in COLOURS)
        )
        print(row_str)

    # Per-colour P/R/F1
    print("\n--- Per-Colour Precision / Recall / F1 ---\n")
    print(f"  {'Colour':<16}  Precision    Recall        F1")
    print(f"  {'-'*16}  ---------   -------   -------")
    for colour in COLOURS:
        m = results["per_colour"][colour]
        print(
            f"  {_short(colour):<16}  {m['precision']:>7.3f}   "
            f"{m['recall']:>9.3f}   {m['f1']:>7.3f}"
        )

    # Condition-level agreement
    print("\n--- Condition-Level Agreement (Python vs Analyst) ---\n")
    labels_map = {
        "c1": "C1 stat range    ",
        "c2": "C2 market trend  ",
        "c3": "C3 rel. change   ",
        "c4": "C4 data share    ",
    }
    for key, cond in results["conditions"].items():
        rate_str = f"{cond['rate']:.1%}"
        print(
            f"  {labels_map[key]}: {rate_str:>7}  ({cond['agreed']}/{cond['total']})"
        )

    # LLM comparison (only shown if rag_audit has matching holdout rows)
    llm = results["llm"]
    if llm["total"] > 0:
        llm_acc = f"{llm['accuracy']:.1%}" if llm["accuracy"] is not None else "n/a"
        print(
            f"\n--- LLM vs Analyst ({llm['total']} matching rows in rag_audit.db) ---\n"
        )
        print(f"  LLM accuracy   : {llm_acc}  ({llm['correct']}/{llm['total']})")
        print(
            f"  Python accuracy: {accuracy:.1%}  ({correct}/{evaluated})  "
            f"(all {evaluated} labelled rows)"
        )

    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Python RAG engine accuracy against holdout ground-truth labels."
    )
    parser.add_argument(
        "--json", dest="as_json", action="store_true", help="Output machine-readable JSON"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Print per-row disagreements"
    )
    args = parser.parse_args()

    results = run_evaluation(verbose=args.verbose and not args.as_json)

    if args.as_json:
        print(json.dumps(results, indent=2))
    else:
        _print_report(results)


if __name__ == "__main__":
    main()
