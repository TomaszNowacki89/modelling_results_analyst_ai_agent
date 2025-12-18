# src/app/prompt_builder.py
from typing import List, Dict


def build_chart_prompt(chart_summaries: List[Dict]) -> str:
    instructions = (
        "You are an expert data analyst.\n"
        "You will receive JSON-like descriptions of charts.\n"
        "For each chart, describe:\n"
        "1) Main trend\n"
        "2) Anomalies or outliers\n"
        "3) Notable patterns or seasonality\n"
        "4) Actionable insights.\n\n"
    )

    body_lines = []
    for i, summary in enumerate(chart_summaries, start=1):
        body_lines.append(f"Chart {i}: {summary}")

    return instructions + "\n".join(body_lines)
