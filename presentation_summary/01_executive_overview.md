# Modelling Results Interpreter — Executive Overview

> **Source file 1 of 3.** This document explains *what the system does* and *why the
> agentic AI approach is worth adopting*. File 2 gives the pseudo-code walkthrough of
> the whole codebase. File 3 gives the reusable design patterns and the pitch talking
> points. Feed all three to NotebookLM together.
>
> **Audience & format:** written for a **deep-dive** to **data scientists and MLEs**
> (with **MLOps engineers** as a later audience). It assumes the reader is comfortable
> with statistics, evaluation metrics, and production ML concerns, and deliberately
> engages the *sharp* technical objections (determinism, eval leakage, circular
> agreement metrics, schema-failure rates) rather than hand-waving them.

---

## The one-sentence summary

An **observe → think → act AI agent** that reviews weekly toy-sales modelling results,
assigns a traffic-light (RAG) health status per company using a language model, and
**cross-checks every LLM decision against a deterministic Python engine** — logging
everything for MLOps monitoring, human review, and continuous rule improvement.

---

## The business problem it solves

Every week a demand-forecasting model produces toy-sales estimates for two companies
(**Babyfun** and **Happybaby**). Before those numbers are published, **an analyst has
to decide whether the output looks healthy or whether something broke** — model
degradation, bad input data, or a genuine market anomaly.

Today that decision is:

- **Manual** — a person eyeballs metrics against a rules document every week.
- **Slow and unscalable** — it does not backfill history or run at 3 a.m. unattended.
- **Inconsistent** — two analysts (or the same analyst on two days) may judge
  differently.
- **Undocumented** — the reasoning behind "looks fine to me" is rarely captured.

This project automates that judgement **without throwing away human oversight or
auditability** — which is exactly the sweet spot where an agentic approach beats both
"just write a script" and "just ask a chatbot."

---

## What one run does, end to end

```
1. OBSERVE  Pull this week's + last week's results from the database.
            Compute (pure Python, no LLM):
              • statistical baseline over the last 26 weeks (mean / σ / range)
              • period-on-period % change per metric
              • market-trend alignment vs the UK market
              • a deterministic Python RAG colour (the "silent cross-check")

2. THINK    Send all computed metrics + a Markdown rules document to a language
            model (Claude Haiku 4.5). The model returns a STRUCTURED verdict:
              • a colour (GREEN / YELLOW / SPECIAL YELLOW / RED) per company
              • which of the 4 acceptance conditions passed/failed
              • an internal analyst narrative
              • a plain-English client summary

3. ACT      Print the report. Log the LLM verdict next to the Python cross-check.
            Persist everything across three tiers of storage. Fire a drift alert
            if the LLM and Python engines have been disagreeing recently.
```

The LLM is the **decision-maker** (it mimics the real analyst reading the rules).
The Python engine is a **silent auditor** running the same rules deterministically.
**When the two disagree, that disagreement is the single most valuable signal in the
system** — it flags either an ambiguous rule or a drifting model, both of which are
actionable.

---

## Why this is the persuasive case for agentic AI

This repo is deliberately built as a **reference pattern** for how to put an LLM into a
real production decision loop *responsibly*. The features below map directly to the
questions a technical reviewer (DS / MLE / MLOps) will probe — file 3, Part C answers
the sharper follow-ups (temperature≠determinism, agreement circularity, eval leakage):

| Concern a reviewer will raise | How this project answers it |
|---|---|
| "LLMs are non-deterministic / can't be trusted" | Every LLM verdict is cross-checked against a deterministic Python engine; agreement rate is tracked over time and alerts on drift. |
| "How do we know it's any good?" | An **evaluation harness** scores the engine against analyst-labelled ground-truth holdout data (accuracy, confusion matrix, precision/recall/F1 per colour). |
| "We can't have a black box making calls" | **Human-in-the-loop** review lets analysts confirm or override any verdict; overrides are logged and fed back as few-shot calibration examples. |
| "Rules change — will it rot?" | A **rules-governance cycle** analyses disagreements and human overrides, then proposes edits to the rules document for human sign-off. |
| "What did it actually do last March?" | **Three-tier logging** (tags → summaries → full traces) makes every historical run queryable at the right cost. |
| "This will get expensive" | Per-run **cost tracking**, a spend cap, and prompt-cache-ready layout keep token spend visible and bounded. |
| "Vendor lock-in / privacy" | Company names are **anonymised** before the prompt ever leaves the process; real names are restored only after the response is parsed. |
| "It's a toy that won't survive contact with ops" | **Scheduled entry point**, `.env`-driven config, cron template, dry-run mode, and a four-level **MLOps leaderboard** are all built in. |

The headline message for the pitch:

> **Agentic AI here is not "let the model decide and hope." It is a governed loop:
> the model proposes, deterministic code audits, humans oversee, evaluation measures,
> and the rules improve over time.** That is a template any modelling/analytics team
> can copy.

---

## The four RAG colours (the output vocabulary)

| Colour | Rough meaning | Analyst action |
|---|---|---|
| 🟢 GREEN | Results healthy | Safe to accept |
| 🟡 YELLOW | Two conditions unmet | Review recommended |
| 🟡 SPECIAL YELLOW | Stats poor **but** market signal still aligned | Escalate, don't reject outright |
| 🔴 RED | Serious problems incl. wrong market direction | Do not accept without full manual review |

Colour is derived from **four acceptance conditions**:

- **C1 Statistical range** — are quality metrics within their normal 2σ band?
- **C2 Market trend** — does the model move in the same direction as the UK market?
- **C3 Relative change** — did any metric swing more than 50% week-on-week?
- **C4 Data-share context** — does input-data availability justify borderline deviations?

---

## Tech stack at a glance

- **Language:** Python 3
- **LLM:** Claude **Haiku 4.5** for per-run classification (fast, cheap, structured
  output via forced tool-use); Claude **Sonnet** for the periodic rules-refinement
  reasoning task.
- **Data models:** Pydantic throughout (validated structured I/O).
- **Storage:** SQLite — one static simulation database plus four runtime databases
  (tags, session, traces, rag_audit, holdout).
- **Ops:** `.env` config, Makefile, pytest suite, pre-commit (black/isort), CI, cron
  template, dry-run mode.

---

## How to read the other two files

- **`02_pseudocode_walkthrough.md`** — the whole repository expressed as readable,
  language-agnostic pseudo-code, module by module. This is the technical backbone of
  the presentation.
- **`03_agentic_patterns_and_pitch.md`** — the reusable agentic design patterns
  distilled out of the code, plus objection-handling and a suggested pilot plan for
  persuading the team.
