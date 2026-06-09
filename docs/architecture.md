# Architecture

This document explains how the system is designed, how data flows through it, and why key design decisions were made.

---

## Overview

The system is an **observe → think → act** agent loop. Each run corresponds to one production period (one ISO week). The agent:

1. **Observes** — pulls raw data from the database and runs five pure-Python computations to produce structured metrics.
2. **Thinks** — sends all metrics plus a markdown rules document to a language model, which returns a structured verdict (colour + conditions + narrative) for each company.
3. **Acts** — displays the report, logs the LLM verdict alongside a deterministic Python cross-check, and finalises the session in three logging databases.

The loop is intentionally simple — one run per invocation, no retry, no multi-turn conversation. The LLM is called exactly once per run.

---

## Data Pipeline (Observe Phase)

All five computations in the observe phase are **pure functions** — they read from SQLite and return Pydantic models. They have no side effects and can be called independently.

```
simulation.db
      │
      ▼
db_fetcher.py ─── fetch_production_data()
      │           Returns: ProductionData
      │             ├── modelling_results: list[ModellingResult]
      │             │     current period + previous period per company
      │             └── market_data: list[MarketData]
      │                   UK market sales current + previous period
      │
      ├──▶ stats.py ──── fetch_statistical_assessment(weeks=26)
      │                  Queries the last 26 weeks of history from simulation.db
      │                  Computes mean + std_dev per metric per company
      │                  Classifies current value into range_1 / range_2 / outside
      │                  Returns: StatisticalAssessment
      │
      ├──▶ change.py ─── compute_period_change(data)
      │                  Uses the two periods already in ProductionData
      │                  Computes % change, categorises into 7 buckets
      │                  Returns: PeriodChangeAssessment
      │
      ├──▶ trend.py ──── compute_market_trend(data)
      │                  Compares company modelling change vs UK market change
      │                  Classifies as follows / stable / not_follows
      │                  Returns: MarketTrendAssessment
      │
      └──▶ rag.py ─────  compute_rag(stats, changes, trend)
                         Runs all four RAG conditions deterministically
                         Assigns colour per company (Python cross-check)
                         Returns: RAGAssessment
```

All five outputs are bundled into `AgentState`, a plain Python dataclass, and passed to the think phase.

### Why compute stats separately from db_fetcher?

`db_fetcher.fetch_production_data()` only fetches **two periods** (current and previous). `stats.fetch_statistical_assessment()` fetches a **rolling window of N weeks** (default 26) independently. This separation keeps the data models clean: `ProductionData` is the "what happened this week" snapshot, `StatisticalAssessment` is the "what is normal over time" baseline.

### Why 26 weeks for the statistical baseline?

26 weeks is half a year — long enough to capture both seasonal peaks (Children's Day and Christmas) in the baseline, which prevents the model from flagging normal seasonal elevation as an anomaly. The value is configurable via `_STAT_WEEKS = 26` in `agent.py`.

---

## Period Arithmetic

Periods are `YYWW` integers (e.g. `2619` = 2026 week 19). The agent always works with:

- `prod_period` = current ISO week − 1
- `prev_period` = current ISO week − 2

The function `_offset_period(yyww, offset)` in `db_fetcher.py` handles year-boundary wrapping correctly. It uses `date(year, 12, 28).isocalendar().week` to find the number of ISO weeks in a given year — this is the correct way to determine whether a year has 52 or 53 ISO weeks (ISO weeks are defined such that week 1 contains the first Thursday of the year; some years have 53 weeks).

**Example of year wrapping:**

```
_offset_period(2501, -1)  →  2452   (2025 week 1 − 1 = 2024 week 52)
_offset_period(2453, +1)  →  2501   (2024 week 53 + 1 = 2025 week 1)
```

---

## The RAG Decision System

### Python cross-check (rag.py)

The Python RAG engine evaluates four conditions and derives a colour from them deterministically. The conditions interact:

```
C1 (stat range) ◄──── C4 (data share context)
      │                    │
      │   C4 can justify   │
      │   range_2 deviations in C1
      │
C2 (market trend)          ── evaluated independently
C3 (relative change) ◄── exception: green override when C1+C2+C4 very well met
```

**Colour assignment logic:**

| Conditions not met | Special case | Colour |
|---|---|---|
| 0 | — | GREEN |
| 1 (C3 only, others very well met) | Green override | GREEN |
| 1 (any) | — | GREEN (minor note) |
| 2 | — | YELLOW |
| 3 | C2 is the one that IS met | SPECIAL YELLOW |
| 3 | C2 is among those NOT met | RED |
| 4 | — | RED |

**"Very well met"** for the green override means: C1 clean (all range_1, not just range_2 justified), C2 = follows (not just stable), and C4 met.

### LLM decision (agent.py)

The LLM receives:
1. A two-block system prompt: role instructions + `rules.md` (with `cache_control: ephemeral`)
2. All five computed results, formatted as plain text tables

It returns a `LLMDecision` Pydantic model via Anthropic tool use: `tool_choice` is forced to a single `submit_rag_decision` tool whose `input_schema` is the `LLMDecision` JSON schema, and the tool input is validated with Pydantic (retrying on `ValidationError`). `temperature=0` is used to minimise run-to-run variance (not a strict determinism guarantee).

The LLM is the **authoritative decision-maker**. The Python RAG runs as a **silent cross-check** — it is never shown to the LLM and never overrides the LLM verdict. The comparison is logged to `rag_audit.db` and used by the leaderboard to measure agent quality over time.

### Why let the LLM decide instead of just using the Python rules?

The Python rules are a faithful re-implementation of the markdown rules document. The point of having the LLM decide is to:

1. **Simulate the real analyst workflow** — the analyst reads the rules document and eyeballs the numbers, rather than running a script.
2. **Capture nuance** — the LLM can reason about interactions between conditions that the deterministic rules might not fully express.
3. **Detect drift** — when LLM and Python disagree, it reveals either a rule ambiguity or a case where the LLM is reasoning differently from the written rules. Both are actionable signals.

---

## Prompt Caching

`rules.md` is placed in the system prompt as a second content block with `cache_control: ephemeral` (Backlog #23). This separates stable content (rules = model instructions, unchanged across runs) from variable content (metrics = per-run data in the user message).

```
system = [
    {"type": "text", "text": role_instructions},              # block 1
    {"type": "text", "text": rules_md, "cache_control": ...}, # block 2 — cacheable
]
user = [metrics_prompt]                                        # changes every run
```

**Activation threshold:** Haiku 4.5 requires ≥ 4,096 tokens in the cached prefix. The current `rules.md` is ~2,600 tokens, so `cache_read_input_tokens` will be zero until the prefix grows (e.g. as few-shot analyst corrections accumulate). The `cache_control` marker is structural groundwork — it activates silently once the prefix is large enough, with no further code change needed.

**Cache TTL vs run cadence:** The ephemeral cache has a ~5-minute TTL. The weekly scheduled run therefore never reads a warm cache across runs — caching pays off only when many calls happen within the TTL window: `--backfill-range` sweeps, holdout backfills, and the schema-validation retry loop. For the single weekly production run, the layout is groundwork rather than an active saving.

---

## Agreement-Rate Alerting

`check_agreement_alert()` in `rag_audit.py` (Backlog #21) is called at the end of every `act()`. It examines the `agreed` column for the most recent N rows (default: 10) and emits a console warning if the agreement rate falls below a threshold (default: 70%).

**Why a sliding window?** A single outlier period can drop the all-time agreement rate by only a fraction of a percent, masking a real trend. A window of 10 rows (~5 periods for two companies) provides early warning while filtering random noise.

**Configuration:** `AGREEMENT_ALERT_THRESHOLD` and `AGREEMENT_ALERT_WINDOW` in `.env`. These are read at call time, so changes take effect without restarting the process.

---

## Rules Governance Cycle

`--refine-rules` (Backlog #24) closes the feedback loop between agent behaviour and the rules document:

```
human_reviews  ──┐
rag_audit       ──┼──▶ _gather_evidence() ──▶ Sonnet (claude-sonnet-4-6)
tags.db        ──┘                             ──▶ list[proposals]
                                                     │
                                              _interactive_review()
                                                     │
                                              ┌──────┴───────────┐
                                              ▼                  ▼
                                         accept/edit         reject
                                              │
                                    rules.md updated
                                    docs/rules_refinement_log.md appended
```

**Why Sonnet for this step?** The synthesis task — cross-referencing disagreement patterns, human override reasoning, and the current rules text to identify specific ambiguities — requires multi-step reasoning that Haiku is not optimised for. Sonnet is used only for this periodic review, not for the per-run classification.

**Why a log file?** Every accepted amendment is appended to `docs/rules_refinement_log.md` with before/after text, rationale, date range reviewed, and approver ID. This file is committed to git alongside `rules.md`, making the full governance trail visible in PR diffs and commit history.

---

## Three-Tier Session Logging

Every run produces entries in three SQLite databases. The tiers are designed for **token-cost-efficient retrieval** when the agent needs to reflect on its own history.

```
tags.db  ─────────────────────────────────  Tier 1 (cheapest)
  tags table: session_id, tag
  Examples:
    period:2619
    babyfun:green
    happybaby:yellow
    llm_python:babyfun:agreed
    llm_python:happybaby:disagreed
    market_trend_failed:happybaby
    outside:wrmsle:happybaby
    stat_range_failed:babyfun

  Use to: filter sessions, find patterns (e.g. "all sessions where wrmsle was outside")

session.db  ──────────────────────────────  Tier 2 (medium)
  sessions table:  session_id, started/ended_at, prod_period, status, summary
  step_log table:  step-level duration and outcome (observe / think / act)
  human_reviews:   analyst verdicts, overrides, confidence scores

  Use to: get a readable summary of a session without fetching traces

traces.db  ───────────────────────────────  Tier 3 (most expensive)
  trace_steps table: full input_data and output_data JSON per step
  llm_calls table:   full prompt, full response, token counts, duration

  Use to: debug a specific run, replay the exact LLM input, audit decisions
```

Tags are generated **deterministically** (no LLM call) in `session_store._generate_tags()`. The summary is a cheap `claude-haiku` call (150 tokens, temperature=0) summarising the session in 2–3 sentences.

---

## RAG Audit Log

Every run appends one row **per company** to `data/rag_audit.db`:

```
rag_audit
  id                   auto-increment
  logged_at            UTC ISO timestamp
  prod_period          YYWW integer
  company              "Babyfun" or "Happybaby"
  llm_color            LLM's verdict
  python_color         Python RAG's verdict
  agreed               1 if they match, 0 if not
  llm_justification    LLM's free-text justification
  python_justification Python's rule-based justification
  llm_conditions       JSON: {"c1": true, "c2": false, "c3": true, "c4": true}
  python_conditions    JSON: {"c1": true, "c2": false, "c3": true, "c4": true}
```

This is the primary source of truth for the MLOps leaderboard.

---

## Human-in-the-Loop Feedback

Running with `--review` triggers `prompt_human_review()` after the agent completes. An analyst interactively reviews each company:

1. Sees the LLM verdict and Python cross-check.
2. Agrees → human_color = llm_color.
3. Disagrees → chooses a colour, provides reasoning.
4. Rates their confidence 1–5.

Results are stored in `data/session.db` → `human_reviews` table:

```
human_reviews
  session_id, prod_period, company, reviewed_at, reviewer_id
  llm_color, python_color, human_color
  agrees_with_llm    (1/0)
  agrees_with_python (1/0)
  override           (1 if human_color != llm_color)
  reasoning          (free text)
  confidence         (1–5)
```

Human verdicts serve as **weak supervision / ground-ish truth** for the leaderboard's L4 section.

---

## Four-Level MLOps Leaderboard

The leaderboard (`leaderboard.py`) builds a `Leaderboard` Pydantic model from all three source databases and the `leaderboard_report.py` renders it to the terminal.

```
L1  Overall Health
      Colour distribution across all runs (% GREEN / YELLOW / SPECIAL YELLOW / RED)
      LLM/Python agreement rate (primary quality signal)
      Human/LLM and Human/Python agreement rates (when reviews exist)

L2  Per-Colour Detail
      For each colour: how many company-verdicts assigned, LLM/Python agreement rate,
      top failing conditions (e.g. C2 fails 80% of the time in RED sessions),
      recent prod_periods, common session tags

L3  Agent Quality
      LLM stricter than Python: count of sessions where LLM assigned a worse colour
      LLM looser than Python: count of sessions where LLM assigned a better colour
      Overall condition failure rates (how often each of C1–C4 fails)

L4  Human Validation
      Review coverage: X of Y sessions reviewed
      Human/LLM agreement rate
      Human/Python agreement rate
      Override direction histogram (e.g. "LLM said RED → Human said YELLOW: 3×")
      Average reviewer confidence
```

A **session** in the leaderboard is defined as a distinct `prod_period` value in `rag_audit.db`. One session may contain verdicts for multiple companies.

---

## Simulation Database

`data/simulation.db` is **not a real data source** — it is a synthetic dataset generated by `scripts/create_database.py` with `random.seed(42)` for reproducibility.

### Seasonal pattern

Both companies and the UK market share two Gaussian seasonal peaks per year:

```
Toys sold
    │                         ██
    │                       ██  ██              ████
    │        ██           ██      ██          ██    ██
    │      ██  ██       ██          ██      ██        ██
    │____██______██___██______________██___██____________ weeks
         18  22  26                47 51 53
         ↑ Children's Day           ↑ Christmas
```

The amplitude of each peak differs per company (Babyfun has a slightly stronger Children's Day peak; Happybaby has a slightly stronger Christmas peak).

### Model quality metric behaviour

| Metric | Normal behaviour | Seasonal behaviour |
|---|---|---|
| `wrmsle` | ~0.12 | Rises to ~0.25 near peaks (harder to forecast) |
| `wrmsle_baseline` | Always ≥ `wrmsle` | Random lift of 0–0.40 above `wrmsle` |
| `input_data_share` | ~0.90, small noise | No seasonal pattern |
| `wpse` | Gaussian around 0, σ≈0.12 | No seasonal pattern |
| `wpse_total` | Correlated with `wpse`, σ≈0.08 additional noise | No seasonal pattern |

`wrmsle_baseline` is **never used by the RAG logic** — it is stored in the database for reference only.
