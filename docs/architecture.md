# Architecture

This document explains how the system is designed, how data flows through it, and why key design decisions were made.

---

## Overview

The system is an **observe → think → act** agent loop. Each run corresponds to one production period (one ISO week). The agent:

1. **Observes** — pulls raw data from the database and runs five pure-Python computations to produce structured metrics.
2. **Thinks** — sends all metrics plus a markdown rules document to a language model, which returns a structured verdict (colour + conditions + narrative) for each company.
3. **Acts** — displays the report, logs the LLM verdict alongside a deterministic Python cross-check, and finalises the session in three logging databases.

The loop runs one production review per invocation. With skills **disabled**
(the default), the RAG-classification step is a single LLM request on
`config.THINK_MODEL` (Sonnet 4.6, decision D2), retried only if it fails schema
validation. With skills **enabled** (`--skills`), `think()` becomes a bounded
tool-use loop: the LLM may invoke registered analysis skills (metric history,
period comparison, condition drill-down) before submitting its verdict — up to
`config.SKILL_MAX_TURNS` investigation turns, spend-cap aware, always ending in
the same structured verdict. See [`skills_layer.md`](skills_layer.md) §9.
Either way, a run makes **at least two** LLM calls in total: the classification
call(s) in `think()` plus a cheap one-paragraph Haiku summary call in
`SessionStore.finalize()` during `act()`. The periodic `--refine-rules` cycle
adds a separate Sonnet call, and `--dry-run` skips DB writes but still makes
the LLM calls.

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

26 weeks is half a year — long enough to capture both seasonal peaks (Children's Day and Christmas) in the baseline, which prevents the model from flagging normal seasonal elevation as an anomaly. The value is configurable via `STAT_WEEKS = 26` in `src/config.py` (the single source of truth for model IDs, pricing, and tuning parameters).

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
1. A **two- or three-block** system prompt: role instructions + `rules.md` (with
   `cache_control: ephemeral`) + an optional few-shot corrections block (see below).
2. The four computed metric sections (market trend, statistics, period change),
   formatted as plain text with companies in a randomised order.

Company names in the prompt are **anonymised** to random aliases first (see the
Anonymisation section below).

It returns a `LLMDecision` Pydantic model via Anthropic tool use: `tool_choice` is
forced to a single `submit_rag_decision` tool whose `input_schema` is the `LLMDecision`
JSON schema, and the tool input is validated with Pydantic (retrying up to
`config.LLM_RETRIES` = 5 times on `ValidationError`, with defensive coercion of known
LLM misformats such as a stringified `verdicts` array). `temperature=0` is used to
minimise run-to-run variance (not a strict determinism guarantee).

`LLMDecision` carries, per company, the four condition booleans, the colour, and a
justification — plus two free-text fields: `narrative` (internal analyst audience) and
`client_narrative` (a 3–5 sentence jargon-free summary for an external client, forbidden
from mentioning metric names, sigma, condition numbers, or colour labels). After
validation the whole decision is de-anonymised back to real company names before any
display or DB write.

### Few-shot calibration from analyst overrides

At agent start-up, `fetch_recent_overrides(n=5)` reads the most recent cases where a
human analyst changed the LLM's verdict. If any exist, they are formatted into a
"Recent Analyst Corrections" block and appended as a third system block (also
`cache_control: ephemeral`, placed **after** the rules block so the rules cache key is
unaffected). This gives the model concrete calibration examples for the judgement calls
the written rules don't fully capture — closing the loop from human review back into
agent behaviour.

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
    {"type": "text", "text": role_instructions},               # block 1
    {"type": "text", "text": rules_md, "cache_control": ...},   # block 2 — cacheable
    {"type": "text", "text": few_shot_corrections,              # block 3 — optional,
     "cache_control": ...},                                     #           cacheable
]
user = [metrics_prompt]                                         # changes every run
```

The few-shot block (block 3) is present only when recent analyst overrides exist. It is
placed **after** the rules block so that adding or updating overrides does not change the
rules block's cache key.

**Activation threshold:** the minimum cacheable prefix is model-dependent — 1,024 tokens on Sonnet 4.6 (`config.THINK_MODEL` since decision D2), vs 4,096 on Haiku 4.5. The ~2,600-token `rules.md` block therefore clears Sonnet's threshold and caches on repeated `think()` calls within the TTL window (retry loop, skill-loop iterations, backfill sweeps) — where under Haiku it silently fell short. The observable signal is a non-zero `cache_read_tokens` in the `--usage` report.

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
                                       _shadow_backtest()  ── score current rules
                                              │                 vs holdout labels
                                              ▼                 (accuracy + per-condition)
                                   _print_backtest_and_confirm()  ── analyst confirms
                                              │                       before anything is written
                                    rules.md updated
                                    docs/rules_refinement_log.md appended
```

**Shadow-backtest gate.** After the analyst has accepted/edited/rejected proposals but
**before anything is written to disk**, `_shadow_backtest()` re-runs the current
deterministic Python rules against the analyst-labelled holdout set (`data/holdout.db` +
`data/simulation.db`) and reports overall agreement and per-colour / per-condition
breakdowns. `_print_backtest_and_confirm()` shows this measured baseline and asks the
analyst to confirm before the accepted amendments are applied. If the holdout data is
unavailable the cycle still runs — the report just notes that no backtest was possible.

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
  llm_calls table:   full (anonymised) prompt, full response, token counts,
                     duration, and the anon_mapping used for that call
  token_usage table: per-run input / output / cache-read / cache-creation token
                     counts and estimated cost (queried by the --usage report)

  Use to: debug a specific run, replay the exact LLM input, audit decisions, track cost
```

The `llm_calls.prompt` column stores the **anonymised** prompt; the `anon_mapping`
column stores the `{real_name: alias}` dict for that call so the real prompt can be
reconstructed during debugging without a re-run. New columns (`token_usage` table,
`anon_mapping`, and the `sessions.review_duration_seconds` / `estimated_cost_usd`
columns) are added to pre-existing databases via idempotent `ALTER TABLE` migrations in
`SessionStore.__init__`.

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

## Anonymisation & Bias Control

`agent/anonymise.py` sits at the LLM boundary. In `observe()`, `build_anon_mapping()`
produces two things: a bijective `{real_name: alias}` map (aliases are random
`AdjectiveAnimal` pairs, e.g. `AmberFalcon`, drawn without replacement — 26 × 22 = 572
unique combinations) and a randomly **shuffled** company order.

- `anonymise(prompt, mapping)` replaces real names with aliases (longest name first,
  to avoid substring shadowing) before the prompt leaves the process.
- All prompt sections iterate in the shuffled order, so the same company never appears
  in the same position across runs.
- `deanonymise()` reverses the mapping on the LLM's JSON response (via a single
  round-trip) before any display or database write, so `rag_audit.db`, `tags.db`,
  `human_reviews`, and the leaderboard always record real names.

This eliminates two biases: **name bias** (model priors about real brands) and
**position bias** (early-token over-weighting).

---

## Cost Tracking

Every LLM call in `think()` (one per loop iteration when skills are enabled) is
priced **per model** via `config.compute_call_cost()` and the
`config.MODEL_PRICING` table — necessary since decision D2 split the models:
`think()` runs on Sonnet ($3/$15 per MTok) while the session summary stays on
Haiku ($1/$5). Cache reads bill at ~10% of the input rate and 5-minute-TTL
cache writes at 1.25×:

```
regular_input = input_tokens - cache_read_tokens
call_cost = compute_call_cost(model, regular_input, output_tokens,
                              cache_read_tokens, cache_creation_tokens)
```

Each call writes its own `token_usage` row (with a `model` column) immediately,
so cost is recorded even if a later loop iteration crashes. The cumulative
`run_cost_usd` is printed in the terminal report. If `ANTHROPIC_SPEND_CAP_USD`
is set, crossing it both prints a warning and makes the skill loop abort
further investigation turns (the final verdict is still produced).
`main.py --usage` aggregates the table into total/average cost, cumulative
token counts, a per-model cost breakdown, and the 10 most recent runs — with
no agent run required.

Pricing constants in `config.py` carry a `COST_LAST_VERIFIED` date; verify against the
current Anthropic pricing page before quoting figures.

---

## Evaluation Harness

Separate from the runtime leaderboard, `scripts/evaluate.py` measures **correctness**
against an independent ground truth, which the LLM/Python agreement rate cannot (both
engines apply the same rules, so agreement measures rule-fidelity, not correctness).

```
data/holdout.db (holdout.py)
  holdout_set: period, company, analyst_color, condition_1..4_met, notes, labelled_at
  Populated by an analyst via scripts/label_holdout.py over the 2023–2024 holdout
  periods generated by scripts/create_holdout_data.py.

scripts/evaluate.py
  For each labelled (period, company): re-run the deterministic Python RAG engine and
  compare its colour to analyst_color. Produces:
    • overall accuracy
    • confusion matrix (analyst label × engine colour)
    • per-colour precision / recall / F1 (one-vs-rest)
    • condition-level agreement (C1–C4)
    • LLM-vs-analyst accuracy for any holdout rows that also exist in rag_audit.db
  Flags: --json (machine-readable), --verbose (per-row disagreements).
```

The same scoring logic backs the `--refine-rules` shadow-backtest gate. Note the shipped
holdout is **synthetic**, so the numbers validate the harness rather than real-world
skill; on a real deployment the holdout would be re-labelled from real periods.

---

## Simulation Database

`data/simulation.db` is **not a real data source** — it is a synthetic dataset generated by `scripts/create_database.py` with `random.seed(42)` for reproducibility. The 2023–2024 holdout rows are added separately by `scripts/create_holdout_data.py` (seeded with `2024` so the holdout distribution differs from the operational window).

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
