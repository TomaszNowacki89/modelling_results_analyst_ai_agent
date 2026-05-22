# Progress Log — Modelling Results Interpreter AI Agent

> Last updated: 2026-05-22

---

## Completed Work

### Phase 1 — Foundation & Data Layer

**Commit: `Add simulated SQLite database with toy sales data`**
- Created `data/simulation.db` with two tables: `modelling_results` and `market_trend`
- Two-year synthetic dataset (2025–2026, weekly YYWW format) for Babyfun and Happybaby retailers + UK market benchmark
- Seasonal peaks modelled with Gaussian bumps: Children's Day (week 22) and Christmas (week 51)

**Commit: `Add db_fetcher module with Pydantic output models`**
- `src/data/db_fetcher.py` — fetches current and previous production periods from SQLite
- Pydantic models: `ModellingResult`, `MarketData`, `ProductionData`
- YYWW period arithmetic with year-boundary wrapping (`_offset_period`)

**Commit: `Add five metric columns to modelling_results`**
- Extended the database and fetcher with: `wrmsle`, `wrmsle_baseline`, `input_data_share`, `wpse`, `wpse_total`
- `scripts/create_database.py` updated to generate realistic metric distributions per metric type

---

### Phase 2 — Agent Core & Rules

**Commit: `Add observe-think-act agent for modelling results review`**
- `src/agent/agent.py` — `ModellingAgent` class with the three-phase loop
- OpenAI GPT-4o-mini integration with structured output (`LLMDecision` Pydantic schema)
- `src/agent/main.py` — CLI entry point

**Commit: `Add statistical assessment tool for modelling results`**
- `src/data/stats.py` — 26-week rolling historical baseline per metric per company
- Sigma-band classification: `range_1` / `range_2` / `outside`
- Direction labelling with separate absolute stable band for near-zero wpse metrics

**Commit: `Add agent acceptance rules (Rule 1: market trend alignment)`**
- `src/agent/rules.md` — business rules document read by the LLM every run
- `src/data/trend.py` — Rule 1 evaluation: `follows` / `stable` / `not_follows` verdicts

**Commit: `Add Rules 2-4 and PeriodChangeAssessment model`**
- `src/data/change.py` — period-on-period relative % change with seven-category labels
- Seven categories: `large_positive` → `large_negative` (±50 % threshold for "large")

**Commit: `Add RAG status system with four-condition logic`**
- `src/agent/rag.py` — four-condition deterministic RAG engine
  - C1: statistical range (2σ boundary check for quality metrics)
  - C2: market trend direction alignment
  - C3: relative change (>50 % flags a Condition 3 failure)
  - C4: input_data_share context for range_2 deviations
- Green-override exception: large C3 change allowed GREEN if C1/C2/C4 all clean
- Special Yellow: market direction aligned but statistical/change conditions failed

**Commit: `Close agent gaps: wire all tools into observe-think-act loop`**
- All five pre-computation modules wired into `observe()`: stats, changes, trend, python RAG
- Python RAG runs as a silent cross-check alongside the LLM verdict

**Commit: `LLM owns RAG colour decision; Python rag.py runs as silent cross-check`**
- LLM is the primary decision-maker; Python RAG is audit/cross-check only
- Structured output enforced via `beta.chat.completions.parse` (guaranteed JSON schema)
- `LLMConditions`, `LLMCompanyVerdict`, `LLMDecision` Pydantic models

---

### Phase 3 — Logging, HITL & Leaderboard

**Commit: `Add three-tier session logging: tags → summaries → full traces`**
- `src/data/session_store.py` — `SessionStore` class managing three SQLite databases
  - Tier 1 `tags.db`: deterministic keyword tags (near-zero query cost)
  - Tier 2 `session.db`: LLM-generated 2–3 sentence session summaries + step timings
  - Tier 3 `traces.db`: full prompt/response payloads + token counts for every LLM call
- Tag taxonomy: `period:YYWW`, `<company>:<colour>`, `llm_python:<company>:agreed/disagreed`, `outside:<metric>:<company>`, failed-condition tags

**Commit: `Add MLOps leaderboard and human-in-the-loop feedback`**
- `src/data/leaderboard.py` — four-level leaderboard built from all three runtime databases
  - L1 Overall Health: colour distribution + LLM/Python/human agreement rates
  - L2 Per-Colour Detail: session counts, failed conditions, top tags, recent periods
  - L3 Agent Quality: LLM-stricter vs LLM-looser bias counts, condition failure rates
  - L4 Human Validation: review coverage, human/LLM/Python agreement, override histogram
- `src/agent/leaderboard_report.py` — terminal renderer with Unicode progress bars
- `src/data/human_feedback.py` — interactive CLI for human analyst HITL reviews
  - Captures: reviewer ID, verdict, free-text reasoning, confidence (1–5)
  - `--review` flag in `main.py` triggers the flow after agent run
- `src/data/rag_audit.py` — `rag_audit.db` audit log: one row per company per run, LLM vs Python colours, condition flags as JSON

---

### Phase 4 — Security & Reliability Fixes

**Commit: `Address P0 security and P1 reliability backlog items`** *(Backlog P0 item 1, P1 items 2–5)*
- **P0**: Removed `.env` from git tracking; added to `.gitignore`; created `.env.example` with placeholder values
- **P1 item 2**: Added `None`-guard on `completion.choices[0].message.parsed` — raises `RuntimeError` with `finish_reason` on LLM refusal
- **P1 item 3**: Added `max_retries=3` to the OpenAI client — SDK handles exponential backoff for transient failures and rate limits
- **P1 item 4**: Added descriptive `KeyError` guard in `compute_rag()` — crash with context if a company is missing from changes or trend data
- **P1 item 5**: Fixed `Leaderboard.total_sessions` semantics — now counts distinct `prod_period` values consistently throughout L1–L4

---

### Phase 5 — Documentation

**Commit: `Add comprehensive project documentation`** *(Backlog P4 items 14–15)*
- `README.md` — full rewrite: architecture diagram, setup steps, CLI usage, RAG logic explanation, leaderboard level descriptions
- `docs/architecture.md` — deep dive: data pipeline, agent loop internals, logging hierarchy, leaderboard design decisions
- `docs/modules.md` — per-file, per-function reference with parameter descriptions (~33 KB)
- `BACKLOG.md` — prioritised improvement backlog with 26 items across P0–P7

---

### Phase 6 — Code Documentation

**Commit: `Add detailed docstrings, examples, and inline comments to all scripts`** *(this session)*
- All 13 Python source files supplemented with comprehensive inline documentation
- Every module has a docstring explaining purpose, architecture context, and usage
- All Pydantic model classes have attribute-level docstring descriptions
- All functions/methods have NumPy-style docstrings: `Parameters`, `Returns`, `Raises`, `Examples`
- Senior-dev-style code annotated in detail — key patterns explained:
  - YYWW period arithmetic and ISO year-boundary wrapping (`db_fetcher.py`)
  - Dict-comprehension `**kwargs` unpacking into dataclass constructors (`stats.py`)
  - `(a >= 0) == (b >= 0)` sign-equality shortcut for direction comparison (`trend.py`)
  - `or None` sentinel pattern for Optional Pydantic fields (`leaderboard.py`)
  - C1/C4 coupling and the green-override exception embedding in reason string (`rag.py`)
  - `executescript` vs `execute` for multi-statement DDL (`session_store.py`)
  - `uuid4().hex[:12]` entropy and birthday-problem collision note (`session_store.py`)
  - `not cond.get(k, True)` conservative missing-key handling (`leaderboard.py`)
  - `executemany` bulk insert 10–50× speedup rationale (`create_database.py`)

---

### Phase 7 — MLOps Loop Closure

**Commit: `Add .env-driven production config and period analysis notebook`** *(Backlog #26, #27)*
- **#26 — `.env`-driven production config**: extended `.env.example` with `RUN_MODE`, `RUN_PERIOD`, `BACKFILL_START`, `BACKFILL_END`, `REVIEWER_ID`; `main.py` now reads these env vars before `argparse` via `python-dotenv` (CLI flags always override); `prompt_human_review()` accepts `reviewer_id` to skip interactive prompt; enables zero-argument scheduled runs via `scripts/run_scheduled.py`
- **#27 — Period analysis notebook**: `research/period_analysis.ipynb` with three sections:
  - RAG conditions heatmap (`px.imshow`, discrete 6-colour scale mapping condition met/not-met and verdict colours)
  - Metric time-series with UK market overlay (`px.line` with `facet_row`; year-gap fixed by converting YYWW → ISO dates via `datetime.date.fromisocalendar`)
  - Market-following heatmap (C2 verdict across all periods and companies, `px.imshow` with 2-colour discrete scale)
  - Rules displayed as rendered Markdown in the notebook for reference

**Commit: `Add agreement alerting, scheduler, prompt caching, and rules refinement`** *(Backlog #21, #22, #23, #24)*
- **#21 — Agreement-rate alerting**: `check_agreement_alert()` in `src/data/rag_audit.py`; sliding window of last N rows (default 10); configurable threshold (default 70%); called automatically at the end of every `act()`; configurable via `AGREEMENT_ALERT_THRESHOLD` / `AGREEMENT_ALERT_WINDOW` in `.env`
- **#22 — Scheduler entry point**: `scripts/run_scheduled.py` (imports and calls `main()`; adds `src/` to path; zero CLI flags needed when `.env` is configured); `scripts/cron_example.sh` (annotated bash wrapper with log rotation, venv activation, exit-code handling, and optional Slack/email alerting)
- **#23 — Prompt caching**: `rules.md` moved from user message into a second system-prompt block with `cache_control: ephemeral`; `_build_prompt()` now takes only `state` (metrics only); system parameter to `messages.create()` is a list of two content dicts; structural groundwork for Haiku caching threshold (activates when prefix > 4,096 tokens)
- **#24 — Rules refinement cycle**: `src/agent/refine_rules.py` with `run_refine_rules()` entry point; queries `human_reviews` + `rag_audit` + `tags.db` for evidence; calls `claude-sonnet-4-6` to propose amendments (tool_use for structured output); interactive `a/e/r` CLI for per-proposal accept/edit/reject; applies accepted changes to `rules.md` and appends structured entries to `docs/rules_refinement_log.md`; `--refine-rules` flag wired into `main.py`

---

## Planned Work (from Backlog)

### P2 — Tests *(not started)*

| # | Item | Notes |
|---|------|-------|
| 6 | Unit tests for `rag.py` — all colour paths | Most critical logic: 0/1/2/3/4 conditions not met, green override, special_yellow vs red |
| 7 | Unit tests for `_offset_period()` in `db_fetcher.py` | Year-boundary wrapping is subtle and currently untested |
| 8 | End-to-end `compute_rag()` tests with fixture objects | `StatisticalAssessment` / `PeriodChangeAssessment` fixtures needed |
| 9 | Unit tests for `_build_colour_distribution()` and `_build_agreement()` | `leaderboard.py` builder functions |

---

### P3 — Dependencies & Tooling *(not started)*

| # | Item | Notes |
|---|------|-------|
| 10 | Rewrite `requirements.txt` as minimal curated set | Split into `requirements.txt` (runtime: openai, pydantic, python-dotenv) and `requirements-dev.txt` (black, isort, flake8, mypy, pytest) |
| 11 | Fix UTF-16 encoding of `requirements.txt` | Currently breaks `pip install -r` on most systems |
| 12 | Add GitHub Actions CI workflow | Lint (`black --check`, `isort --check`, `flake8`) + `pytest` on every PR |
| 13 | Standardise env var name `OPEN_AI_API_KEY` → `OPENAI_API_KEY` | Match the OpenAI SDK's own default to reduce setup friction |

---

### P4 — Security *(partially done — one action still required)*

| # | Item | Status |
|---|------|--------|
| 1 | Rotate the OpenAI API key if a real key was ever committed to git history | **Manual action required by repo owner** — cannot be automated; even after `.env` is removed from tracking, a key committed historically remains in `git log` and must be invalidated in the OpenAI dashboard |

---

### P5 — Code Quality *(not started)*

| # | Item | Notes |
|---|------|-------|
| 16 | Wrap all SQLite connections in context managers (`with sqlite3.connect(...) as conn:`) | Prevents connection leaks on exceptions; affects all six database-touching files |
| 17 | Move `_ensure_table()` out of `log_human_review()` hot path | Currently called on every insert; should be called once at module import or first use |
| 18 | Extract constants into a single `config.py` | `_MODEL`, `_STAT_WEEKS`, `temperature`, `_SUMMARY_MODEL`, `_SUMMARY_TOKENS` currently spread across `agent.py` and `session_store.py` |
| 19 | Resolve circular import in `rag.py` | Late `from data.change import CompanyChange` at bottom of file; restructure into a shared `models.py` if needed |

---

### P6 — Loop Closure / Core MLOps Capability *(partially done)*

| # | Item | Status |
|---|------|--------|
| 20 | Feed human overrides back as few-shot examples in the system prompt | Not started — most direct path to "learns over time" |
| 21 | Runtime agreement-rate alerting | ✅ Done — `check_agreement_alert()` in `rag_audit.py` |
| 22 | Weekly scheduler entry point | ✅ Done — `scripts/run_scheduled.py` + `scripts/cron_example.sh` |
| 23 | Prompt caching for `rules.md` | ✅ Done — system-prompt second block with `cache_control: ephemeral` |
| 24 | Rules refinement cycle with HITL sign-off | ✅ Done — `src/agent/refine_rules.py`, `--refine-rules` CLI flag |

---

### P7 — Nice to Have *(not started)*

| # | Item | Notes |
|---|------|-------|
| 23 | Add `mypy` to pre-commit and CI | Type annotations are mostly present already; would catch `None`/`Optional` bugs early |
| 24 | Upgrade `.pre-commit-config.yaml` hooks | Currently pinned to v3.2.0 (2021); update to current versions |
| 25 | Add `--period` CLI flag to `main.py` | Allow backfilling a specific YYWW period instead of always using current week |
| 26 | Add `--dry-run` CLI flag | Run observe + think but skip all DB writes — useful for testing without polluting logs |

---

## Summary Table

| Priority | Area | Total Items | Done | Remaining |
|----------|------|-------------|------|-----------|
| P0 | Security | 1 | 1 (code) | 1 (manual key rotation) |
| P1 | Correctness & Reliability | 4 | 4 | 0 |
| P2 | Tests | 4 | 0 | 4 |
| P3 | Dependencies & Tooling | 4 | 0 | 4 |
| P4 | README & Docs | 2 | 2 | 0 |
| P5 | Code Quality | 4 | 0 | 4 |
| P6 | Loop Closure (MLOps) | 6 | 5 | 1 (#20 few-shot examples) |
| P7 | Nice to Have | 4 | 0 | 4 |
| — | Code Documentation | 1 | 1 | 0 |
| **Total** | | **30** | **13** | **17 (+1 manual)** |
