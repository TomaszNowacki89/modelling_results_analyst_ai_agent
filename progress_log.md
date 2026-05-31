# Progress Log — Modelling Results Interpreter AI Agent

> Last updated: 2026-05-31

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

### Phase 8 — Backlog Sweep: Tests, Tooling, Code Quality, Nice-to-Have *(PR #31)*

**PR #31 — Backlog low-hanging fruits: Tier 1 + Tier 2** *(Backlog #6–13, #16–19, #25, #26, #29, #30)*
- **P2 Tests (#6–9)**: `tests/test_rag.py` — 31 tests covering all 8 colour-matrix paths, green-override, special_yellow vs red, `compute_rag` integration. `tests/test_offset_period.py` — 15 tests for year-boundary wrapping incl. 53-week years. `tests/test_leaderboard.py` — 19 tests for `_rate`, `_build_colour_distribution`, `_build_agreement`.
- **P3 Tooling (#10–13)**: `requirements.txt` split into minimal runtime set; `requirements-dev.txt` added (`black`, `isort`, `flake8`, `mypy`, `pytest`); UTF-8 encoding confirmed; `OPEN_AI_API_KEY` → `ANTHROPIC_API_KEY` throughout.
- **P3 CI (#12)**: `.github/workflows/ci.yml` — black, isort, flake8, mypy, pytest on every push and PR. `.pre-commit-config.yaml` upgraded from v3.2.0 → v5.0.0 with black, isort, flake8 hooks (#29, #30).
- **P5 Code quality (#16–19)**: All SQLite connections wrapped in `with sqlite3.connect(...) as conn:`. `_ensure_table()` moved out of hot path. Constants extracted to `src/config.py` (`MODEL`, `SUMMARY_MODEL`, `STAT_WEEKS`, `LLM_RETRIES`, `LLM_TEMPERATURE`, `COST_*`). Circular import in `rag.py` resolved — `CompanyChange` moved to top-level import.
- **P7 Nice-to-have (#25, #26)**: `--period` and `--dry-run` flags confirmed already present.

**PR #32 — Tier 3 backlog items** *(Backlog #20, #25/token, #28, #29)*
- **#20 — Few-shot human-override feedback**: `fetch_recent_overrides(n=5)` + `_build_few_shot_block()` injects a `cache_control: ephemeral` third system block after the rules block; prompt cache unaffected by override rotation.
- **#25 — Token usage tracking**: `log_token_usage()` in `SessionStore` persists per-call token counts to `token_usage` table in `traces.db`; `fetch_token_usage_report()` aggregates totals; `--usage` CLI flag prints the full report.
- **#28 — Company anonymisation**: `src/agent/anonymise.py` — `build_anon_mapping()`, `anonymise()`, `deanonymise()`; mapping built in `observe()` and stored in `AgentState.anon_mapping`; LLM sees anonymised names; audit DBs see real names.
- **mypy (#29)**: mypy hook confirmed in pre-commit and CI.

---

### Phase 9 — Pilot Readiness: Evaluation Harness, Shadow Backtest, Extended Tests *(PRs #33, #34)*

**PR #33 — Evaluation harness + extended test coverage** *(Backlog #33, #35, #36)*
- **#33 — Evaluation harness**: `scripts/evaluate.py` reads `data/holdout.db`, re-runs the Python RAG engine per period, prints confusion matrix + per-colour precision/recall/F1 + C1–C4 condition agreement. Handles empty holdout DB gracefully.
- **#35 — Extended tests**: `tests/test_stats.py` (28 tests), `tests/test_change.py` (27 tests), `tests/test_trend.py` (21 tests). Total: 147 tests. Boundary cases use integer-friendly floats to avoid IEEE 754 representation errors. CI fix: `mypy` added to `requirements-dev.txt` (#36) — was missing, causing every CI run to fail at the mypy step.

**PR #34 — Shadow backtest gate + config cleanup** *(Backlog #34, #37, #38)*
- **#34 — Shadow backtest gate**: Three new functions in `src/agent/refine_rules.py` — `_score_holdout`, `_shadow_backtest`, `_print_backtest_and_confirm`. Before `rules.md` is written: analyst sees overall Python-vs-analyst accuracy %, per-colour counts, C1–C4 condition agreement, then must confirm `y/n`. Degrades gracefully when `holdout.db` or `simulation.db` absent.
- **#37 — Config centralisation**: `REFINE_MODEL = "claude-sonnet-4-6"` and `REFINE_WINDOW = 26` moved from `refine_rules.py` to `config.py`. Added `COST_LAST_VERIFIED = "2025-03"` for auditable pricing timestamps. `config.py` is now the single source of truth for all model IDs, pricing rates, and tuning parameters.
- **#38 — Double-connect fix**: Two back-to-back `sqlite3.connect(AUDIT_DB)` calls in `main.py._run_single` merged into a single connection.

---

## Open Backlog (as of 2026-05-31)

| # | Item | Area |
|---|------|------|
| 39 | Strengthen `rules.md` ↔ `rag.py` drift tests — parse Markdown instead of substring-match | Tests |
| 40 | Structured logging — replace ~127 `print()` calls with `logging` module + session_id threading | Observability |
| 41 | Golden-output regression test for model bumps — fixture periods + expected verdicts | Tests |
| 42 | Schema decoupling — metric names (`wrmsle`, `wpse`, etc.) into YAML/config | Architecture |
| 43 | KPI report (`--kpi-report` flag) — surface `review_duration_seconds` as a weekly report | MLOps |
| — | Populate `holdout.db` via `scripts/label_holdout.py` | Human task |
| — | Rotate Anthropic API key if a real key was ever committed to git history | Security (manual) |
| ⏸ | Replace SQLite with Postgres | Deferred — correct for single-machine pilot |

---

## Summary Table

| Priority | Area | Total Items | Done | Remaining |
|----------|------|-------------|------|-----------|
| P0 | Security | 1 | 1 (code) | 1 (manual key rotation) |
| P1 | Correctness & Reliability | 4 | 4 | 0 |
| P2 | Tests (rag, offset, leaderboard) | 4 | 4 | 0 |
| P3 | Dependencies & Tooling | 4 | 4 | 0 |
| P4 | README & Docs | 2 | 2 | 0 |
| P5 | Code Quality | 4 | 4 | 0 |
| P6 | Loop Closure (MLOps) | 6 | 6 | 0 |
| P7 | Nice to Have | 4 | 4 | 0 |
| P8 | Evaluation & Observability | 6 | 6 | 0 |
| P8 | Open backlog | 5 | 0 | 5 |
| — | Code Documentation | 1 | 1 | 0 |
| **Total** | | **41** | **36** | **5 (+2 manual/deferred)** |
