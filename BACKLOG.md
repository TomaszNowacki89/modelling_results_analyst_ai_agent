# Backlog — Prioritized

## P0 — Security (do before anything else)
1. ~~Remove `.env` from git tracking, rotate the API key (it's in git history), add `.env` to `.gitignore`, create `.env.example` with placeholder values.~~ ✅ **Done** — `.env` untracked, `.gitignore` updated, `.env.example` added. **Note: rotate the API key manually if a real key was ever committed.**

---

## P1 — Correctness & reliability
2. ~~Add `None`-guard on `completion.choices[0].message.parsed` in `agent.py` — the LLM can return a refusal and crash the agent.~~ ✅ **Done**
3. ~~Add retry/backoff around the OpenAI call (transient failures, rate limits).~~ ✅ **Done** — `max_retries=3` on the OpenAI client (SDK handles exponential backoff).
4. ~~Add a `KeyError` guard in `compute_rag()` — if `changes_by_company` or `trend_by_company` is missing a company the agent crashes silently.~~ ✅ **Done** — raises a descriptive `KeyError` with the missing source name.
5. ~~Fix `Leaderboard.total_sessions` semantics — it currently counts `rag_audit` rows (company-period pairs), not sessions; L4 uses distinct `prod_period` — pick one definition and apply it consistently.~~ ✅ **Done** — now counts distinct `prod_period` values throughout.

---

## P2 — Tests
6. ~~Unit tests for `rag.py` — cover all colour paths: 0/1/2/3/4 conditions not met, green override, special_yellow vs red (most critical logic in the project).~~ ✅ **Done** — `TestAssignColor` in `test_rag.py` covers all 8 colour-matrix paths including C3 green-override and the special_yellow vs red branch.
7. ~~Unit tests for `_offset_period()` in `db_fetcher.py` — year-boundary wrapping is subtle and currently untested.~~ ✅ **Done** — `test_offset_period.py`; 14 tests covering within-year, forward/backward year boundaries, 53-week years, and large multi-week offsets.
8. ~~Unit tests for `compute_rag()` end-to-end with fixture `StatisticalAssessment` / `PeriodChangeAssessment` objects.~~ ✅ **Done** — `TestComputeRag` in `test_rag.py`; 6 integration tests with real Pydantic fixture objects.
9. ~~Unit tests for `_build_colour_distribution()` and `_build_agreement()` in `leaderboard.py`.~~ ✅ **Done** — `tests/test_leaderboard.py`; 19 tests covering `_rate`, `_build_colour_distribution` (empty, mixed, canonical order, unknown colour), and `_build_agreement` (LLM/Python and human agreement, overrides, None-when-no-reviews).

---

## P3 — Dependencies & tooling
10. ~~Rewrite `requirements.txt` as a hand-curated minimal set: `openai`, `pydantic`, `python-dotenv` (runtime) + `black`, `isort`, `flake8`, `mypy`, `pytest` (dev). Split into `requirements.txt` / `requirements-dev.txt`.~~ ✅ **Done** — already split into `requirements.txt` (runtime) and `requirements-dev.txt` (dev tools).
11. ~~Fix UTF-16 encoding of `requirements.txt` — it will break `pip install -r` on most systems.~~ ✅ **Done** — file is already ASCII; no action required.
12. ~~Add GitHub Actions CI workflow: lint (`black --check`, `isort --check`, `flake8`) + `pytest` on every PR.~~ ✅ **Done** — `.github/workflows/ci.yml`; runs on every push and PR.
13. ~~Standardise env var name from `OPEN_AI_API_KEY` → `OPENAI_API_KEY` (the SDK's own default).~~ ✅ **Done** — no legacy references found; already using `ANTHROPIC_API_KEY`.

---

## P4 — README & docs
14. ~~Rewrite `README.md` — architecture diagram, setup steps (`make init` + `.env`), how to run the agent, `--review` and `--leaderboard` flags, explanation of the RAG logic and leaderboard levels.~~ ✅ **Done**
15. ~~Update `README.md` to use the new repo name (`modelling_results_interpreter_ai_agent`).~~ ✅ **Done** — also added `docs/architecture.md` and `docs/modules.md`.

---

## P5 — Code quality
16. ~~Wrap all SQLite connections in context managers (`with sqlite3.connect(...) as conn:`) to prevent leaks on exceptions.~~ ✅ **Done** — all bare `conn = sqlite3.connect(...)` + `conn.close()` patterns replaced with `with sqlite3.connect(...) as conn:` across `session_store.py`, `human_feedback.py`, `leaderboard.py`, `rag_audit.py`, `db_fetcher.py`, `stats.py`, `holdout.py`.
17. ~~Move `_ensure_table()` call out of `log_human_review()` hot path — call it once at module import or first use.~~ ✅ **Done** — `_ensure_table()` called once at module-level in `human_feedback.py`; removed from `log_human_review()` and `fetch_recent_overrides()`.
18. ~~Extract model name, stat weeks, and temperature into a single `config.py` or top-level constants file — currently split across `agent.py` and `session_store.py`.~~ ✅ **Done** — `src/config.py` created with `MODEL`, `SUMMARY_MODEL`, `STAT_WEEKS`, `LLM_RETRIES`, `LLM_TEMPERATURE`, `COST_*` constants; both `agent.py` and `session_store.py` now import from `config`.
19. ~~Resolve the circular import workaround in `rag.py` (late `from data.change import CompanyChange`) — restructure into a shared `models.py` if needed.~~ ✅ **Done** — `CompanyChange` moved to the top-level import in `rag.py`; the deferred import and string-annotation workaround removed; `_condition3` now uses a proper type annotation.

---

## P6 — Loop closure (core MLOps capability)
20. ~~Feed human overrides back into the agent as few-shot examples in the system prompt — the most direct way to make the "learns over time" goal real.~~ ✅ **Done** — `fetch_recent_overrides(n=5)` called in `__init__`; `_build_few_shot_block()` formats them as a structured correction block; injected as a third `cache_control: ephemeral` system block in `think()` so the prompt cache is unaffected by override updates.
21. ~~Add runtime agreement-rate alerting: if LLM/Python agreement drops below a configurable threshold across the last N runs, log a warning or flag the session.~~ ✅ **Done** — `src/data/rag_audit.py` `check_agreement_alert()` function; configurable via `AGREEMENT_ALERT_THRESHOLD` and `AGREEMENT_ALERT_WINDOW` in `.env`; called automatically after each `act()`.
22. ~~Add a scheduler entry point (e.g. a `run_scheduled.py` or cron example) so the agent can be triggered weekly rather than only from the CLI.~~ ✅ **Done** — `scripts/run_scheduled.py` (importable wrapper), `scripts/cron_example.sh` (annotated cron template); integrates with `RUN_MODE`/`RUN_PERIOD` from `.env`.
23. ~~**Prompt caching for `rules.md`**~~ ✅ **Done** — `rules.md` moved from user message into the system prompt as a second `cache_control: ephemeral` text block; `_build_prompt()` is now metrics-only; `system` parameter in `messages.create` is a list of content blocks. Structural groundwork: caching activates when the stable prefix exceeds Haiku's 4,096-token minimum (crossed once item #20 few-shot examples are added).
24. ~~**Rules refinement cycle with HITL sign-off and audit log**~~ ✅ **Done** — `src/agent/refine_rules.py`; `--refine-rules` CLI flag in `main.py`; queries `human_reviews` + `rag_audit` + `tags.db`; calls `claude-sonnet-4-6` to propose amendments; interactive analyst approval; appends structured entries to `docs/rules_refinement_log.md`.
25. ~~**Per-session token usage and cost tracking**~~ ✅ **Done** — `log_token_usage()` in `SessionStore` persists one row per `think()` call to a `token_usage` table in `traces.db`; `fetch_token_usage_report()` aggregates totals and recent rows; `--usage` CLI flag prints the full report; cost printed at end of every run as `── Cost: $0.0014 USD ──`; migrations handle existing `traces.db` files.
26. ~~**`.env`-driven production config with CLI override**~~ ✅ **Done** — `.env.example` extended with `RUN_MODE`, `RUN_PERIOD`, `BACKFILL_START`, `BACKFILL_END`, `REVIEWER_ID`; `main.py` reads env vars before `argparse` via `python-dotenv`; CLI flags always take precedence; `prompt_human_review()` accepts `reviewer_id` to skip interactive prompt.

27. ~~**Period analysis notebook**~~ ✅ **Done** — `research/period_analysis.ipynb`; three sections: (1) RAG conditions heatmap (plotly express `px.imshow` with discrete 6-colour scale), (2) metric time-series with UK market trend overlay (`px.line` with `facet_row`, year-gap fixed by converting YYWW to real dates), (3) market-following heatmap showing C2 verdict across all periods and companies.

28. ~~**Per-session company anonymisation layer**~~ ✅ **Done** — `src/agent/anonymise.py` provides `build_anon_mapping()`, `anonymise()`, `deanonymise()`; mapping built in `observe()` and stored in `AgentState.anon_mapping`; `think()` anonymises the prompt string then deanonymises the LLM response via a JSON round-trip before any DB write; forward mapping stored as JSON in `llm_calls.anon_mapping` column for debugging; all audit DBs see real company names only.

---

## P7 — Nice to have
29. ~~Add `mypy` type-checking to pre-commit and CI (types are mostly present already — would catch issues with `None`/`Optional` quickly).~~ ✅ **Done** — mypy hook added to `.pre-commit-config.yaml`; mypy step added to `.github/workflows/ci.yml`; flags: `--ignore-missing-imports --no-strict-optional`.
30. ~~Upgrade `.pre-commit-config.yaml` hooks from `v3.2.0` (2021) to current versions.~~ ✅ **Done** — upgraded to `v5.0.0`; added `black`, `isort` (--profile black), and `flake8` hooks.
31. ~~Add a `--period` CLI flag to `main.py` to allow backfilling a specific YYWW period instead of always using current week.~~ ✅ **Done** — already implemented.
32. ~~Add a `--dry-run` flag that runs observe + think but skips DB writes — useful for testing without polluting logs.~~ ✅ **Done** — `--dry-run` added to `main.py`; `ModellingAgent(dry_run=True)` skips all `SessionStore` calls, `log_rag_run`, `finalize`, and `check_agreement_alert`.

---

## P8 — Evaluation, Observability & Pilot Readiness

33. ~~**Evaluation harness (`scripts/evaluate.py`)**~~ ✅ **Done** — reads `data/holdout.db` analyst labels, re-runs the Python RAG engine per period, prints confusion matrix + per-colour precision/recall/F1 + C1–C4 condition agreement. Answers "what is the agent's accuracy?" once holdout labels are populated via `scripts/label_holdout.py`.
34. ~~**Shadow backtest gate for `--refine-rules`**~~ ✅ **Done** — before accepted amendments are written to `rules.md`, the Python RAG engine is scored against holdout labels; analyst must see the accuracy report (overall %, per-colour counts, C1–C4 condition breakdown) and explicitly confirm (`y/n`). Three new functions in `refine_rules.py`: `_score_holdout`, `_shadow_backtest`, `_print_backtest_and_confirm`. Degrades gracefully when `holdout.db` or `simulation.db` are absent.
35. ~~**Extended test coverage: `stats.py`, `change.py`, `trend.py`**~~ ✅ **Done** — 76 new tests across three files (28 + 27 + 21); total 147. Covers `_classify_range`, `_classify_direction`, `_assess`, all 7 `ChangeCategory` values, boundary conditions at ±15/±30/±50 %, `compute_period_change`, `_pct_change`, `_verdict`, `compute_market_trend`. Boundary cases use integer-friendly floats to avoid IEEE 754 representation errors.
36. ~~**Add `mypy` to `requirements-dev.txt`**~~ ✅ **Done** — `mypy` was in `ci.yml` but missing from `requirements-dev.txt`; CI was silently failing at the mypy step on every run because the command was not found in the clean CI environment.
37. ~~**Centralise `REFINE_MODEL` / `REFINE_WINDOW` in `config.py`**~~ ✅ **Done** — `config.py` is now the single source of truth for all model IDs, pricing rates, and tuning parameters. Added `REFINE_MODEL = "claude-sonnet-4-6"`, `REFINE_WINDOW = 26`, and `COST_LAST_VERIFIED = "2025-03"` so pricing constants have an auditable timestamp rather than a free-text reminder comment. `refine_rules.py` now reads both constants from `config`.
38. ~~**Fix double-connect in `main.py`**~~ ✅ **Done** — two back-to-back `sqlite3.connect(AUDIT_DB)` calls in `_run_single` merged into a single connection running both queries.
39. **Strengthen `rules.md` ↔ `rag.py` drift tests** — current `test_rules_rag_drift.py` does substring matching (`f"≥ {_DATA_SHARE_HIGH}" in rules_md`); a Unicode character swap or prose rephrase silently breaks or falsely passes the test. Fix: parse `rules.md` as structured Markdown to extract threshold values, or generate one from the other.
40. **Structured logging** — replace ~127 `print()` calls in `src/` with the stdlib `logging` module; thread `session_id` through `LogRecord.extra`. Turns every future incident from "grep terminal output" into "filter by session_id in a log aggregator." Estimated: one day.
41. **Golden-output regression test for model bumps** — a handful of fixture periods with expected verdicts that re-run `compute_rag` on fixed inputs and assert colour equivalence. Without this, bumping `claude-haiku-4-5-20251001` to the next version is silent behaviour change.
42. **Schema decoupling** — move hardcoded metric names (`wrmsle`, `wpse`, `wpse_total`, `input_data_share`, `toys_sold`) into a YAML config or Pydantic schema descriptor read at startup. Currently 140+ occurrences across `rag.py`, `stats.py`, `change.py`, the prompt formatter, and the holdout CLI. Required before reuse at any other company with different metric names.
43. **KPI report (`--kpi-report` flag)** — surface `sessions.review_duration_seconds` as a weekly baseline-vs-current report. The column is populated on every `--review` run; there is no command or dashboard that reads it. Target: print median analyst review time per period, runs reviewed, override rate.
