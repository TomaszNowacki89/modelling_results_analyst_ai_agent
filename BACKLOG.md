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
6. Unit tests for `rag.py` — cover all colour paths: 0/1/2/3/4 conditions not met, green override, special_yellow vs red (most critical logic in the project).
7. Unit tests for `_offset_period()` in `db_fetcher.py` — year-boundary wrapping is subtle and currently untested.
8. Unit tests for `compute_rag()` end-to-end with fixture `StatisticalAssessment` / `PeriodChangeAssessment` objects.
9. Unit tests for `_build_colour_distribution()` and `_build_agreement()` in `leaderboard.py`.

---

## P3 — Dependencies & tooling
10. Rewrite `requirements.txt` as a hand-curated minimal set: `openai`, `pydantic`, `python-dotenv` (runtime) + `black`, `isort`, `flake8`, `mypy`, `pytest` (dev). Split into `requirements.txt` / `requirements-dev.txt`.
11. Fix UTF-16 encoding of `requirements.txt` — it will break `pip install -r` on most systems.
12. Add GitHub Actions CI workflow: lint (`black --check`, `isort --check`, `flake8`) + `pytest` on every PR.
13. Standardise env var name from `OPEN_AI_API_KEY` → `OPENAI_API_KEY` (the SDK's own default).

---

## P4 — README & docs
14. ~~Rewrite `README.md` — architecture diagram, setup steps (`make init` + `.env`), how to run the agent, `--review` and `--leaderboard` flags, explanation of the RAG logic and leaderboard levels.~~ ✅ **Done**
15. ~~Update `README.md` to use the new repo name (`modelling_results_interpreter_ai_agent`).~~ ✅ **Done** — also added `docs/architecture.md` and `docs/modules.md`.

---

## P5 — Code quality
16. Wrap all SQLite connections in context managers (`with sqlite3.connect(...) as conn:`) to prevent leaks on exceptions.
17. Move `_ensure_table()` call out of `log_human_review()` hot path — call it once at module import or first use.
18. Extract model name, stat weeks, and temperature into a single `config.py` or top-level constants file — currently split across `agent.py` and `session_store.py`.
19. Resolve the circular import workaround in `rag.py` (late `from data.change import CompanyChange`) — restructure into a shared `models.py` if needed.

---

## P6 — Loop closure (core MLOps capability)
20. Feed human overrides back into the agent as few-shot examples in the system prompt — the most direct way to make the "learns over time" goal real.
21. Add runtime agreement-rate alerting: if LLM/Python agreement drops below a configurable threshold across the last N runs, log a warning or flag the session.
22. Add a scheduler entry point (e.g. a `run_scheduled.py` or cron example) so the agent can be triggered weekly rather than only from the CLI.
23. **Prompt caching for `rules.md`** — move `rules.md` out of the user message and into the system prompt as a second `cache_control: ephemeral` text block; `_build_prompt()` becomes metrics-only. Cleaner separation (rules = model instructions, metrics = per-run data) and positions the stable prefix for server-side caching. Note: Haiku 4.5 requires a 4,096-token minimum to activate caching; the current stable prefix (~2,600 tokens) falls short, so the `cache_control` marker is structural groundwork — it will activate silently once item #20 (few-shot examples, ~450 tokens) pushes the prefix over the threshold. Immediate benefit today: backfill mode and the 3-retry loop. Verify activation via `usage.cache_read_input_tokens` in `traces.db`.
24. **Rules refinement cycle with HITL sign-off and audit log** — add a `--refine-rules` CLI command that closes the rules governance loop. When triggered (manually or after a configurable number of periods), the command: (1) queries `human_reviews` for overrides and free-text reasoning, `rag_audit` for systematic LLM/Python disagreements, and `tags.db` for condition failure patterns over the review window; (2) calls a Sonnet-class model (reasoning task, not classification — Haiku is insufficient here) to analyse the patterns and propose specific, cited amendments to `rules.md`; (3) presents each proposed change interactively in the CLI for the analyst to accept, reject, or edit; (4) on acceptance, applies the change to `rules.md` and appends a structured entry to `docs/rules_refinement_log.md` recording: what changed (before/after text), why (the data patterns and override count that motivated it), when (ISO date + YYWW range reviewed), and who approved (reviewer ID). The log file is committed to git alongside `rules.md` so the full governance trail is version-controlled. Refinement cycle length (N periods) is left as a configurable constant — decision deferred; candidates are 13 periods (one quarter) or 26 periods (half-year).
25. **Per-session token usage and cost tracking** — after each `think()` call, read `response.usage` (fields: `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`) and persist one row per session to a `token_usage` table in `traces.db`. Compute `estimated_cost_usd` from model-specific price constants defined in `config.py` (item #18) — three separate per-token rates for input, cache write, and cache read, since they are priced differently. Print a one-line cost summary at the end of every run (`── Cost: 1,240 in / 312 out / $0.0014 ──`). Add a `--usage` CLI flag that queries `token_usage` and reports aggregate stats: total spend, average cost per session, and a token trend across recent periods. Synergises with #23 (prompt caching): `cache_read_input_tokens` going non-zero is the observable signal that the Haiku 4,096-token caching threshold has been crossed, turning the cost summary into a live cache-effectiveness monitor.
26. **`.env`-driven production config with CLI override** — extend `.env` (and `.env.example`) with run parameters so a scheduled BAU run needs no CLI flags: `RUN_MODE` (bau | backfill | leaderboard | review), `RUN_PERIOD` (YYWW or blank for auto-detect), `BACKFILL_START` / `BACKFILL_END`, and `REVIEWER_ID` (eliminates the interactive initials prompt). Load these in `main.py` via `python-dotenv` before `argparse`; CLI flags take precedence when supplied, making the tool equally convenient for ad-hoc developer use and scheduled production runs. Consolidates with item #18 (`config.py`) — both are the same config-centralisation problem. Prerequisite for item #22 (scheduler), which becomes a one-liner once `.env` carries the run parameters.

27. **Period analysis notebook** (`research/period_analysis.ipynb`) — a self-contained Jupyter notebook for post-run analysis of a single production period. Two visualisation sections: (1) **RAG conditions heatmap** — reads `rag_audit.db` for the selected period, parses `llm_conditions` and `python_conditions` JSON fields, and renders a single heatmap with companies as rows and ten columns (`C1_llm | C2_llm | C3_llm | C4_llm | LLM_verdict | C1_python | C2_python | C3_python | C4_python | Python_verdict`); cells are colour-coded green (condition met / green verdict), yellow / amber (yellow or special_yellow), red (not met / red verdict), white (no data). (2) **Metric time-series** — reads `modelling_results` from `simulation.db` for all periods up to and including the selected period, and renders five subplots (one per metric: `toys_sold`, `wrmsle`, `input_data_share`, `wpse`, `wpse_total`) with all companies overlaid as separate lines on each subplot so trends and divergences are immediately visible. Period is set in a single parameter cell at the top (`PERIOD = 2620`) so the analyst only has to change one value to refresh the whole notebook. Follows the existing `research/` notebook convention (SQL queries in `research/queries/`). Dependencies: `pandas`, `plotly` — use `plotly.express` for the line subplots (`px.line` with `facet_col`) and `plotly.graph_objects` for the heatmap (`go.Heatmap` with a discrete `colorscale`); interactive hover tooltips are a free benefit over static charts. Implementation notes: (a) `llm_conditions` / `python_conditions` are JSON strings — apply `json.loads()` then `pd.json_normalize()` before pivoting into the heatmap matrix; (b) if a period was run multiple times, `rag_audit.db` will have duplicate rows per company — take the latest row per company (`ORDER BY id DESC` then deduplicate on `company`) to avoid a confusing heatmap; (c) map verdict/condition values to a discrete integer scale for `go.Heatmap` — e.g. `{not_met: 0, met: 1, green: 2, yellow: 3, special_yellow: 4, red: 5}` — and define a matching `colorscale` with the corresponding RAG colours.

28. **Per-session company anonymisation layer** — introduce a thin anonymisation step between `observe()` and `_build_prompt()` so the LLM never sees real company names. On each session, generate a random bijective mapping from real company names to two-word nicknames (`"BlueFox"`, `"AmberHawk"`, etc. — random adjective + animal drawn from a fixed wordlist) and simultaneously randomise the order in which companies appear in the prompt, eliminating both name-based and position-based bias. The mapping is held in Python memory only and is never passed to the LLM. `_build_prompt()` receives the already-substituted state; the LLM reasons about nicknames throughout. In `act()`, the reverse mapping is applied to the LLM's structured output before any DB write, so `rag_audit.db`, `tags.db`, `human_reviews`, and the leaderboard all record real company names. Store the forward mapping as a JSON column in `traces.db` alongside the anonymised prompt — not for the LLM, but to allow full reconstruction during debugging without a re-run. The anonymisation boundary is strictly the LLM prompt and response; nothing else in the pipeline changes.

---

## P7 — Nice to have
29. Add `mypy` type-checking to pre-commit and CI (types are mostly present already — would catch issues with `None`/`Optional` quickly).
30. Upgrade `.pre-commit-config.yaml` hooks from `v3.2.0` (2021) to current versions.
31. Add a `--period` CLI flag to `main.py` to allow backfilling a specific YYWW period instead of always using current week.
32. Add a `--dry-run` flag that runs observe + think but skips DB writes — useful for testing without polluting logs.
