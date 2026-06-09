# Re-review — Modelling Results Interpreter AI Agent

> Second independent technical review from the perspective of an experienced MLE / MLOps / AI systems engineer.
> Scope: business case, architecture, concept. Strict and objective.
> Compare against `review.md` (the prior review) to see what has and hasn't moved.

Date of this review: 2026-05-26
Branch reviewed: `claude/repository-review-assessment-5zvXJ` (HEAD `f15acd5`)
Production Python: 5,781 LOC across `src/`. Test code: 3 files, ~55 cases, exclusively against `rag.py` and `_offset_period`.

---

## 0. Progress scorecard — what actually closed since the last review

The previous review listed ten "bare-minimum gaps" before this could be proposed at work. Status:

| # | Gap | Status | Quality of the fix |
|---|---|---|---|
| 1 | requirements / Makefile / docs / `temperature=0` basics | ✅ Closed | Solid. UTF-8 requirements, tabs fixed, both LLM calls now pass `temperature=0`. |
| 2 | Add tests for `rag.py`, `_offset_period`, leaderboard, `compute_rag` | 🟡 Partial | 147 tests now (PRs #33/#34). `stats.py`, `change.py`, `trend.py` fully covered. Still untested: `session_store.py`, `rag_audit.py`, `human_feedback.py`, `refine_rules.py`, `agent.py` integration. Coverage ~30% of `src/`. |
| 3 | Real evaluation harness with a labelled holdout set | ✅ Closed | `scripts/evaluate.py` built (PR #33): reads `holdout.db`, re-runs Python RAG per period, prints confusion matrix + per-colour P/R/F1 + C1–C4 condition agreement. **Next step: populate `holdout.db` via `scripts/label_holdout.py` to get real accuracy numbers.** |
| 4 | Solve `rules.md` ↔ `rag.py` drift | 🟡 Partial | `tests/test_rules_rag_drift.py` is a smart addition, but the implementation is a **string match** on rules.md (`f"≥ {_DATA_SHARE_HIGH}" in rules_md`). A unicode-character change, a rephrase, or moving the threshold into a paragraph instead of a table cell would silently break the safety net. The deeper fix (generate `rag.py` from `rules.md`, or generate `rules.md` from constants) is still not done. |
| 5 | Replace SQLite | ⏸ Deferred | Defensible for current scope. The deferral note is honest. |
| 6 | Cost + token telemetry | ✅ Closed | Per-call cost computed from `usage`, accumulated on `state.run_cost_usd`, persisted to `sessions.estimated_cost_usd`. Pricing constants and all model IDs now centralised in `config.py` with a `COST_LAST_VERIFIED` date (PR #34). `ANTHROPIC_SPEND_CAP_USD` in `.env` triggers a warning. |
| 7 | Shadow / A-B mode for rule and prompt changes | ✅ Closed | Shadow backtest gate added to `--refine-rules` (PR #34). Before `rules.md` is written: Python RAG is scored against `holdout.db` labels; analyst sees overall accuracy %, per-colour counts, and C1–C4 condition agreement, then must explicitly confirm (`y/n`). Degrades gracefully when holdout/simulation DBs are absent. |
| 8 | Few-shot human-override feedback | ✅ Closed | Well-designed. `fetch_recent_overrides(n=5)` + `_build_few_shot_block()` injects a `cache_control: ephemeral` system block *after* the rules block so the rules cache key is unaffected by override updates. The "agent learns over time" narrative now has substance. One caveat: nothing measures whether it improves the LLM verdict — see §3.2 below. |
| 9 | Decouple the schema | ❌ Open | Still 140+ references to `wrmsle` / `wpse` / `wpse_total` / `input_data_share` / `toys_sold` across `src/`. Hardcoded metric names in `rag.py`, `stats.py`, `change.py`, `session_store._generate_tags`, the prompt formatter, and the holdout label CLI. Reusing this at work requires a rewrite of the observe layer. |
| 10 | Single business KPI defined and instrumented | 🟡 Partial | KPI defined (analyst review time per weekly run, target <10 min vs baseline ~30 min). `sessions.review_duration_seconds` is populated. But: (a) it's only captured on `--review` runs (manual; analysts won't review every run); (b) no baseline measurement script exists; (c) there is no report or dashboard that surfaces the KPI value — it sits in a SQLite column. The KPI is **defined**, not yet **measured**. |

**Net: of 10 explicit gaps, 6 fully closed, 2 partially closed, 1 fairly deferred, 1 open.** The three deepest gaps from the prior review — evaluation harness, shadow/A-B mode, config centralisation — are now closed. Schema decoupling and KPI reporting remain the primary open items.

---

## 1. Concept — does the idea still make sense?

**Yes, and the concept is now sharper than it was.**

The single most important conceptual improvement is the new `client_narrative` field on `LLMDecision` (`agent.py:150`). The prior review asked the awkward question — *"Why an LLM if Python rules already work?"* — and the prior repo had no answer. The new `client_narrative` is a genuine, measurable, non-trivial LLM job that the deterministic engine cannot perform:

> *"a 3-5 sentence plain-English summary written for an external client with no modelling background. Must avoid all technical terms (metric names, sigma bands, condition numbers, RAG colour labels)."*

That is real natural-language generation under hard constraints. You can defend it at work. The colour verdict on its own is still mostly redundant with `rag.py`, but the LLM-as-translator-for-clients is a clean, defensible value proposition.

The few-shot loop closes the conceptual story further: the agent now has both (a) **a written rule book** (`rules.md`), (b) **a deterministic implementation** (`rag.py`), (c) **a learning surface** (recent analyst overrides as few-shot examples), and (d) **a governance cycle** (`--refine-rules` with HITL sign-off). Conceptually that is a complete MLOps loop for an LLM judge.

**Conceptual weaknesses that remain:**

- **The "drift detection" rationalisation for the LLM is still circular.** `rules.md` is the source of truth; `rag.py` is hand-coded to that source; the LLM is asked to apply that source. When LLM and Python disagree, it tells you either (i) the LLM is misreading the rules, or (ii) the rule text is ambiguous. It does **not** tell you whether the rule is right. Without an independent ground truth (the holdout set, once an evaluation harness exists), "drift" remains drift relative to your own deterministic re-implementation of the same rules.
- **The few-shot loop has no feedback on its own efficacy.** You ship overrides into the prompt, but nothing measures whether the agent then makes fewer mistakes on similar future periods. That's the difference between *building* a learning loop and *proving* one.
- **The governance cycle (`--refine-rules`) is interactive but unverified.** Sonnet proposes amendments, an analyst approves them, `rules.md` is rewritten — and that is it. There is no test that the new rules still produce the same verdicts on historical periods, no scoring of the new rules against the holdout, no rollback path. A confident analyst can permanently shift the rule book in one session with zero quantitative check.

---

## 2. Architecture — strict reading

### 2.1 What is genuinely well-designed

- **Pure observe phase, side-effect-free until `act()`.** `db_fetcher → stats → change → trend → rag` are five pure functions that compose into `AgentState`. Easy to test, easy to mock.
- **Structured output via Anthropic tool-use + Pydantic schema + retry-on-`ValidationError`.** This is the right mechanism for forcing JSON conformance from an LLM.
- **Three-tier logging hierarchy is honest about cost.** Tags are deterministic (no LLM call); summaries cost one cheap Haiku call; traces store the full prompt for replay. This is the kind of design choice you'd want to see at a real company.
- **Prompt-caching layout is correct in principle.** Rules in a `cache_control: ephemeral` block, few-shot block *after* the rules block so the rules cache key stays stable. The comment on `agent.py:391–408` shows the author understands the 4,096-token activation threshold and that caching is structural groundwork until the prefix grows. That is mature thinking.
- **The `--refine-rules` cycle with mandatory HITL sign-off and a git-committed audit log (`docs/rules_refinement_log.md`)** is the kind of governance pattern that survives a compliance review. Most prototypes never get to this layer.
- **YYWW arithmetic via `date(year, 12, 28).isocalendar().week`** is correct ISO-8601 handling. The tests (`test_offset_period.py`) cover 53-week years explicitly. This is a small thing, but it's the kind of detail that distinguishes a careful engineer from a fast one.
- **Drift-detection tests between `rules.md` and `rag.py` / `change.py`.** Conceptually right: encode the rule of "these two must agree" as a test. Implementation is fragile (see §2.3.4) but the instinct is correct.

### 2.2 What is structurally sound but unfinished

- **Cost telemetry exists but is not yet observability.** You print the cost, you store the cost, you can compare two runs by querying SQLite. That is not what an SRE means by observability. There is no `logging` module use anywhere in `src/` (94 raw `print` calls); no log levels, no correlation IDs threaded through stdlib logs, no Prometheus, no OpenTelemetry. The leaderboard is the only retrospection surface and it is offline batch.
- **The KPI is defined but not measured.** `sessions.review_duration_seconds` is a column waiting for data. No baseline computation, no dashboard, no time series. The repository says "target <10 min", but you cannot point at a number today.
- **Holdout labelling is built; evaluation is not.** `data/holdout.db` will hold ground-truth labels with all four condition flags per period, but nothing reads it back to produce a confusion matrix, per-colour precision/recall, or a model-vs-Python-vs-holdout comparison. Until you can produce that table, the agent's accuracy is undefined.

### 2.3 Real architectural defects that remain

#### 2.3.1 ~~Still no CI/CD, still no enforcement~~ ✅ Fixed

`.github/workflows/ci.yml` runs `black --check`, `isort --check`, `flake8`, `mypy`, and `pytest` on every push and PR. Pre-commit hooks upgraded to v5.0.0. `mypy` was missing from `requirements-dev.txt` (CI was failing on every run) — fixed in PR #33. All 147 tests now run on every PR.

#### 2.3.2 Test coverage is concentrated and shallow for a 5,781-line codebase

~~55 tests~~ 147 tests now. `stats.py`, `change.py`, `trend.py` fully covered (PRs #33/#34). Still untested:
- `session_store.py` — three databases, tag generation, LLM summary call
- `rag_audit.py` — agreement alerting, the *primary quality signal*
- `human_feedback.py` — review storage, override extraction
- `refine_rules.py` — Sonnet prompt construction, evidence gathering, file patching
- `agent.py` — no integration test, no mocked-Anthropic round-trip

The most safety-critical single function (`rag.compute_rag`) is well-tested. The data pipeline functions are now well-tested. Session/agent-layer integration tests remain open (Backlog #40–41).

#### 2.3.3 Pricing constants are hardcoded with a comment promising "verify current rates"

```python
_COST_INPUT_PER_MTOK      = 0.80
_COST_OUTPUT_PER_MTOK     = 4.00
_COST_CACHE_READ_PER_MTOK = 0.08
```

~~These are in `agent.py:64–66` with a free-text reminder comment. There is no central `config.py`.~~ **Fixed (PR #34).** All pricing constants and model IDs are now in `src/config.py`. Added `COST_LAST_VERIFIED = "2025-03"` so the date is auditable in code. `REFINE_MODEL` and `REFINE_WINDOW` (previously hardcoded in `refine_rules.py`) also moved to `config.py`.

#### 2.3.4 The drift-detection tests are fragile

`test_rules_rag_drift.py` literally substring-matches `f"≥ {_DATA_SHARE_HIGH}"` against `rules.md`. The test passes today because the rules table cell happens to read `≥ 0.75` with a specific Unicode `≥` character. If a contributor:
- rephrases the rule into prose ("when input_data_share is at or above 0.75 …"),
- uses ASCII `>=` instead of Unicode `≥`,
- moves the threshold into a different section,

the test breaks even though the rule and the code are still in sync, **or** the test passes even when the constant changed but a stale literal `0.75` remains elsewhere in `rules.md`. A more robust design: parse `rules.md` once via a small extractor (it's structured Markdown), or — better — make one the source and generate the other. Today the test is a tripwire, not a guarantee.

#### 2.3.5 No A/B / shadow mode for rule or prompt changes (Gap #7 unmoved)

This is the same finding as the prior review, repeated because it remains the design's most important production hole. `--refine-rules` proposes an amendment; the analyst accepts; `rules.md` is overwritten; the next agent run uses the new text. There is no:
- automatic re-evaluation of the new `rules.md` against the holdout set,
- backfill scoring of the previous 26 periods under the new rules,
- comparison report showing what would have changed,
- rollback path beyond `git revert`.

An LLM-judge system that updates its own rule book without scoring the change is not a production system. It is a self-modifying script.

#### 2.3.6 No model versioning / golden-output regression test

`_MODEL = "claude-haiku-4-5-20251001"`. When you bump it to the next Haiku, there is no test that verifies the new model produces equivalent verdicts on a fixed input set. Combined with no A/B mode and no holdout-driven evaluation harness, a model bump is *silent behaviour change*.

#### 2.3.7 SQLite, per-write connections, three-DB transactional non-consistency

Unchanged since the last review: `sqlite3.connect` + `conn.close()` per write in `log_step`, `log_trace`, `log_llm_call`, `log_rag_run`, `log_human_review`. Three databases (`session.db`, `traces.db`, `tags.db` plus `rag_audit.db` and now `holdout.db`) with independent commits per `act()`. A crash mid-`finalize()` leaves them inconsistent. No migration tool. No retention policy. Defensible only for a single-machine pilot.

#### 2.3.8 Schema coupling is unchanged

140+ occurrences of hardcoded metric names. Any new model output requires touching `rag.py`, `stats.py`, `change.py`, the prompt formatter, the tag generator, the holdout CLI. The observe layer is not a generic interpreter — it's a `wrmsle/wpse` interpreter.

#### 2.3.9 Stale references — small but still present

The previous review flagged this as an embarrassing-in-demo problem. Most of it is fixed, but:
- `agent.py:11` docstring still says **"LLM (GPT-4o-mini)"** in the architecture summary
- `agent.py:56` comment: *"claude-haiku-4-5: fast and cost-efficient, equivalent tier to gpt-4o-mini"* — fine as historical context, but reads like a paste-over
- `session_store.py:408,424` docstring example still shows `model="gpt-4o-mini"`
- `progress_log.md` repeatedly references "OpenAI" — this one is acceptable as historical record but should at least carry a note

These are now nits rather than headline defects, but they are exactly the kind of thing a reviewer at your company will spot.

#### 2.3.10 Circular-import workaround unchanged

`rag.py:377` still has `from data.change import CompanyChange as CompanyChangeType  # noqa: E402` at the bottom of the file. Backlog #19 has been open since the first review. Small thing but it indicates the data-model layout hasn't been refactored.

#### 2.3.11 ~~`main.py` double-connect smell unchanged~~ ✅ Fixed

`_run_single` now opens a single `sqlite3.connect(AUDIT_DB)` connection and runs both queries within it (PR #34).

---

## 3. Business standpoint — strict re-read

### 3.1 Stronger pitch than it was

You now have a defensible story for three of the four hard questions a CTO will ask:

| Question | Last review | This review |
|---|---|---|
| *"Why an LLM if Python rules already work?"* | Unanswered. | **`client_narrative` field** — plain-English summaries for non-technical clients are a real LLM-only job. Defensible. |
| *"What is the failure cost?"* | Unmeasured. | Still unmeasured — no false-positive RED or false-negative GREEN numbers exist. **Holdout set has labels in design but no harness uses them.** |
| *"What's your governance story?"* | Partial. | **Solid.** `rules.md` + `rag.py` drift tests + `--refine-rules` with HITL sign-off + audit log. This is enterprise-grade in conception. |
| *"How does the agent improve over time?"* | "We will add it." | **Few-shot block is wired.** Honest design, properly cached. The mechanism is real; its impact is unmeasured. |

If you walk into a leadership meeting with the architecture diagram and these four answers, you are in a much better position than you were at the time of the first review. The slide deck is more honest now.

### 3.2 The argument you still cannot make

> *"The agent is X % more accurate than the analyst baseline."*

Until the evaluation harness reads `holdout.db` and produces a confusion matrix, every claim about agent quality reduces to *LLM/Python self-agreement rate*, which measures only "can the LLM follow instructions" and not "are the instructions correct." The KPI surface (`review_duration_seconds`) exists but is unmeasured. The cost surface is per-run but lacks any throughput-per-dollar comparison to a human analyst. **You can defend the design; you cannot yet defend the outcome.**

### 3.3 The two business risks I would name explicitly to leadership

1. **Silent rule-book drift.** Today an analyst can re-write `rules.md` through `--refine-rules` and the new rules go live immediately, evaluated against no historical data. The deepest MLOps risk in any rule-driven LLM judge is that the rules themselves degrade quietly — and nothing in this repo defends against that.
2. **Synthetic-only validation.** `simulation.db` is `random.seed(42)` with two Gaussian peaks. No schema drift, no label noise, no distribution shift, no missing values, no adversarial inputs. You have proven that the agent runs end-to-end on a toy. You have not proven that it survives real production data.

These are not theoretical — they are exactly the things that bite LLM-judge systems in week 3 of a pilot.

---

## 4. The remaining gap list — current state

Items 1–3 and 6 from the prior list are now closed. Items 4, 5, 7–10 remain open.

| # | Item | Status |
|---|---|---|
| 1 | Add CI | ✅ Closed (PR #32) |
| 2 | Build the evaluation harness | ✅ Closed (PR #33) — `scripts/evaluate.py` |
| 3 | Build A/B / shadow mode for rules changes | ✅ Closed (PR #34) — shadow backtest gate |
| 4 | Strengthen rules ↔ rag.py drift tests | ❌ Open — substring-match tripwire (Backlog #39) |
| 5 | Extend tests to session/agent layer | ❌ Open — 147 tests but session_store/agent untested (Backlog #41) |
| 6 | Centralise constants in `config.py` | ✅ Closed (PR #34) — all model IDs + pricing in `config.py` |
| 7 | Add structured logging | ❌ Open — ~127 `print()` calls remain (Backlog #40) |
| 8 | Golden-output regression test for model bumps | ❌ Open — model bump is still silent (Backlog #41) |
| 9 | Decouple the schema | ❌ Open — 140+ hardcoded metric names (Backlog #42) |
| 10 | Promote the KPI from "column" to "report" | ❌ Open — `--kpi-report` flag not built (Backlog #43) |

**Pilot-blocking:** items 4 (holdout labelling required before evaluate.py produces numbers — human task) and 9 (schema coupling blocks reuse with real metric names).  
**Pitch-strengthening but not blocking:** items 7, 8, 10.  
**Already deferred:** replacing SQLite with Postgres — remains correctly deferred at the current scope.

---

## 5. Bottom line

**Direction of travel: strongly positive.** Since the second review, the three deepest gaps — CI enforcement, evaluation harness, and shadow/A-B mode for rule changes — have all been closed (PRs #32–#34). The codebase now has 147 tests, a working accuracy measurement pipeline (pending holdout labels), a gate that requires the analyst to see accuracy metrics before committing rule changes, and all configuration centralised in one file.

**What changed the picture most:** the shadow backtest gate is the single fix that moves `--refine-rules` from "self-modifying script" to "governed MLOps workflow." Combined with the evaluation harness, the system now has the measurement surfaces it needs to make quantitative claims about quality.

**What remains:** schema decoupling (blocks reuse with real metric names at your company), structured logging (turns print output into queryable telemetry), golden-output regression tests for model bumps, and a KPI report flag to surface `review_duration_seconds`. None of these blocks the pilot pitch; all of them matter before a production rollout.

If the prior review's headline message was *"CI, evaluation harness, and shadow/A-B mode — those three are roughly 3–4 weeks of work"*, the updated message is:

> *"Those three are done. The system is now a credible pilot candidate. The remaining work — schema decoupling, structured logging, golden-output tests, KPI dashboard — is roughly 2–3 weeks and belongs in the pilot scope, not the pre-pitch scope."*

The first review estimated 8–12 weeks to ship. After the current state, remaining serious work is roughly 2–3 weeks for one engineer.
