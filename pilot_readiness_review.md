# Pilot-Readiness Review — Modelling Results Interpreter AI Agent

> Third independent review. Scope: (1) is the project ready to be shown to a data science
> team as an AI-agent showcase, and (2) cost efficiency, architecture, solution quality,
> and MLOps best practices.
>
> Date: 2026-06-09. All claims below were verified directly against the working tree
> (tests executed, git history scanned, pricing checked against current Anthropic rates)
> rather than inherited from the earlier reviews (now archived in `docs/old_reviews/`).

---

## Verdict

**Yes — this is ready to show to your team as a pilot/showcase**, with roughly half a day
of polish first (see §6, "Before the demo"). It is **not** ready to be handed over as a
production starting point, and you should say so explicitly in the demo — the honest
framing ("this is the pattern, proven end-to-end on a toy dataset, with named gaps") is
actually your strongest pitch.

What was verified in this review:

| Check | Result |
|---|---|
| Test suite | **147 tests, all pass** in ~1 s on a clean install |
| CI | `black` / `isort` / `flake8` / `mypy` / `pytest` on every push & PR — real gate |
| Setup path | `requirements.txt` is a clean 3-package runtime set; Makefile works; README accurate |
| Stale OpenAI/GPT references | **Gone** from `src/`, `docs/`, `README.md` (remain only in historical logs, which is fine) |
| `temperature=0` claim | Now actually passed on both LLM calls (`agent.py`, `session_store.py`) |
| Secrets in git history | **Clean.** All 112 commits scanned: no `sk-ant-` key anywhere; the `.env` that was once tracked contained only a placeholder. The P0 "rotate the key" worry is resolved — the repo is safe to show. |
| Structured logging (#40) | Still open — 130 `print()` calls, zero `logging` usage |
| Schema decoupling (#42) | Still open — 119 hardcoded metric-name occurrences |
| Drift-test fragility (#39), golden-output tests (#41), `--kpi-report` (#43) | Still open |
| Holdout labels | `data/holdout.db` does not exist — `scripts/evaluate.py` cannot produce accuracy numbers yet |

---

## 1. Showcase strengths — your talking points

These are the things worth putting on slides; they are genuinely above the bar for a
personal prototype and most are patterns your team can lift directly:

1. **LLM as decider + deterministic Python shadow, both logged.** The single best
   pattern in the repo. Every run writes the LLM verdict and the `rag.py` verdict
   side-by-side to `rag_audit.db`, with sliding-window agreement alerting. This is the
   canonical safety architecture for an LLM-judge system.
2. **Forced structured output** via Anthropic tool use with `tool_choice` pinned to one
   tool, Pydantic schema validation, and a retry loop on `ValidationError`.
3. **Three-tier logging with cost-aware retrieval** (deterministic tags → cheap LLM
   summaries → full traces). The tiering is explained in terms of query cost — exactly
   the kind of reasoning an MLOps audience appreciates.
4. **Per-session anonymisation + position shuffling.** Company names are replaced by
   random aliases before the prompt leaves Python and reversed after parsing; companies
   are presented in random order in every prompt section to kill position bias. The
   anonymisation mapping is stored alongside the trace for debugging. This is a strong
   confidentiality/de-biasing story for any corporate audience.
5. **Cost telemetry with a spend cap.** Per-call cost computed from real `usage` fields
   (including cache read/write tokens), accumulated per run, printed, persisted, and
   checked against `ANTHROPIC_SPEND_CAP_USD`.
6. **A complete human-in-the-loop learning surface**: `--review` captures analyst
   verdicts; recent overrides are injected back as a cached few-shot system block;
   `--refine-rules` runs a Sonnet-proposed, analyst-approved, git-logged rules amendment
   cycle **gated by a shadow backtest** against holdout labels. Governance-wise this is
   more mature than many production systems.
7. **Right-sized model selection.** Haiku 4.5 for the high-frequency structured verdict,
   Sonnet 4.6 only for the low-frequency rules-synthesis task, with the reasoning
   documented in `config.py`. This is textbook cost/capability matching.
8. **Engineering hygiene**: CI, pre-commit (current hook versions), 147 tests, central
   `config.py`, `--dry-run`, `.env`-driven scheduling, honest in-repo backlog and review
   history.

---

## 2. Cost-efficiency review

The cost *architecture* is right (telemetry, cap, caching layout, model tiering). The
cost *numbers* and two mechanisms need attention.

### 2.1 Pricing constants are stale — cost figures under-report by ~20% (fix before demo)

`config.py` (`COST_LAST_VERIFIED = "2025-03"`) vs current Anthropic pricing for
Haiku 4.5:

| Constant | In repo | Current | Delta |
|---|---|---|---|
| Input / MTok | $0.80 | **$1.00** | −20% |
| Output / MTok | $4.00 | **$5.00** | −20% |
| Cache read / MTok | $0.08 | **$0.10** (0.1× input) | −20% |
| Cache write / MTok | $1.00 | **$1.25** (1.25× input, 5-min TTL) | −20% |

Every cost figure the demo prints (`── Cost: $X ──`, `--usage`, `sessions.estimated_cost_usd`)
is ~20% low. Cost discipline is one of your showcase claims, so the numbers must be
right. One-line fix per constant, and bump `COST_LAST_VERIFIED`.

### 2.2 The prompt cache essentially never fires in the headline use case — be precise in the demo

Two compounding facts, the first of which the code already documents:

- Haiku 4.5's minimum cacheable prefix is **4,096 tokens**; `rules.md` is ~1,770 words
  (≈2,500 tokens), so the cache breakpoint silently does nothing until the few-shot
  block grows the prefix past the threshold.
- The default cache TTL is **5 minutes**. The production cadence is **one run per week**
  — so even above the threshold, scheduled runs will never read a warm cache. Caching
  only pays off inside the retry loop and during `--backfill-range` sweeps.

The README currently says the rules are "served from the system-prompt cache for
efficiency". For a one-call-per-week workload that's aspirational, and a sharp reviewer
will catch it. Either reword the claim ("cache layout is structured for backfills and
future multi-call sessions") or just present it accurately. The *layout* (stable rules
block first, volatile few-shot block after, so override rotation never invalidates the
rules key) is correct and worth showing regardless.

### 2.3 Backfills should use the Batches API (−50%)

`--backfill-range` and holdout backfills issue N sequential synchronous calls at full
price. These are exactly the non-latency-sensitive workload the **Message Batches API**
is for: identical requests, 50% discount on all tokens, results within hours. For the
toy dataset the absolute savings are cents, but as a showcase it's the difference between
"we track cost" and "we engineered for cost" — and at real-company scale (N models ×
52 weeks × backtests) it's material.

### 2.4 `strict: true` would eliminate a whole class of retries and defensive code

The recent commits (PR #38) added ~50 lines of defensive validators to `LLMDecision`
(coercing stringified-JSON tool inputs, merging mis-nested narratives) plus a shouty
tool description ("MUST be a JSON array … not a stringified JSON array"), because Haiku
occasionally returns malformed tool input — burning retries (up to `LLM_RETRIES = 5`,
each a full-price call).

The platform now solves this natively: add **`"strict": true`** to the tool definition
(strict tool use guarantees schema-valid tool parameters; supported on Haiku 4.5, and
the `LLMDecision` schema is simple enough to qualify). That should let you delete the
coercion validators, soften the tool description, and drop most retry spend. This is
both a cost fix and a much cleaner demo story than "we wrote validators to clean up the
model's JSON".

### 2.5 Minor

- The dated model pin `claude-haiku-4-5-20251001` is *good* practice (reproducibility);
  keep it, but pair it with the golden-output regression test (backlog #41) so a future
  bump is a measured change, not a silent one.
- `temperature=0` reduces variance but does not guarantee bit-identical outputs.
  The docstrings/README state determinism a bit too strongly — soften to "minimises
  run-to-run variance" before someone reruns a week live on stage and gets a different
  narrative sentence.

---

## 3. Architecture & solution review

### What is genuinely well-designed

- **Pure, side-effect-free observe phase** (`db_fetcher → stats → change → trend → rag`
  compose into `AgentState`) with all writes deferred to `act()`. Easy to test, easy to
  reason about — and the 147 tests exploit exactly this.
- **All computation done in Python; the LLM only judges.** Pre-computing metrics and
  asking the LLM to apply written rules to them is the right division of labour — it
  keeps the prompt small, the task verifiable, and the failure modes inspectable.
- **`client_narrative`** answers the hardest question ("why an LLM at all?"): translating
  a technical verdict into a plain-English client summary under hard negative constraints
  (no metric names, no jargon, no colour labels) is a real LLM-only job the deterministic
  engine cannot do. Lead with this in the demo.
- **The rules-governance loop** (evidence gathering → Sonnet proposal → interactive
  accept/edit/reject → shadow backtest gate → git-committed audit log) is the most
  enterprise-grade component in the repo.

### Known structural debts (acknowledged in BACKLOG, confirmed still open)

1. **Schema coupling** — 119 hardcoded occurrences of `wrmsle`/`wpse`/`toys_sold`/etc.
   across `rag.py`, `stats.py`, `change.py`, the prompt formatters, tag generation, and
   the holdout CLI. Fine for a showcase; blocks any reuse with real metric names. Frame
   it in the demo as "the observe layer is the part you'd rewrite per use case".
2. **`rules.md` ↔ `rag.py` drift protection is a tripwire, not a guarantee** —
   `test_rules_rag_drift.py` substring-matches f-strings like `f"≥ {_DATA_SHARE_HIGH}"`
   against the markdown. A rephrase or an ASCII `>=` breaks it; a stale duplicate
   literal elsewhere in the file falsely passes it. The durable fix is single-sourcing
   (generate the thresholds table in `rules.md` from the Python constants, or parse the
   markdown table properly).
3. **SQLite, per-write connections, five separate DB files, no cross-DB transaction.**
   Correctly deferred for a single-machine pilot; name it as the first thing that
   changes in production (Postgres + Alembic).
4. **No structured logging** — 130 `print()` calls, zero `logging` usage, session_id not
   threaded through log records. One day of work; the single highest-leverage remaining
   item for the "MLOps best practices" framing.

---

## 4. MLOps review

The loop is conceptually complete — rule book, deterministic implementation, LLM
applier, agreement monitoring, human feedback, few-shot learning, governed rule
evolution, evaluation harness, CI. Few prototypes get all eight boxes drawn, let alone
wired.

What separates "drawn" from "proven":

1. **The accuracy claim is still unmade.** `scripts/evaluate.py` (confusion matrix,
   per-colour P/R/F1, per-condition agreement) exists, but `holdout.db` has no labels,
   so the only quality number available today is LLM↔Python self-agreement — which
   measures instruction-following, not correctness. **Labelling even 20–30 periods via
   `scripts/label_holdout.py` is the single best investment before the demo**: it turns
   "we built an evaluation harness" into "here is the confusion matrix".
2. **The few-shot loop's efficacy is unmeasured.** Overrides flow into the prompt, but
   nothing checks whether the agent subsequently errs less on similar cases. Honest
   demo line: "the mechanism is wired; measuring its lift is pilot-scope work".
3. **Model bumps are silent behaviour changes** until backlog #41 (golden-output
   regression fixtures) is done.
4. **The KPI is a column, not a report.** `review_duration_seconds` is captured but
   nothing surfaces it (`--kpi-report` unbuilt). For a leadership audience, one number
   ("analyst review time: baseline ~30 min → target <10 min") beats every architecture
   diagram; get at least a manual query of it ready.
5. **Synthetic-only validation.** `simulation.db` is seeded Gaussians — no schema drift,
   missing values, or distribution shift have ever hit this system. Say so unprompted;
   it pre-empts the question and signals maturity.

---

## 5. One meta-point about showing the repo itself

The two earlier strict reviews contain lines like *"do not point colleagues at this
repo"* (written before the gaps they describe were closed). **Resolved:** they have been
moved to `docs/old_reviews/` as an archived audit trail. If asked about them in the demo,
present them as the improvement loop ("two strict reviews, ten gaps, eight closed —
here's the audit trail"), which is a genuinely strong engineering-culture story.

---

## 6. Punch lists

### Before the demo (≈half a day + labelling time)

1. Update the four pricing constants in `config.py` to current rates ($1.00 / $5.00 /
   $0.10 / $1.25 per MTok) and bump `COST_LAST_VERIFIED`.
2. Reword the README/docstring claims on prompt caching (weekly cadence ⇒ no cross-run
   hits) and on determinism (`temperature=0` ≠ guaranteed identical output).
3. Populate `holdout.db` for 20–30 periods (`scripts/label_holdout.py`) and run
   `scripts/evaluate.py` so you can show a real confusion matrix.
4. ~~Decide the fate of the old review files.~~ ✅ Done — archived in `docs/old_reviews/`.
5. Run one full end-to-end demo rehearsal from a clean clone (`make init` → run →
   `--review` → `--leaderboard`).

### Pilot-scope (before anyone reuses this on real data) — ~2–3 weeks

1. `strict: true` on the tool definition; delete the JSON-coercion validators and
   reduce `LLM_RETRIES`.
2. Structured logging (`logging` + session_id in records) replacing the 130 `print`s.
3. Golden-output regression fixtures gating model bumps (#41).
4. Single-source the `rules.md` ↔ `rag.py` thresholds (#39).
5. `--kpi-report` surfacing `review_duration_seconds` (#43).
6. Batches API for `--backfill-range` and holdout backfills.
7. Schema decoupling of the observe layer (#42) — required for reuse with real metrics.
8. Postgres + migrations once more than one machine/user is involved.

---

## Bottom line

The two prior reviews tracked this repo from "competent but embarrassing-in-demo
prototype" to "credible pilot candidate". This review confirms the trajectory held:
the test suite is real and green, CI enforces it, the setup path works, the git history
is clean of secrets, and the previously fatal doc/code drift is gone. The remaining
defects are either cosmetic-but-visible (stale pricing, over-claimed caching) or
honestly-labelled pilot-scope work (logging, schema decoupling, measured accuracy).

Show it. Lead with the LLM-decider/deterministic-shadow pattern, the governance loop,
and the `client_narrative` answer to "why an LLM". Close with the named gaps and the
2–3-week pilot plan — the candour is what will make the showcase credible.
