# Agentic Design Patterns & The Pitch

> **Source file 3 of 3.** Distils the reusable patterns out of the code and gives you
> the persuasion material: why this approach wins, the objections you'll hear and how
> to answer them, and a concrete low-risk pilot plan. Pair with files 1 and 2.
>
> **Audience:** data scientists and MLEs first, MLOps engineers later. The
> objection-handling below is written for that audience — it engages the *sharp*
> technical critiques a peer reviewer raises, not the naive "AI is scary" version.

---

## Part A — The seven reusable agentic patterns

These are the transferable ideas. None of them are specific to toy sales; every one is
copyable into another modelling/analytics workflow.

### Pattern 1 — LLM decides, deterministic code audits

The language model is the decision-maker (it reads the rules like an analyst would),
but a **pure-Python engine runs the same rules deterministically as a silent
cross-check**. Every run logs both verdicts and whether they agreed.

- *Why it matters:* you get the flexibility and nuance of an LLM **and** a hard,
  testable baseline. Disagreement is not a bug — it's your highest-value signal.

### Pattern 2 — Structured output as a hard contract

The LLM is forced (via tool-use with a Pydantic-derived schema) to return validated
structured data, with a retry loop on validation failure and defensive parsing for
known LLM misformats.

- *Why it matters:* no fragile free-text parsing. The rest of the system consumes typed
  objects, not prose.

### Pattern 3 — Layered, cost-aware memory

Three tiers — deterministic **tags** (near-zero cost) → LLM **summaries** (cheap) →
full **traces** (expensive). Retrieval walks from cheapest to most expensive.

- *Why it matters:* full auditability without paying full-trace query cost every time.

### Pattern 4 — Human-in-the-loop that feeds back

Analysts can confirm or override any verdict. Overrides are stored **and** the most
recent ones are injected into the next run's prompt as few-shot calibration examples.

- *Why it matters:* human judgement is captured, measured, and actually improves future
  behaviour — not just logged and forgotten.

### Pattern 5 — Continuous evaluation against ground truth

A holdout set of analyst-labelled verdicts plus an evaluation harness producing
accuracy, confusion matrix, and per-colour precision/recall/F1.

- *Why it matters:* you can quote a real accuracy number and detect regressions — the
  difference between "we think it's good" and "we measured it."

### Pattern 6 — Governed self-improvement

A periodic cycle reads disagreements + overrides + tag patterns, uses a stronger model
(Sonnet) to propose rule edits, and requires **human sign-off**, logging every change
with rationale to a git-tracked file.

- *Why it matters:* the rules don't rot, but no change is ever silent or unaccountable.

### Pattern 7 — Privacy & bias guardrails at the boundary

Company names are anonymised and company order randomised **before the prompt leaves
the process**; real names are restored only after parsing. Per-run cost tracking and a
spend cap keep economics visible.

- *Why it matters:* addresses privacy, model bias, and budget — the three questions
  every stakeholder asks — structurally, not as an afterthought.

---

## Part B — Why agentic beats the two obvious alternatives

| | Pure script (rules only) | Pure chatbot (LLM only) | **This agentic loop** |
|---|---|---|---|
| Handles nuance / ambiguity | ✗ brittle | ✓ | ✓ |
| Deterministic & testable | ✓ | ✗ | ✓ (as a cross-check) |
| Auditable history | partial | ✗ | ✓ (three tiers) |
| Measured accuracy | n/a | ✗ | ✓ (eval harness) |
| Human oversight built in | ✗ | ✗ | ✓ (HITL + feedback) |
| Improves over time | ✗ (manual edits) | ✗ | ✓ (governed refinement) |
| Cost controlled | ✓ | ✗ | ✓ (tracking + cap + cache) |

The point: **you don't choose between deterministic code and an LLM — you compose them
so each covers the other's weakness.**

---

## Part C — Sharp objections from a technical audience, answered honestly

Your audience is data scientists and MLEs. They will not say "AI is scary" — they'll
find the actual weak points. Address these head-on; conceding the real limitation and
showing the mitigation is more convincing than overclaiming.

**"`temperature=0` is not determinism. You can't call this reproducible."**
Correct, and the code says so explicitly (`config.LLM_TEMPERATURE` comment, `think()`
docstring). `temperature=0` only *minimises* run-to-run variance — sampling, tokeniser,
and server-side factors can still vary wording, and occasionally the colour. That's
precisely *why* the deterministic Python engine exists as the reproducible anchor, and
why the LLM/Python agreement rate is monitored. We don't claim the LLM is
deterministic; we claim the *loop* is auditable and its variance is measured.

**"The Python engine re-implements the same `rules.md` the LLM reads. Agreement is
circular — of course they mostly agree."**
This is the sharpest critique and it's partly fair. Agreement rate is **not** a measure
of correctness — it's a measure of *whether the LLM faithfully applies the written
rules*. Its value is in the **disagreements**: a divergence means either the rule text
is ambiguous (the LLM read it differently than the Python author did) or the LLM is
reasoning beyond the literal text. Both are actionable. **Correctness** is measured
separately, by the holdout evaluation against analyst ground-truth labels — which is
*not* circular because the labels are independent of both engines.

**"Then why not just ship the deterministic Python engine and drop the LLM entirely?"**
Fair question, and for the current narrow rules the Python engine alone would do most of
the job. The LLM earns its place on three fronts: (1) it produces the analyst and
plain-English **client narratives** that the deterministic engine can't; (2) it
generalises to nuance and rule interactions that are painful to encode exhaustively;
(3) it makes the disagreement signal possible in the first place. If your use case has
fully crisp rules and no narrative need, the honest answer is "you may not need the
LLM" — and this architecture still helps, because the Python engine + eval harness +
logging are the reusable core.

**"How do you avoid eval leakage / train-test contamination?"**
The holdout set (`data/holdout.db`, periods 2023–2024) is disjoint from the operational
window (2025–2026) and is analyst-labelled independently. Nothing from the holdout feeds
the prompt or the rules. The few-shot calibration block draws only from *operational*
human overrides, never from holdout labels. Caveat to state openly: it's a **synthetic**
dataset here, so the accuracy numbers demonstrate the *harness*, not real-world skill —
on a real pilot you'd re-label real periods.

**"What's the schema-failure rate on the structured output, and what happens on
failure?"**
Forced tool-use with a Pydantic-derived `input_schema` makes malformed output rare, but
it does happen — the code carries defensive validators for known failure modes (whole
payload returned as a stringified dict; `verdicts` returned as a JSON string) and a
retry loop (`LLM_RETRIES = 5`). If all retries fail it raises rather than silently
guessing. Worth surfacing this honestly: these validators exist *because* real LLM
misformats were observed and fixed (see the git history around `field_validator` /
stringified-JSON handling).

**"Two companies and a toy dataset — does this scale to N series / real volume?"**
The per-run work is O(companies) with tiny constants; the anonymiser supports 572 unique
aliases; the cost model and three-tier logging are volume-independent by design. What
*doesn't* auto-scale is the rules themselves and the human-review capacity — which is
exactly what the leaderboard and refinement cycle are there to manage.

**"How do you actually detect drift, statistically?"**
`check_agreement_alert()` uses a **sliding window** (default last 10 rows ≈ 5 periods)
rather than an all-time rate, because a single bad period barely moves a cumulative
average and would mask a real trend. It's a simple threshold alert (default 70%), not a
CUSUM/statistical-process-control chart — a deliberate v1 choice, and an obvious
extension point to raise with MLOps.

**"Cost at real frequency?"**
Per-run cost is computed from actual token usage (input/output/cache-read/cache-write
priced separately in `config.py`), printed every run, capped by
`ANTHROPIC_SPEND_CAP_USD`, and logged for the `--usage` report. Cheap Haiku does per-run
classification; expensive Sonnet is reserved for the occasional rules-refinement pass.
The prompt is laid out cache-ready (stable rules block separated from per-run metrics),
though note the honest caveat in the code: the cache only activates above Haiku's
~4,096-token prefix threshold and within its ~5-min TTL, so it pays off on backfills and
retry loops, not on a single weekly run.

**"Explainability / audit for a regulated setting?"**
Every run stores full prompt, full response, both verdicts, condition-by-condition
booleans with reasons, and a plain-English narrative across three tiers. Rules are
human-readable Markdown; every rule change is logged with before/after, rationale, date
range, and approver in a git-tracked file.

**"This is a demo; it won't survive production."**
It already ships with a flagless scheduled entry point, `.env`-driven config, a cron
template with log rotation and failure alerting, a dry-run mode, a pytest suite,
pre-commit + CI, and a four-level MLOps leaderboard for monitoring.

---

## Part C2 — Extra angles for the MLOps audience (the later session)

When you show this to MLOps engineers, lead with the operational surface rather than the
modelling logic:

- **Monitoring:** the four-level leaderboard is your dashboard spec — colour
  distribution, LLM/Python agreement, per-condition failure rates, human-validation
  coverage. Easy to wire into Grafana/whatever you use.
- **Drift signal:** agreement-rate sliding-window alert is the hook for real alerting
  (PagerDuty/Slack). Discuss upgrading the threshold alert to SPC/CUSUM.
- **Cost governance:** per-run cost tracking + spend cap + `--usage` report → a natural
  FinOps integration point.
- **Reproducibility & lineage:** three-tier logging (tags → summaries → traces) gives
  full run lineage; the anonymisation mapping is stored so a trace can be reconstructed.
- **Config as data:** everything drivable from `.env`; `config.py` is the single source
  of truth for model IDs, pricing, thresholds — no magic constants scattered around.
- **Deployment:** stateless per-run process, SQLite for the demo (swap for Postgres/
  warehouse in prod), cron/`run_scheduled.py` entry point, dry-run for safe CI smoke
  tests.
- **The obvious gaps to name yourself (credibility):** SQLite → concurrent-write limits
  at scale; no retry/back-off queue for the scheduler beyond the SDK's HTTP retries; no
  automated re-labelling pipeline for the holdout; threshold alert is not yet SPC. Naming
  these before they do builds trust.

---

## Part D — A concrete, low-risk pilot proposal

Pitch a **shadow-mode pilot** — highest learning, lowest risk:

1. **Weeks 1–2 — Shadow run.** Point the agent at one existing modelling workflow. It
   runs alongside the current manual process and writes to its own logs. **No decision
   it makes is actioned.**
2. **Weeks 3–4 — Measure.** Compare agent verdicts to what analysts actually decided.
   Use the evaluation harness / leaderboard to quantify agreement and spot where they
   differ and why.
3. **Weeks 5–6 — Human-in-the-loop.** Analysts start reviewing/overriding verdicts in
   the tool. Overrides feed back as calibration; run the rules-refinement cycle once.
4. **Decision gate.** Review measured accuracy, agreement trend, and analyst confidence.
   Only then decide whether to let it auto-accept the clear-green cases and escalate the
   rest.

Why this de-risks it:
- Nothing is automated until it has been **measured** against real decisions.
- Analysts stay in control the whole time and see their input change the system.
- Every claim in the go/no-go meeting is backed by a number from the harness, not a
  vibe.

**Suggested success metrics:** LLM/Python agreement rate, agent-vs-analyst agreement on
shadow runs, holdout accuracy per colour, analyst time saved on clear-green weeks,
number of genuine issues caught that manual review might have missed.

---

## Part E — Slide-ready soundbites

- "The model proposes, deterministic code audits, humans oversee, evaluation measures,
  and the rules improve. That's the whole design."
- "We don't trust the LLM. We trust the loop around it."
- "Disagreement between the AI and the rules isn't a failure — it's the most useful
  alert in the system."
- "Every decision ships with its own audit trail and a plain-English explanation."
- "It's cheaper per run than the coffee the analyst drinks while reviewing it — and we
  track every cent."
- "Start in shadow mode. Automate nothing until we've measured it."

---

## Part F — Suggested presentation arc (for NotebookLM)

1. **The weekly problem** — the manual, slow, inconsistent review it replaces.
2. **The idea** — observe → think → act, with a deterministic auditor beside the LLM.
3. **One run, visualised** — walk the pipeline (use the diagram in file 2, §16).
4. **The seven patterns** — the transferable engineering (Part A).
5. **Trust & governance** — cross-check, HITL, evaluation, self-improvement, guardrails.
6. **Objections answered** (Part C).
7. **The ask** — the shadow-mode pilot (Part D) with success metrics.
8. **Close** — the soundbites (Part E).
