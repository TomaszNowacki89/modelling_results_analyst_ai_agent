# Agentic Design Patterns & The Pitch

> **Source file 3 of 3.** Distils the reusable patterns out of the code and gives you
> the persuasion material: why this approach wins, the objections you'll hear and how
> to answer them, and a concrete low-risk pilot plan. Pair with files 1 and 2.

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

## Part C — Objections you will hear, and the answer

**"LLMs hallucinate / aren't reliable enough for decisions."**
Here the LLM never acts alone. Every verdict is cross-checked against deterministic
code, agreement is tracked, drift raises an alert, and humans can override. Reliability
is a property of the *loop*, not of the model.

**"We can't explain a black-box decision to auditors/regulators."**
Every run stores the full prompt, response, both verdicts, condition-by-condition
reasoning, and a plain-English narrative. The rules live in a human-readable Markdown
file, and every rule change is logged with rationale and approver.

**"It'll be too expensive at scale."**
Per-run cost is tracked and printed; there's a configurable spend cap; the cheap Haiku
model does per-run work while the expensive Sonnet model is reserved for occasional
rule review; and the prompt is laid out to be cache-friendly for high-frequency runs.

**"How do we know it's actually accurate?"**
There's a ground-truth holdout set and an evaluation harness that reports accuracy,
a confusion matrix, and precision/recall/F1 per colour — the same rigour you'd apply to
any ML model.

**"Our rules change constantly; this will go stale."**
The self-improvement cycle exists precisely for that: it surfaces where the rules no
longer match analyst judgement and proposes edits for human approval.

**"Data privacy / sending our data to a model vendor."**
Company identities are anonymised before anything leaves the process. The pattern
generalises to masking any sensitive field.

**"This is a demo; it won't survive production."**
It already ships with a scheduled flagless entry point, `.env`-driven config, a cron
template with log rotation and failure alerting, a dry-run mode, a test suite, CI, and
an MLOps leaderboard for monitoring.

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
