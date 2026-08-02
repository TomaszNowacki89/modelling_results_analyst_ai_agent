# Skills Layer — Design & Usage Documentation

This document describes the skills layer introduced in Phase 1 of the
[skills & MCP development plan](development_plan_skills_mcp.md). It covers the
concepts, the contract every skill implements, how to run skills from the CLI,
how to write a new skill, and how the layer will plug into the agent loop in
Phase 2.

---

## 1. What a "skill" is

A **skill** is a discrete, well-defined analysis capability with a typed
input schema and a uniform result envelope — e.g. *"fetch the 12-week history
of wrmsle for one company and characterise the drift"*. Skills exist so the
agent can perform **targeted investigations** beyond the fixed weekly metric
bundle, without folding every possible analysis into the core
observe → think → act loop.

Three rules define the layer (decisions D1–D5 in the development plan):

1. **Skills are deterministic Python only** (decision D1). A skill fetches,
   computes, and formats. It never calls the LLM — the LLM is always the
   *caller*. Consequence: every skill is unit-testable exactly like the
   observe-phase modules (`stats.py`, `change.py`), with no API key needed.
2. **The core loop never imports individual skills.** `agent.py` (in Phase 2)
   and `main.py` import only `skills.get_registry()`. Adding a skill requires
   zero changes to the loop.
3. **Read-only by default.** Every Phase 1 skill is read-only. A future
   write-capable skill (e.g. Telegram delivery, Phase 4) must set
   `read_only = False` and be explicitly allowlisted in
   `config.SKILL_ALLOW_WRITE` before the runner will execute it.

## 2. Package layout

```
src/skills/
├── __init__.py        Public API: Skill, SkillContext, SkillResult,
│                      AnonView, get_registry, register_skill
├── base.py            The contract (see §3)
├── registry.py        Registration decorator + discovery + lookup facade
└── native/            Built-in skills, one module each
    ├── metric_history.py       (reference implementation)
    ├── period_comparison.py
    └── condition_drilldown.py
```

**Layering rule:** `skills/` may import the pure, deterministic modules —
`data.*` and `agent.rag` (the deterministic RAG engine, which itself only
depends on `data.*`) — but never `agent.agent` or anything that talks to the
LLM. The dependency direction for the loop is `agent → skills`, one-way.

## 3. The contract (`skills/base.py`)

### 3.1 `Skill` — the abstract base class

Every skill subclasses `Skill[ItsArgsSchema]` — the base class is generic
over the argument schema, so each subclass can type `run()` with its own
concrete schema without violating override compatibility (mypy's `[override]`
check) — and declares four class attributes plus one method:

| Member | Type | Purpose |
|---|---|---|
| `name` | `str` | Unique snake_case identifier. Registry key **and** the Anthropic tool name in Phase 2 (must match `[a-zA-Z0-9_-]+`). |
| `description` | `str` | Written **for the LLM**: what the skill answers, when to call it, when *not* to. Becomes the tool description the model reads. |
| `input_schema` | `type[BaseModel]` | Pydantic model for the arguments. Validation on the way in; `model_json_schema()` produces the Anthropic `input_schema` on the way out — the same idiom as `submit_rag_decision` in `agent.py`. |
| `read_only` | `bool` (default `True`) | Safety gate. `False` requires allowlisting via `config.SKILL_ALLOW_WRITE`. |
| `run(args, ctx)` | method | The implementation. Receives **already-validated** args and a read-only context; returns a `SkillResult`. |

The base class also provides:

- `to_anthropic_tool()` — renders the skill as a Messages-API tool dict
  (`{name, description, input_schema}`). No per-skill glue needed in Phase 2.
- `validate_args(raw)` — validates a raw dict into a typed schema instance.
  Kept as a method so cross-cutting argument handling (Phase 2 alias
  translation) wraps *around* one call site.
- `fail(summary, error)` — one-liner for structured failures.

### 3.2 `SkillContext` — what a skill may read

A frozen (immutable) dataclass injected by the caller:

| Field | Meaning |
|---|---|
| `prod_period` | YYWW under review, or `None` → fetchers derive "current week − 1" from the clock (same default as `observe()`). |
| `db_path` | Simulation DB path. Parameterised so tests can inject a fixture DB. |
| `anon` | The session's `AnonView` (see §3.4). Identity view by default. |
| `state` | Reserved for Phase 2: the live `AgentState`, so skills can reuse metrics `observe()` already computed. Typed `Any` to keep the skills → agent direction closed. |

Skills never construct their own context — dependency injection is what makes
them testable and what gives the Phase 2 runner a single control point.

### 3.3 `SkillResult` — the uniform envelope

| Field | Maps to | Content |
|---|---|---|
| `skill` | — | Name of the producing skill (self-identifying). |
| `ok` | — | `False` = structured, recoverable failure (missing period, unknown company). Skills return failures; they don't raise for expected data problems. |
| `summary` | tags.db / `step_log` (tier 1–2) | One loggable line: what happened. |
| `content` | LLM conversation (Phase 2) | The full formatted answer. Plain aligned text, following the `_fmt_stats` prompt convention — no Markdown tables. |
| `data` | traces.db (tier 3) | JSON-serialisable structured payload for audit and debugging. |
| `error` | — | Human/LLM-readable explanation when `ok=False`. |

The three payload fields deliberately mirror the project's three logging
tiers, so the Phase 2 runner can persist any skill call mechanically without
knowing what the skill does.

### 3.4 `AnonView` — anonymisation at the skill boundary

The databases store **real** company names; the LLM (Phase 2) sees only
**aliases**. `AnonView` is the two-way translation shim:

- `to_real(name)` — applied to incoming skill *arguments* (the LLM passes
  `"AmberFalcon"`; the DB query needs `"Babyfun"`).
- `to_alias(name)` — applied to names embedded in outgoing *content* (the
  Phase 2 runner additionally runs the full `anonymise()` pass over
  `SkillResult.content` as a backstop — plan §4.1).

With no mapping loaded (Phase 1 CLI, tests) both methods are identity
functions, so skill code calls them unconditionally and behaves correctly in
every mode. Convention inside a skill:

- **arguments** → `to_real()` before querying;
- **`content`** (prompt-visible) → `to_alias()` on names;
- **`summary` / `data`** (logs and traces) → real names, matching the
  convention that all audit databases record real names.

## 4. The registry (`skills/registry.py`)

```python
from skills import get_registry

registry = get_registry()        # discovery runs once per process
skill = registry.get("metric_history")
tools = registry.as_anthropic_tools()   # Phase 2: the tools=[...] list
```

- **Registration** — decorating a `Skill` subclass with `@register_skill`
  validates the contract at import time (fail-fast: not-a-Skill, missing
  attributes, duplicate names all raise immediately) and stores one shared
  stateless instance.
- **Discovery** — `get_registry()` imports every module in `skills/native/`
  (sorted order, once per process). Importing executes the decorators.
  Dropping a new module into `native/` is the entire installation procedure.
- **Determinism** — `names()`, `all()` and `as_anthropic_tools()` iterate in
  sorted-name order. This is deliberate: tool definitions become part of the
  prompt prefix in Phase 2, and stable ordering keeps the prompt-cache key
  identical across runs (plan §4.2).

## 5. Running skills from the CLI (Phase 1)

Both commands are pure Python: no LLM call, no API key, no DB writes.

```bash
cd src

# List every registered skill with its description
python -m agent.main --list-skills

# Run one skill; --skill-args is a JSON object matching the input schema
python -m agent.main --skill metric_history \
    --skill-args '{"company": "Babyfun", "metric": "wrmsle", "weeks": 12}' \
    --period 2519
```

`--period` sets the context's production period (skills fall back to
"current week − 1" without it); a skill's own `period` argument, when
provided, wins over both. Failures (unknown skill, invalid JSON, schema
violation, `ok=False` result) print a diagnostic and exit with status 1 so
shell scripts and CI can detect them.

## 6. The three native skills

### 6.1 `metric_history`

*"Is this week's value a one-off spike, or the latest point of a drift?"*

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `company` | str | required | Company name (alias-aware). |
| `metric` | enum of the 5 metrics | required | Which column to fetch. |
| `weeks` | int 2–52 | 12 | Window length, ending at the anchor period. |
| `period` | int \| null | context period | YYWW the window ends at (inclusive). |

Returns the week-by-week series plus three complementary analyses: window
stats (mean/min/max), **half-window drift** (first-half vs second-half mean,
5 % threshold — catches slow movement that week-on-week deltas hide), and the
**end-of-window streak** (consecutive same-direction weeks — the "4 weeks
rising = trend, not noise" evidence).

### 6.2 `period_comparison`

*"How does this week compare to the same week last year / a known-good week?"*

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `period_a` | int | required | Baseline YYWW. |
| `period_b` | int | required | Comparison YYWW. |
| `company` | str \| null | all companies | Optional filter (alias-aware). |

All five metrics side by side with percentage differences. The headline use
case is **seasonal context**: comparing e.g. 2551 vs 2451 (both Christmas
weeks) shows whether an elevated value is normal for the season — a
comparison the fixed current-vs-previous pipeline cannot make.

### 6.3 `condition_drilldown`

*"Show me exactly why condition N failed, with every number involved."*

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `company` | str | required | Company name (alias-aware). |
| `condition` | `c1`/`c2`/`c3`/`c4`/`all` | `all` | Which condition to unpack. |
| `period` | int \| null | context period | YYWW to analyse. |

Re-runs the deterministic observe pipeline (`fetch_production_data` →
`fetch_statistical_assessment` → `compute_period_change` →
`compute_market_trend` → `compute_rag`) and renders per-condition evidence:
values vs σ-bands (C1), direction percentages (C2), every change vs the ±50 %
threshold (C3), the data-share value vs both justification thresholds (C4),
plus the resulting deterministic colour. Because it calls `compute_rag`
verbatim, it **cannot drift** from the actual cross-check logic.

## 7. Writing a new skill (step by step)

`metric_history.py` is the reference implementation. To add a skill:

1. **Create** `src/skills/native/<your_skill>.py`.
2. **Define the argument schema** — a Pydantic `BaseModel`. Write a
   `description` on every `Field(...)`: those strings become the per-argument
   documentation the LLM reads in Phase 2. Use `json_schema_extra={"enum":
   [...]}` for closed choices, `ge`/`le` for numeric bounds.
3. **Subclass `Skill[YourArgs]`** (binding the generic to your schema from
   step 2) and decorate with `@register_skill`. Write the class
   `description` for the LLM: what question the skill answers, when to call
   it, and when *not* to (steer it away from re-fetching data it already has).
4. **Implement `run(args, ctx)`**:
   - translate name arguments with `ctx.anon.to_real()` before querying;
   - read via `ctx.db_path` / the pure `data.*` functions — never construct
     your own paths or import from `agent.agent`;
   - return `self.fail(...)` for expected data problems (missing period,
     unknown company) — reserve exceptions for programmer errors;
   - format `content` as aligned plain text; pass names through
     `ctx.anon.to_alias()`.
5. **Test it** — add cases to `tests/test_native_skills.py`: happy path,
   each failure path, and (if names appear in output) an alias-translation
   test. Pure helpers (analysis functions) get their own no-DB tests.
6. There is **no step 6** — no registration list, no core-loop change. If
   `--list-skills` shows the skill, it is installed.

If the skill has side effects (sends, writes, posts): set
`read_only = False`. It will be refused at runtime unless its name is added
to `config.SKILL_ALLOW_WRITE` — this is deliberate friction (plan §1.2 and
decision D4/D5 conservatism).

## 8. Configuration (`src/config.py`)

| Constant | Default | Meaning |
|---|---|---|
| `SKILLS_ENABLED` | `False` | Master switch for the Phase 2 tool loop in `think()`. Per decision D5 the scheduled run stays off until segmented leaderboard data builds confidence. The CLI `--skill` runner ignores this flag (it never calls the LLM). |
| `SKILL_MAX_TURNS` | `5` | Phase 2: max skill-calling turns before the runner forces a final `submit_rag_decision` (decision D4 — bounds cost and variance). |
| `SKILL_ALLOW_WRITE` | `[]` | Explicit allowlist of write-capable skill names. Empty = all write-capable skills refused. |

## 9. The agentic loop in `think()` (Phase 2 — implemented)

With skills enabled, `ModellingAgent.think()` runs a **bounded tool-use
loop** on `config.THINK_MODEL` (Sonnet, decision D2) instead of a single
forced call:

```
tools = [skill tools (read-only or allowlisted)] + [submit_rag_decision]
loop:
    force final?  = skills off  OR  skill_turns ≥ SKILL_MAX_TURNS
                    OR spend cap exceeded
    tool_choice   = forced submit_rag_decision if forcing, else {"type": "any"}
    call the LLM  → price the call per model, persist a token_usage row
    model called submit_rag_decision → validate LLMDecision
        (schema retry up to LLM_RETRIES, unchanged from pre-Phase-2) → done
    model called a skill → _run_skill():
        allowlist gate → validate_args → run(args, ctx) →
        log tier 2+3 as think.skill.<name> → record in state.skills_used →
        anonymise(result.content) → append as tool_result (is_error on failure)
```

Key properties, all covered by `tests/test_think_loop.py`:

- **Skills off (D5 default) = pre-Phase-2 behaviour exactly**: one call,
  forced verdict tool, no skill tools offered.
- **The verdict schema never changes** — `LLMDecision` and every downstream
  consumer (audit log, leaderboard, HITL, refine-rules) work unchanged.
- **Failures are recoverable**: invalid skill arguments or a failed skill
  come back to the LLM as an `is_error` tool_result, not a crashed run.
- **Every call is priced by model** (`config.compute_call_cost` +
  `MODEL_PRICING`) and the spend cap aborts further investigation while
  still producing a verdict.
- **Segmentation**: `skills_used` is stored on the run's `rag_audit` rows,
  surfaces as `skill:<name>` tags, and splits the L1 leaderboard agreement
  rate into skills-assisted vs plain — because a skills-assisted LLM sees
  more than the Python cross-check, its disagreements are not pure drift.

Per-run control from the CLI:

```bash
python -m agent.main --skills               # enable the loop for this run
python -m agent.main --no-skills            # force single-shot (backfills/evals)
python -m agent.main --backfill-range 2501 2519 --skills   # skills-on sweep
```

Neither flag → `config.SKILLS_ENABLED` decides (ships `False` per D5).
