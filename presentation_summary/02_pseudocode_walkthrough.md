# Pseudo-Code Walkthrough of the Whole Repository

> **Source file 2 of 3.** Language-agnostic pseudo-code for every meaningful part of
> the system, ordered the way data actually flows. Read file 1 first for the business
> context. Pseudo-code favours clarity over exact Python syntax.

---

## 0. Repository map

```
data/
  simulation.db            Static synthetic toy-sales dataset (2023–2026)

src/
  config.py                Central constants: model IDs, pricing, thresholds
  data/
    db_fetcher.py          Fetch current + previous period from the DB
    stats.py               26-week statistical baseline (mean / σ / range)
    change.py              Period-on-period % change per metric
    trend.py               Market-trend alignment (Rule 1)
    rag_audit.py           Log LLM-vs-Python verdicts; drift alerting
    session_store.py       Three-tier logging (tags / session / traces)
    human_feedback.py      Human-in-the-loop review storage + prompt
    leaderboard.py         Build the four-level MLOps leaderboard
    holdout.py             Ground-truth label store for evaluation
  agent/
    main.py                CLI entry point (dispatch by flag / .env)
    agent.py               ModellingAgent: observe → think → act
    rag.py                 Deterministic Python RAG cross-check engine
    anonymise.py           Per-session company-name anonymisation
    refine_rules.py        Rules-governance cycle (self-improvement)
    leaderboard_report.py  Terminal renderer for leaderboard + usage
    rules.md               The acceptance rules the LLM reads each run

scripts/
  create_database.py       Regenerate the synthetic simulation DB
  create_holdout_data.py   Generate the 2023–2024 holdout dataset
  label_holdout.py         Analyst labels ground-truth verdicts
  evaluate.py              Score the engine vs ground truth
  run_scheduled.py         Flagless scheduled entry (reads .env)
  cron_example.sh          Production cron wrapper
```

---

## 1. Domain vocabulary

```
PERIOD FORMAT "YYWW"  = last two year digits + ISO week number
    2501 = 2025 week 1   2522 = Children's-Day peak   2551 = Christmas peak

METRICS per company per period:
    toys_sold          business output (units predicted)   — NOT a quality signal
    wrmsle             model error (lower = better)
    wrmsle_baseline    reference only — never used by the rules
    input_data_share   fraction of usable input records (~0.90)
    wpse               signed prediction bias (over/under)
    wpse_total         aggregate signed bias

RAG COLOURS   green < yellow < special_yellow < red   (severity order)
CONDITIONS    C1 stat range | C2 market trend | C3 relative change | C4 data share
```

---

## 2. Top-level control flow (`agent/main.py`)

```
function main():
    load .env
    parse CLI flags
    apply .env defaults where a flag was not given   # CLI always wins
    optional: override model id (--model)

    # dispatch, highest priority first
    if --leaderboard:  print_leaderboard();  return       # read-only, no LLM
    if --usage:        print_usage_report(); return       # read-only, no LLM
    if --refine-rules: run_refine_rules();    return       # governance cycle
    if --backfill-range START END:
        for each period in range(START..END):             # inclusive, year-safe
            run_single(period, review=False)
        return
    # default / --period / --review
    run_single(period, review, reviewer_id, dry_run)


function run_single(period, review, reviewer_id, dry_run):
    agent = ModellingAgent(dry_run)
    decision = agent.run(period)                # observe → think → act
    if review and not dry_run:
        llm_verdicts    = colours from decision
        python_verdicts = most-recent rows from rag_audit.db
        prompt_human_review(...)                # interactive HITL
```

Environment knobs (`.env`): `RUN_MODE`, `RUN_PERIOD`, `BACKFILL_START/END`,
`REVIEWER_ID`, `AGREEMENT_ALERT_THRESHOLD/WINDOW`, `REFINE_RULES_WINDOW`,
`ANTHROPIC_SPEND_CAP_USD`. This is what lets `run_scheduled.py` run with **zero CLI
arguments**.

---

## 3. The agent loop (`agent/agent.py`)

### 3.1 State carried between phases

```
AgentState:
    data               raw production data (this + previous period)
    stats              26-week statistical assessment
    changes            period-on-period changes
    trend              market-trend verdicts
    python_rag         deterministic Python RAG colours (silent cross-check)
    llm_decision       filled in during THINK
    anon_mapping       {real_company_name -> random alias}
    shuffled_companies companies in a random order (kills position bias)
    run_cost_usd       cumulative estimated $ cost of LLM calls this run
```

### 3.2 OBSERVE — pure Python, no LLM

```
function observe(period = None):
    data    = fetch_production_data(period)                 # db_fetcher
    stats   = fetch_statistical_assessment(weeks=26, period)# stats
    changes = compute_period_change(data)                  # change
    trend   = compute_market_trend(data)                   # trend
    python_rag = compute_rag(stats, changes, trend)        # rag  (cross-check)

    prod_period = python_rag.prod_period
    unless dry_run: session_store.start(prod_period)       # tier-2 session row
    log observe step + full trace

    # build per-session anonymisation + random company order
    anon_mapping, shuffled = build_anon_mapping(company_names)
    return AgentState(data, stats, changes, trend, python_rag, anon_mapping, shuffled)
```

### 3.3 THINK — the single LLM call

```
function think(state):
    user_prompt = build_prompt(state)          # metrics only, companies in random order
    user_prompt = anonymise(user_prompt, state.anon_mapping)   # real names -> aliases

    system_blocks = [
        role_instructions,                                  # block 1 (stable, short)
        "## Acceptance Rules\n" + rules_md   <cache_control: ephemeral>,  # block 2
        few_shot_corrections                 <cache_control: ephemeral>,  # block 3, optional
    ]

    repeat up to LLM_RETRIES times:
        response = LLM.create(
            model = Haiku 4.5,
            temperature = 0,                                # minimise variance
            system = system_blocks,
            tools = [ submit_rag_decision(input_schema = LLMDecision schema) ],
            tool_choice = FORCE submit_rag_decision,        # must return structured data
            messages = [ user_prompt ],
        )
        try:
            raw = the tool_use block's input
            if raw is a JSON string: parse it                 # defensive
            decision = validate(raw against LLMDecision)       # Pydantic
            break
        on validation error:
            log the bad payload; retry
    else:
        raise (LLM failed to produce valid structured output)

    decision = deanonymise(decision, state.anon_mapping)      # aliases -> real names

    # cost accounting
    call_cost = regular_input*price_in + output*price_out
              + cache_read*price_cache_read + cache_write*price_cache_write
    state.run_cost_usd += call_cost
    if state.run_cost_usd > SPEND_CAP: warn

    unless dry_run: log think step, full LLM call (anonymised prompt stored), token usage
    return decision
```

Key design choices to call out in the talk:

- **Forced tool-use** guarantees schema-valid JSON instead of parsing free text.
- **`temperature = 0`** minimises run-to-run variance (not a strict guarantee).
- **Retry loop** re-attempts on any schema-validation failure.
- **Anonymisation happens around the LLM boundary** — the model reasons about
  `AmberFalcon`, never `Babyfun`.
- **Prompt-cache-ready layout** separates the stable rules block from per-run metrics.

### 3.4 ACT — display, audit, persist, alert

```
function act(state):
    decision = state.llm_decision
    print report:
        LLM verdict + justification per company
        Python cross-check colours
        internal analyst narrative
        plain-English client summary
        estimated $ cost
    if dry_run: return                                   # no DB writes

    llm_rows    = flatten decision to {company, colour, justification, c1..c4}
    python_rows = flatten python_rag likewise
    log_rag_run(prod_period, llm_rows, python_rows)      # one row per company

    agreements = count(company+colour identical between llm and python)
    log act step + full trace
    session_store.finalize(state, decision, cost)        # LLM summary + deterministic tags
    check_agreement_alert()                              # drift warning if agreement low
```

### 3.5 The whole loop

```
function run(period):
    state = observe(period)
    state.llm_decision = think(state)
    act(state)
    return state.llm_decision
```

---

## 4. The observe-phase computations (pure functions)

### 4.1 `db_fetcher.py` — fetch two periods

```
prod_period = current_iso_week - 1
prev_period = current_iso_week - 2          # or derived from an explicit period arg

function offset_period(yyww, delta):        # year-boundary-safe arithmetic
    week = (yyww mod 100) + delta
    while week < 1:            borrow a year, add that year's ISO-week count
    while week > weeks_in(y):  carry a year, subtract week count
    return yyww for (year, week)
    # weeks_in(year) uses date(year,12,28).isocalendar().week  -> 52 or 53

function fetch_production_data(period):
    resolve prod + prev period
    query modelling_results for both periods, per company
    query market_trend (UK) for both periods
    return ProductionData{ modelling_results[], market_data[] }   # Pydantic
```

### 4.2 `stats.py` — 26-week baseline

```
function fetch_statistical_assessment(weeks=26, period):
    for each company:
        for each metric in (toys_sold, wrmsle, input_data_share, wpse, wpse_total):
            history = last `weeks` values
            mean, std = stats(history)
            range_category =
                range_1  if |value-mean| <= 1σ
                range_2  if 1σ < |value-mean| <= 2σ
                outside  if |value-mean| > 2σ           # std==0 -> range_1 (guard)
            direction =
                for wpse / wpse_total: absolute ±0.025 band -> stable/pos/neg
                otherwise:             ±5% of mean band  -> stable/pos/neg
    return StatisticalAssessment{ weeks_analysed, prod_period, per-company assessments }
```

*Why 26 weeks?* Half a year captures both seasonal peaks (Children's Day, Christmas),
so normal seasonal elevation is not mistaken for an anomaly.

### 4.3 `change.py` — period-on-period change

```
function compute_period_change(data):
    for each company, each metric:
        relative_change = (current - previous) / |previous| * 100   # 0 if previous==0
        category =
            > +50%         large_positive
            +30%..+50%     considerable_positive
            +15%..+30%     medium_positive
            -15%..+15%     small
            -30%..-15%     medium_negative
            -50%..-30%     considerable_negative
            < -50%         large_negative
    return PeriodChangeAssessment{...}
```

### 4.4 `trend.py` — market alignment (Rule 1)

```
function compute_market_trend(data):
    market_change = pct_change(UK sales)
    for each company:
        modelling_change = pct_change(company toys_sold)
        verdict =
            stable       if |modelling| <= 5% AND |market| <= 5%   # BOTH must be small
            follows      if same sign
            not_follows  if opposite signs
    return MarketTrendAssessment{ market_change_pct, per-company results }
```

---

## 5. The deterministic RAG engine (`agent/rag.py`) — the silent auditor

This is the Python re-implementation of `rules.md`. It never sees the LLM output and
never overrides it; it exists purely to be compared against the LLM.

```
QUALITY_METRICS = (wrmsle, input_data_share, wpse, wpse_total)   # toys_sold excluded
DATA_SHARE_HIGH = 0.75    DATA_SHARE_LOW = 0.35

function condition_1_and_4(company_stats):        # evaluated together (coupled)
    bucket each quality metric into: outside | range2_positive | range2_negative | clean

    # C4 — does data-share level justify borderline (range_2) deviations?
    if no range_2 deviations:                         C4 = met (trivially)
    elif range2_positive and data_share >= 0.75:      C4 = met (rich data -> uplift ok)
    elif only range2_negative and data_share <= 0.35: C4 = met (sparse data -> dip ok)
    else:                                             C4 = NOT met

    # C1 — are all quality metrics in an acceptable range?
    if any metric outside 2σ:                         C1 = NOT met (no exception)
    elif no range_2 deviations:                       C1 = met (clean)
    elif C4 met:                                      C1 = met (deviation justified)
    else:                                             C1 = NOT met
    return C1, C4

function condition_2(trend_verdict):
    met if verdict in (follows, stable) else NOT met

function condition_3(company_change, c1_met, c2_met, c4_met):
    large = metrics whose change is large_positive/large_negative (incl. toys_sold)
    if none:            C3 = met
    elif c1 and c2 and c4 all met:
                        C3 = NOT met, reason contains "Green override applies"
                        # the one big swing is noise, everything else is pristine
    else:               C3 = NOT met

function assign_color(c1, c2, c3, c4):
    n = count of NOT-met conditions
    if n == 0:                     GREEN
    if n == 1:
        if C3 failed with green-override flag:  GREEN
        else:                                   GREEN (minor note)
    if n == 2:                     YELLOW
    if n == 3:
        if C2 met:                 SPECIAL_YELLOW   # market aligned, stats poor
        else:                      RED
    if n == 4:                     RED

function compute_rag(stats, changes, trend):
    for each company (guard: must exist in all three sources, else KeyError):
        c1, c4 = condition_1_and_4(...)
        c2     = condition_2(...)
        c3     = condition_3(..., c1.met, c2.met, c4.met)
        colour = assign_color(c1, c2, c3, c4)
        emit RAGResult{ conditions, conditions_not_met, colour, justification }
    return RAGAssessment
```

---

## 6. The LLM's structured output contract (`agent/agent.py`)

```
LLMConditions   { condition_1_stat_range_met, ..._2_market_trend, ..._3_relative_change, ..._4_data_share : bool }
LLMCompanyVerdict { company, conditions: LLMConditions, color: RAGColor, justification }
LLMDecision     { verdicts: [LLMCompanyVerdict], narrative, client_narrative }
```

Defensive validators (because LLMs occasionally misformat):
- if the whole payload was returned as a stringified dict → parse and merge to top level
- if `verdicts` came back as a JSON string → parse it into a list
- missing narratives default to empty strings

The `submit_rag_decision` tool description **explicitly instructs** the model that
`verdicts` must be a real array and narratives must be top-level strings.

The **system prompt** tells the model to: apply the rules exactly, assess all four
conditions, write an internal analyst narrative, and write a client narrative that
avoids *all* jargon (no metric names, no sigma, no condition numbers, no colour labels).

---

## 7. Anonymisation layer (`agent/anonymise.py`)

```
build_anon_mapping(companies):
    aliases = random "AdjectiveAnimal" pairs, unique (e.g. AmberFalcon, CoralHeron)
    mapping = {real_name -> alias}
    shuffled = companies in random order        # eliminates position bias
    return mapping, shuffled

anonymise(text, mapping):     replace real names -> aliases (longest name first)
deanonymise(text, mapping):   replace aliases -> real names (longest alias first)
```

Purpose: kill **name bias** (model priors about real brands) and **position bias**
(models over-weight early tokens). Real names are restored before *any* database write,
so all audit trails record real companies.

---

## 8. Three-tier logging (`data/session_store.py`)

Designed for **cost-efficient retrieval** — fetch the cheapest tier that answers the
question.

```
Tier 1  tags.db     deterministic keyword tags (no LLM). Near-zero query cost.
        examples: period:2619 | babyfun:green | llm_python:happybaby:disagreed
                  market_trend_failed:happybaby | outside:wrmsle:babyfun

Tier 2  session.db  sessions (with a cheap LLM 2–3 sentence summary),
                    step_log (per-step duration/outcome), human_reviews.

Tier 3  traces.db   full input/output JSON per step, full prompt+response+token counts.
                    Only fetched when deep debugging / replay is needed.

finalize(state, decision, cost):
    summary = cheap Haiku call (≤150 tokens, temp 0) summarising the session
    tags    = generate_tags(...)      # deterministic, no LLM
    mark session completed; write summary; insert tags; record token usage
```

---

## 9. RAG audit + drift alert (`data/rag_audit.py`)

```
log_rag_run(period, llm_rows, python_rows):
    for each company: insert one row into rag_audit.db with
        llm_color, python_color, agreed (1/0),
        llm_justification, python_justification,
        llm_conditions JSON, python_conditions JSON

check_agreement_alert(threshold=0.70, window=10):
    look at the most recent `window` rows
    if agreement rate < threshold: print a drift WARNING
    # a sliding window gives early warning while filtering random noise
```

`rag_audit.db` is the **primary source of truth for the MLOps leaderboard**.

---

## 10. Human-in-the-loop (`data/human_feedback.py`)

```
prompt_human_review(session, period, llm_verdicts, python_verdicts):
    ask reviewer id (or take from .env REVIEWER_ID)
    for each company:
        show LLM colour + Python cross-check
        ask agree? (y/n)
        if disagree: ask for a colour from {green,yellow,special_yellow,red}
        ask optional reasoning
        ask confidence 1–5
        log_human_review(...)   -> human_reviews table in session.db
            auto-derives agrees_with_llm, agrees_with_python, override flags

fetch_recent_overrides(n=5):     # feeds the few-shot calibration block on the next run
    return the most recent analyst overrides (verdict changed) with reasoning
```

Human verdicts act as **weak-supervision ground truth** in the leaderboard's L4 tier,
**and** the most recent overrides are injected back into the next run's prompt as
few-shot examples — closing a feedback loop.

---

## 11. Four-level MLOps leaderboard (`data/leaderboard.py` + `agent/leaderboard_report.py`)

```
fetch_leaderboard(rag_audit, session, tags):
    L1 Overall health   colour distribution; LLM/Python agreement; human agreement
    L2 Per-colour        per colour: count, agreement, top failing conditions,
                         recent periods, common tags
    L3 Agent quality     how often LLM is STRICTER vs LOOSER than Python;
                         overall C1–C4 failure rates
    L4 Human validation  review coverage, human/LLM & human/Python agreement,
                         override-direction histogram, average reviewer confidence

print_leaderboard(): render all four with ASCII progress bars; handle "no data yet"
print_usage_report(): token + cost totals across all past sessions (from traces.db)
```

A "session" = one distinct `prod_period`. "Stricter/looser" compares colour severity
rank (`green<yellow<special_yellow<red`).

---

## 12. Rules-governance / self-improvement (`agent/refine_rules.py`)

The loop that keeps the rules document alive as reality shifts.

```
run_refine_rules(reviewer_id):
    evidence = gather_evidence(window = REFINE_RULES_WINDOW periods):
        - LLM/Python disagreements from rag_audit.db
        - human overrides from human_reviews
        - systematic *_failed:* tag patterns from tags.db
    proposals = LLM(Sonnet).propose_amendments(evidence + current rules.md)
        each proposal: { rule_section, current_text, proposed_text, rationale }
    for each proposal:
        analyst chooses accept / edit / reject       # interactive human sign-off
    apply accepted edits to rules.md
    append before/after + rationale + date-range + approver to
        docs/rules_refinement_log.md                 # full governance trail in git
```

*Why Sonnet here?* Synthesising patterns across dozens of runs and proposing coherent
edits is multi-step reasoning — worth the extra cost for a periodic review, unlike the
per-run classification which stays on cheap Haiku.

---

## 13. Evaluation harness (`scripts/evaluate.py` + `data/holdout.py`)

How the team gets to say "it's X% accurate" with a straight face.

```
holdout.db: analyst-labelled GROUND-TRUTH verdicts for held-out periods (2023–2024)
            columns: period, company, analyst_color, c1..c4, notes

run_evaluation():
    for each labelled (period, company):
        re-run the deterministic Python RAG engine for that period
        record: analyst_color vs python_color  -> confusion matrix
                condition-by-condition agreement (C1..C4)
                if rag_audit has a matching LLM verdict: analyst vs LLM too
    output:
        overall accuracy
        confusion matrix (analyst label x engine colour)
        per-colour precision / recall / F1
        condition-level agreement rates
        LLM-vs-analyst accuracy where available
```

Prerequisite pipeline: `create_database.py` → `create_holdout_data.py` →
`label_holdout.py` → `evaluate.py`.

---

## 14. Configuration & operations

```
config.py (single source of truth):
    MODEL            = Haiku 4.5        # per-run classification
    SUMMARY_MODEL    = Haiku 4.5        # session summaries (≤150 tokens)
    REFINE_MODEL     = Sonnet           # rules refinement reasoning
    STAT_WEEKS       = 26               # baseline window
    LLM_RETRIES      = 5                # schema-validation retries
    LLM_TEMPERATURE  = 0
    COST_* per-Mtok  input / output / cache-read / cache-write pricing

run_scheduled.py:  add src to path; call main() with NO args  (fully .env-driven)
cron_example.sh:   venv activation, env injection, exit-code capture,
                   failure alerting, log rotation (keep last 30)
--dry-run:         observe + think but skip ALL DB writes (safe testing)
```

---

## 15. The synthetic dataset (`scripts/create_database.py`)

Not real data — a reproducible simulation (`random.seed(42)`) so the whole thing is
demonstrable offline.

```
Two Gaussian seasonal peaks per year:
    Children's Day (~week 22)   and   Christmas (~week 51)
Per-company amplitudes differ (Babyfun stronger in summer, Happybaby at Christmas).
wrmsle rises near peaks (forecasting is harder); other quality metrics are noise
around a stable mean. wrmsle_baseline is stored but never used by the rules.
```

---

## 16. The mental model to leave the audience with

```
        ┌─────────── deterministic Python ───────────┐
raw DB → observe (stats/change/trend) → Python RAG ───┤
        └──────────────────────────────────────────── │ compared &
                                                       │ logged in
        ┌────────────── language model ─────────────┐  │ rag_audit.db
metrics → THINK (Haiku + rules.md) → LLM verdict ─────┘  │
                                                         ▼
                              agreement rate + drift alert + leaderboard
                                                         │
                                    human review ────────┤ overrides feed back
                                                         ▼   as few-shot examples
                                    rules-refinement cycle (Sonnet, human sign-off)
                                                         │
                                             rules.md improves over time
```

**One model proposes. Deterministic code audits. Humans oversee. Evaluation measures.
The rules improve.** That is the agentic pattern this repository demonstrates.

---

## 17. Deep-dive appendix (for the DS / MLE audience)

Exact definitions behind the pseudo-code above, for the deep-dive session.

### 17.1 Statistical baseline math (`stats.py`)

```
history = last STAT_WEEKS (=26) values of the metric, per company
mean, std = sample mean and standard deviation of history
range_1 band = [mean - 1σ, mean + 1σ]
range_2 band = [mean - 2σ, mean + 2σ]
range_category = range_1 | range_2 | outside     # by which band contains the value
    guard: if std == 0 -> range_1 (avoid divide-by-zero / degenerate band)

direction:
    wpse, wpse_total  -> absolute band ±0.025   (these hover near 0, so % is meaningless)
    all other metrics -> relative band ±5% of mean
    -> stable | positive | negative
```

Rationale to state aloud: 26 weeks = half a year so **both** seasonal peaks are in the
baseline, preventing normal seasonal elevation from being flagged as anomaly. The
metric-dependent stability threshold is a deliberate handling of near-zero-mean metrics.

### 17.2 The C1↔C4 coupling (why they're computed together)

C4 (data-share context) modifies *what counts as acceptable* in C1 (stat range). A
metric sitting in the 1σ–2σ band (`range_2`) is only tolerated if data-share justifies
its direction (rich data → positive deviation OK; sparse data → negative deviation OK).
Evaluating them in one pass avoids scanning the metrics twice and keeps the coupling
explicit. `outside` (beyond 2σ) has **no** exception path.

### 17.3 The green-override, stated precisely

```
IF C3 fails (some metric moved >50% w/w)
   AND C1 met AND C2 met AND C4 met (everything else pristine)
THEN colour = GREEN anyway
```
Signalled by embedding the literal string `"Green override applies"` in C3's reason,
which `assign_color` detects — an intentionally simple in-band signal rather than an
extra plumbed-through flag. (A DS reviewer may flag this as slightly hacky; it's a
conscious simplicity trade-off worth acknowledging.)

### 17.4 Evaluation metrics (`scripts/evaluate.py`)

```
For each labelled (period, company): re-run Python RAG, compare to analyst_color.
confusion[analyst_colour][engine_colour] += 1

Per colour c (one-vs-rest):
    TP = confusion[c][c]
    FP = Σ_{a≠c} confusion[a][c]        # engine said c, analyst didn't
    FN = Σ_{p≠c} confusion[c][p]        # analyst said c, engine didn't
    precision = TP / (TP+FP)
    recall    = TP / (TP+FN)
    F1        = 2PR / (P+R)             # all guarded against /0

Condition-level agreement: for c1..c4, fraction of rows where
    analyst_condition == python_condition
LLM-vs-analyst: same confusion, but only over rows that also exist in rag_audit.db
```

Honest caveat for the slide: the shipped holdout is **synthetic**, so these numbers
validate the *harness*, not real-world skill. On a real pilot you re-label real periods.

### 17.5 Per-run cost model (`agent.py` / `config.py`)

```
regular_input = total_input_tokens - cache_read_tokens
call_cost =  regular_input        * COST_INPUT_PER_MTOK       / 1e6
          +  output_tokens        * COST_OUTPUT_PER_MTOK      / 1e6
          +  cache_read_tokens    * COST_CACHE_READ_PER_MTOK  / 1e6   # ~10% of input
          +  cache_creation_tokens* COST_CACHE_WRITE_PER_MTOK / 1e6   # 1.25× input
run_cost_usd accumulates across calls; warns if > ANTHROPIC_SPEND_CAP_USD
```

Prompt-cache honesty: cache only activates above Haiku's ~4,096-token prefix and within
its ~5-min TTL. The rules block is ~2,600 tokens, so a single weekly run gets **no**
cache benefit — it pays off on backfills, holdout runs, and the retry loop. The layout
is groundwork that activates silently once the prefix (rules + accumulated few-shot)
grows past threshold.

### 17.6 Structured-output robustness (`agent.py`)

- `tool_choice` forces the `submit_rag_decision` tool → model must emit tool input, not
  free text.
- `input_schema = LLMDecision.model_json_schema()` → schema derived from Pydantic, one
  source of truth.
- Two `model_validator`/`field_validator` hooks repair known LLM misformats
  (whole-payload-as-stringified-dict; `verdicts`-as-JSON-string).
- Retry loop up to `LLM_RETRIES=5`; on total failure it raises with the last raw
  payload for debugging (never silently fabricates a verdict).

### 17.7 Determinism, stated for the record

`temperature=0` minimises but does not guarantee identical output. The **deterministic**
guarantees in the system are entirely on the Python side (stats, change, trend, RAG
engine, tags). This separation is the whole point: put the reproducibility-critical
logic in code, use the LLM for judgement + narrative, and measure where they diverge.
