# Module Reference

Per-file, per-function documentation for everything in `src/` and `scripts/`.

---

## `src/config.py`

Central configuration — the single source of truth for model IDs, pricing, and tuning
parameters. Import from here rather than hard-coding values in individual modules.

| Constant | Value | Meaning |
|---|---|---|
| `MODEL` | `"claude-haiku-4-5-20251001"` | Primary agent model for the per-run RAG verdict |
| `SUMMARY_MODEL` | `"claude-haiku-4-5-20251001"` | Model for the cheap end-of-session summary |
| `SUMMARY_TOKENS` | `150` | Max tokens for the summary call |
| `REFINE_MODEL` | `"claude-sonnet-4-6"` | Model for the rules-refinement reasoning task |
| `REFINE_WINDOW` | `26` | Periods analysed during `--refine-rules` |
| `STAT_WEEKS` | `26` | Weeks of history for the statistical baseline |
| `LLM_RETRIES` | `5` | Schema-validation retries before raising |
| `LLM_TEMPERATURE` | `0` | Minimises run-to-run variance (not strict determinism) |
| `COST_LAST_VERIFIED` | `"2026-06"` | Date the pricing below was last checked |
| `COST_INPUT_PER_MTOK` | `1.00` | USD per million standard input tokens |
| `COST_OUTPUT_PER_MTOK` | `5.00` | USD per million output tokens |
| `COST_CACHE_READ_PER_MTOK` | `0.10` | Cache-read tokens (~10% of input rate) |
| `COST_CACHE_WRITE_PER_MTOK` | `1.25` | Cache-write tokens (1.25× input rate) |

---

## `scripts/create_database.py`

Generates `data/simulation.db` from scratch. Safe to re-run — drops and recreates both tables. Uses `random.seed(42)` so output is fully reproducible.

**Run:**
```bash
python scripts/create_database.py
```

### Constants

| Constant | Value | Meaning |
|---|---|---|
| `START_YEAR` | 2025 | First year of generated data |
| `END_YEAR` | 2026 | Last year of generated data |
| `CHILDREN_DAY_WEEK` | 22 | ISO week of Children's Day peak (~1 June) |
| `XMAS_WEEK` | 51 | ISO week of Christmas peak |

### Functions

#### `_weeks_in_year(year) → int`
Returns the number of ISO weeks in the given year (52 or 53). Uses `date(year, 12, 28).isocalendar().week` — the correct ISO 8601 method (28 December is always in the last ISO week of its year).

#### `_seasonal_factor(week, peak, amplitude, spread) → float`
Gaussian bump centred on `peak`. Returns a value between 0 and `amplitude`.

```
_seasonal_factor(week=22, peak=22, amplitude=1.0, spread=4.0)  →  1.0   (at peak)
_seasonal_factor(week=26, peak=22, amplitude=1.0, spread=4.0)  →  ~0.61 (4 weeks away)
_seasonal_factor(week=30, peak=22, amplitude=1.0, spread=4.0)  →  ~0.14 (8 weeks away)
```

Handles wraparound with `min(abs(week - peak), 52 - abs(week - peak))` so week 52 is close to week 1.

#### `_peak_proximity(week) → float`
Returns a 0–1 value that is high near either seasonal peak and low between them. Takes the max of the two Gaussian bumps.

#### `_toy_sales(week, base, children_amp, xmas_amp) → int`
Simulates weekly toy sales. Adds Children's Day and Christmas Gaussian bumps to the base and applies ±5% uniform noise.

```
Babyfun  params: base=160,    children_amp=1.8, xmas_amp=2.6
Happybaby params: base=210,  children_amp=1.6, xmas_amp=2.4
UK market params: base=68000, children_amp=1.5, xmas_amp=2.2
```

#### `_wrmsle(week) → float`
Model error. Base ≈ 0.12, rises to ≈ 0.25 near seasonal peaks (forecasting is harder at peaks). Clamped to [0.05, 0.45].

#### `_wrmsle_baseline(wrmsle) → float`
Baseline model error. In 40% of rows, it is 0.15–0.40 above `wrmsle` (simulating a weaker benchmark). Otherwise 0–0.08 above. `wrmsle_baseline` is stored in the DB but **never used by the RAG logic**.

#### `_input_data_share() → float`
Share of usable input records. Gaussian around 0.90 with σ=0.025. Clamped to [0.70, 1.0].

#### `_wpse() → float`
Signed bias metric (over/under-prediction). Gaussian around 0 with σ=0.12. Clamped to [-0.5, 0.5].

#### `_wpse_total(wpse) → float`
Aggregate signed bias. Correlated with `wpse` (starts from `wpse` then adds Gaussian noise σ=0.08).

#### `generate_modelling_rows() → list[tuple]`
Generates all rows for the `modelling_results` table. Returns a list of tuples: `(company_name, toys_sold, period, wrmsle, wrmsle_baseline, input_data_share, wpse, wpse_total)`.

#### `generate_market_rows() → list[tuple]`
Generates all rows for the `market_trend` table. Returns `(company_name, toys_sold, period)` where `company_name` is always `"UK"`.

#### `create_database(db_path) → None`
Drops and recreates both tables, inserts all generated rows, commits, closes.

---

## `src/data/db_fetcher.py`

Fetches the **two most recent production periods** from `simulation.db` and packages them into Pydantic models.

### Pydantic Models

#### `ModellingResult`
One company's data for both the current and previous production periods.

| Field | Type | Description |
|---|---|---|
| `company` | str | Company name ("Babyfun" or "Happybaby") |
| `prod_period` | int | Current production period (YYWW) |
| `previous_prod_period` | int | Previous production period (YYWW) |
| `prod_period_modelled_result` | int | Modelled toys_sold this period |
| `previous_period_modelled_result` | int | Modelled toys_sold previous period |
| `prod_period_wrmsle` | float | WRMSLE this period |
| `prod_period_wrmsle_baseline` | float | Baseline WRMSLE this period (reference only) |
| `prod_period_input_data_share` | float | Input data share this period |
| `prod_period_wpse` | float | WPSE this period |
| `prod_period_wpse_total` | float | WPSE total this period |
| `previous_period_wrmsle` | float | WRMSLE previous period |
| `previous_period_wrmsle_baseline` | float | Baseline WRMSLE previous period |
| `previous_period_input_data_share` | float | Input data share previous period |
| `previous_period_wpse` | float | WPSE previous period |
| `previous_period_wpse_total` | float | WPSE total previous period |

#### `MarketData`
UK market sales for both periods.

| Field | Type | Description |
|---|---|---|
| `country` | str | Always "UK" |
| `prod_period` | int | Current production period |
| `previous_period` | int | Previous production period |
| `prod_period_sales` | int | UK market toys_sold this period |
| `previous_period_sales` | int | UK market toys_sold previous period |

#### `ProductionData`
Top-level container passed to all downstream computations.

| Field | Type | Description |
|---|---|---|
| `modelling_results` | list[ModellingResult] | One entry per company |
| `market_data` | list[MarketData] | One entry per market (always UK only) |

### Functions

#### `_to_yyww(year, week) → int`
Converts a full year + week number to YYWW format.
```python
_to_yyww(2026, 19)  →  2619
_to_yyww(2025, 1)   →  2501
```

#### `_offset_period(yyww, offset) → int`
Shifts a YYWW period forward or backward by `offset` weeks, correctly wrapping at year boundaries.

```python
_offset_period(2619, -1)  →  2618   # same year
_offset_period(2501, -1)  →  2452   # wraps to 2024 week 52
_offset_period(2453, +1)  →  2501   # 2024 had 53 weeks
```

Year boundary logic:
- Compute `week = (yyww % 100) + offset`
- While `week < 1`: subtract one year, add that year's week count
- While `week > weeks_in_year(year)`: subtract that year's week count, add one year

#### `_current_yyww() → int`
Returns the current ISO week as a YYWW integer using `date.today().isocalendar()`.

#### `fetch_production_data(db_path=..., prod_period=None) → ProductionData`
Main entry point. When `prod_period` is `None` it resolves to `current_week − 1`; otherwise the given YYWW period is used (this is what lets `--period` and `--backfill-range` target historical periods). Determines `prev_period`, queries both from `modelling_results` and `market_trend`, and assembles `ProductionData`.

```python
data = fetch_production_data()
data.modelling_results[0].company                    # "Babyfun"
data.modelling_results[0].prod_period                # 2619
data.modelling_results[0].prod_period_wrmsle         # 0.1423
data.modelling_results[0].previous_period_wrmsle     # 0.1398
data.market_data[0].prod_period_sales                # 71240
```

---

## `src/data/stats.py`

Computes a statistical baseline from the last N weeks of history and assesses the current production period values against it.

### Enums

#### `RangeCategory`
| Value | Meaning |
|---|---|
| `range_1` | Current value is within mean ± 1σ — normal |
| `range_2` | Current value is within mean ± 2σ but outside ± 1σ — elevated/suppressed |
| `outside` | Current value is beyond mean ± 2σ — anomaly |

#### `Direction`
| Value | Meaning |
|---|---|
| `positive` | Current value is above the historical mean |
| `negative` | Current value is below the historical mean |
| `stable` | Difference from mean is within a threshold band |

**Stability threshold:**
- For `wpse` and `wpse_total` (which hover near 0, making percentages meaningless): absolute band of ±0.025
- For all other metrics: relative band of ±5% of the mean

### Pydantic Models

#### `MetricAssessment`
One metric for one company assessed against the historical baseline.

| Field | Type | Description |
|---|---|---|
| `value` | float | Current period value |
| `mean` | float | Mean of the last N weeks |
| `std_dev` | float | Standard deviation of the last N weeks |
| `range_1_lower/upper` | float | mean ± 1σ |
| `range_2_lower/upper` | float | mean ± 2σ |
| `range_category` | RangeCategory | range_1 / range_2 / outside |
| `direction` | Direction | positive / negative / stable |

#### `CompanyAssessment`
All five metric assessments for one company.

| Field | Type |
|---|---|
| `company` | str |
| `period` | int |
| `toys_sold` | MetricAssessment |
| `wrmsle` | MetricAssessment |
| `input_data_share` | MetricAssessment |
| `wpse` | MetricAssessment |
| `wpse_total` | MetricAssessment |

Note: `wrmsle_baseline` is intentionally excluded — it is a reference value, not a quality signal evaluated by the RAG rules.

#### `StatisticalAssessment`
| Field | Type | Description |
|---|---|---|
| `weeks_analysed` | int | Number of historical weeks used |
| `prod_period` | int | Period being assessed |
| `assessments` | list[CompanyAssessment] | One per company |

### Functions

#### `_classify_range(value, mean, std_dev) → RangeCategory`
Pure function. Maps the deviation from mean into range_1 / range_2 / outside. If `std_dev == 0` returns `range_1` to avoid division by zero.

#### `_classify_direction(value, mean, metric) → Direction`
Pure function. Uses absolute threshold for `wpse`/`wpse_total`, relative threshold for others.

#### `_assess(value, historical, metric) → MetricAssessment`
Computes mean and std_dev from the historical list, classifies range and direction.

#### `fetch_statistical_assessment(weeks, db_path=..., prod_period=None) → StatisticalAssessment`
Main entry point. Resolves `prod_period` from the current date when `None` (same logic as `db_fetcher`) or uses the supplied YYWW period, then fetches the previous `weeks` periods from `simulation.db` as the historical baseline. Only companies present in both the historical and current data are included in the output.

```python
sa = fetch_statistical_assessment(weeks=26)
sa.assessments[0].company                          # "Babyfun"
sa.assessments[0].wrmsle.value                     # 0.1423
sa.assessments[0].wrmsle.mean                      # 0.1389
sa.assessments[0].wrmsle.range_category            # RangeCategory.range_1
sa.assessments[0].wrmsle.direction                 # Direction.positive
```

---

## `src/data/change.py`

Computes period-on-period relative changes for every metric and categorises the magnitude.

### Enum: `ChangeCategory`

| Value | Condition (on relative change %) |
|---|---|
| `large_positive` | > +50% |
| `considerable_positive` | > +30% |
| `medium_positive` | > +15% |
| `small` | −15% to +15% |
| `medium_negative` | −30% to −15% |
| `considerable_negative` | −50% to −30% |
| `large_negative` | < −50% |

### Pydantic Models

#### `MetricChange`
| Field | Type | Description |
|---|---|---|
| `current_value` | float | Current period value |
| `previous_value` | float | Previous period value |
| `relative_change` | float | (current − previous) / |previous| × 100, rounded to 2dp |
| `category` | ChangeCategory | Magnitude bucket |

#### `CompanyChange`
| Field | Type |
|---|---|
| `company` | str |
| `period` | int |
| `toys_sold` | MetricChange |
| `wrmsle` | MetricChange |
| `input_data_share` | MetricChange |
| `wpse` | MetricChange |
| `wpse_total` | MetricChange |

#### `PeriodChangeAssessment`
| Field | Type |
|---|---|
| `prod_period` | int |
| `assessments` | list[CompanyChange] |

### Functions

#### `_categorise(change) → ChangeCategory`
Pure function. Maps a percentage change to one of seven buckets.

#### `_change(current, previous) → MetricChange`
Computes relative change. Handles zero previous value by returning 0.0 (no change). Uses `abs(previous)` as the denominator so direction of change is always correct.

```python
_change(150, 100)  # +50% → large_positive (boundary — actually ≤50 → considerable)
_change(200, 100)  # +100% → large_positive
_change(80, 100)   # -20% → medium_negative
_change(0.15, 0.14)  # wrmsle: +7.1% → small
```

#### `compute_period_change(data) → PeriodChangeAssessment`
Iterates over `data.modelling_results` and computes `_change()` for all five metrics per company. Uses the `prod_period_*` and `previous_period_*` fields already present in each `ModellingResult`.

```python
changes = compute_period_change(data)
changes.assessments[0].company              # "Babyfun"
changes.assessments[0].wrmsle.relative_change  # +1.8
changes.assessments[0].wrmsle.category     # ChangeCategory.small
```

---

## `src/data/trend.py`

Computes the Rule 1 market trend verdict: does each company's modelled sales change follow the UK market direction?

### Enum: `TrendVerdict`
| Value | Meaning |
|---|---|
| `follows` | Company and market moved in the same direction (both up or both down) |
| `stable` | Both company and market changed by ≤ 5% — no meaningful trend |
| `not_follows` | Company and market moved in opposite directions |

### Pydantic Models

#### `CompanyTrendResult`
| Field | Type | Description |
|---|---|---|
| `company` | str | Company name |
| `modelling_change_pct` | float | % change in modelled toys_sold |
| `market_change_pct` | float | % change in UK market toys_sold |
| `verdict` | TrendVerdict | follows / stable / not_follows |

#### `MarketTrendAssessment`
| Field | Type | Description |
|---|---|---|
| `prod_period` | int | Current production period |
| `market_change_pct` | float | UK market % change (same for all companies) |
| `results` | list[CompanyTrendResult] | One per company |

### Functions

#### `_pct_change(current, previous) → float`
Standard percentage change. Returns 0.0 if previous is 0.

#### `_verdict(modelling_change, market_change) → TrendVerdict`
Stable requires **both** to be within ±5%. If one is within ±5% but the other is not, proceeds to direction comparison. This is a deliberate rule — asymmetric small/large moves are a signal, not noise.

```python
_verdict(3.0, 2.0)    # both ≤5% → stable
_verdict(8.0, 12.0)   # both positive → follows
_verdict(8.0, -12.0)  # opposite directions → not_follows
_verdict(3.0, 12.0)   # market outside band, modelling inside → direction comparison
                       # market positive, modelling positive → follows
```

#### `compute_market_trend(data) → MarketTrendAssessment`
Uses `data.market_data[0]` (UK market) and each `ModellingResult` in `data.modelling_results`. Computes market change once, then runs `_verdict()` per company.

---

## `src/agent/rag.py`

Deterministic Python implementation of the four RAG conditions. Runs as a silent cross-check — its output is never shown to the LLM and never overrides the LLM decision.

### Enum: `RAGColor`
`green` | `yellow` | `special_yellow` | `red`

Inherits from both `str` and `Enum` so it serialises cleanly to JSON.

### Pydantic Models

#### `ConditionStatus`
| Field | Type | Description |
|---|---|---|
| `met` | bool | Whether the condition is satisfied |
| `reason` | str | Human-readable explanation |

#### `RAGResult`
| Field | Type | Description |
|---|---|---|
| `company` | str | Company name |
| `prod_period` | int | Production period |
| `stat_range_condition` | ConditionStatus | Condition 1 result |
| `market_trend_condition` | ConditionStatus | Condition 2 result |
| `relative_change_condition` | ConditionStatus | Condition 3 result |
| `data_share_condition` | ConditionStatus | Condition 4 result |
| `conditions_not_met` | int | Count of failing conditions (0–4) |
| `color` | RAGColor | Final colour verdict |
| `justification` | str | One-line explanation of the colour |

#### `RAGAssessment`
| Field | Type |
|---|---|
| `prod_period` | int |
| `results` | list[RAGResult] |

### Constants

| Constant | Value | Meaning |
|---|---|---|
| `_DATA_SHARE_HIGH` | 0.75 | Threshold above which high data share justifies range_2 positive deviations |
| `_DATA_SHARE_LOW` | 0.35 | Threshold below which low data share justifies range_2 negative deviations |
| `_QUALITY_METRICS` | ("wrmsle", "input_data_share", "wpse", "wpse_total") | Metrics evaluated in C1; toys_sold is excluded (business output, not quality signal) |

### Functions

#### `_condition1_and_4(company_stats) → tuple[ConditionStatus, ConditionStatus]`
Evaluates C1 and C4 together because C4 modifies what is acceptable in C1.

Logic flow:
1. For each quality metric, classify into: outside / range_2 positive / range_2 negative / range_1.
2. **C4:** Is the data share level high/low enough to justify the range_2 deviations?
   - No range_2 deviations → C4 trivially met.
   - range_2 positive and `input_data_share ≥ 0.75` → C4 met.
   - range_2 negative only and `input_data_share ≤ 0.35` → C4 met.
   - Otherwise → C4 not met.
3. **C1:** Are all metrics within an acceptable range?
   - Any `outside` metric → C1 not met (regardless of C4).
   - No range_2 deviations → C1 met.
   - range_2 deviations but C4 met → C1 met (justified deviation).
   - range_2 deviations and C4 not met → C1 not met.

#### `_condition2(verdict, modelling_change, market_change) → ConditionStatus`
Simple wrapper around the `TrendVerdict`. Met if `verdict in ("follows", "stable")`.

#### `_condition3(company_change, c1_met, c2_met, c4_met) → ConditionStatus`
Checks for large_positive or large_negative changes on any quality metric or toys_sold.

**Green override exception:** if `c1_met and c2_met and c4_met` (all three other conditions very well met), C3 returns `met=False` but embeds the string `"Green override applies"` in its reason. The colour assignment step checks for this string to produce a GREEN verdict despite C3 failing.

#### `_assign_color(c1, c2, c3, c4) → tuple[RAGColor, str]`
Maps the set of failing conditions to a colour following the table in `rules.md`.

```
0 failing  → GREEN
1 failing  → GREEN (with note; or green override if C3 with the override flag)
2 failing  → YELLOW
3 failing, C2 met  → SPECIAL_YELLOW
3 failing, C2 not met  → RED
4 failing  → RED
```

#### `compute_rag(stats, changes, trend) → RAGAssessment`
Raises `KeyError` if any company in `stats` is not present in `changes` or `trend` (guards against schema drift between data sources). Evaluates all four conditions per company and assembles `RAGResult` objects.

```python
rag = compute_rag(stats, changes, trend)
rag.results[0].company                         # "Babyfun"
rag.results[0].color                           # RAGColor.green
rag.results[0].stat_range_condition.met        # True
rag.results[0].market_trend_condition.met      # True
rag.results[0].conditions_not_met             # 0
```

---

## `src/agent/agent.py`

The main agent class. Orchestrates the full observe → think → act loop.

### Pydantic Models (structured output for LLM)

#### `LLMConditions`
Four booleans the LLM fills in as part of its structured response.

| Field | Corresponds to |
|---|---|
| `condition_1_stat_range_met` | C1 — Statistical range |
| `condition_2_market_trend_met` | C2 — Market trend |
| `condition_3_relative_change_met` | C3 — Relative change |
| `condition_4_data_share_met` | C4 — Data share context |

#### `LLMCompanyVerdict`
| Field | Type | Description |
|---|---|---|
| `company` | str | Company name |
| `conditions` | LLMConditions | The LLM's assessment of each condition |
| `color` | RAGColor | Final colour verdict |
| `justification` | str | Free-text justification |

#### `LLMDecision`
| Field | Type | Description |
|---|---|---|
| `verdicts` | list[LLMCompanyVerdict] | One per company |
| `narrative` | str | Internal analyst narrative covering all companies (defaults to `""`) |
| `client_narrative` | str | 3–5 sentence jargon-free summary for an external client — must avoid metric names, sigma, condition numbers, and RAG colour labels (defaults to `""`) |

Two Pydantic validators repair known LLM misformats: a `model_validator` that unpacks a
whole payload returned as a stringified dict, and a `field_validator` that parses
`verdicts` when the model returns it as a JSON string.

### Dataclass: `AgentState`
Bundles all observe-phase outputs plus per-run bookkeeping into a single object passed through the loop.

| Field | Type | Description |
|---|---|---|
| `data` | ProductionData | Raw production data |
| `stats` | StatisticalAssessment | 26-week baseline |
| `changes` | PeriodChangeAssessment | Period-on-period changes |
| `trend` | MarketTrendAssessment | Market-trend verdicts |
| `python_rag` | RAGAssessment | Deterministic Python cross-check |
| `llm_decision` | LLMDecision | Set after `think()` (`None` until then) |
| `anon_mapping` | dict | `{real_name: alias}` built in `observe()`, consumed in `think()` |
| `shuffled_companies` | list | Randomised company order (kills position bias) |
| `run_cost_usd` | float | Cumulative estimated USD cost of this run's LLM calls |

### Constants

Model IDs, retry counts, temperature, the statistical-baseline window, and all pricing
now live in **`src/config.py`** (see its own section below), not as private constants in
`agent.py`. Key values: `config.MODEL = "claude-haiku-4-5-20251001"`,
`config.LLM_RETRIES = 5`, `config.LLM_TEMPERATURE = 0`, `config.STAT_WEEKS = 26`.

### Class: `ModellingAgent`

#### `__init__(dry_run=False)`
- Creates `Anthropic` client with `max_retries=3` (SDK handles exponential backoff).
- Reads `rules.md` from disk once.
- Creates a `SessionStore` (allocates a session ID).
- Calls `fetch_recent_overrides(n=5)` and builds a few-shot calibration block once, so
  every `think()` in the session uses the same override snapshot.
- `dry_run=True` runs observe + think but skips all DB writes.

#### `observe(period=None) → AgentState`
Calls all five data/computation functions (for `period`, or `current_week − 1` when `None`), starts the session in `session.db` (unless dry-run), logs the observe step and a trace, builds the per-session anonymisation mapping + shuffled company order, and returns `AgentState`.

#### `think(state) → LLMDecision`
Builds the metrics-only user prompt via `_build_prompt(state)` (companies in shuffled order), **anonymises** it, constructs a two- or three-block system list (`role_instructions` + `rules.md` with `cache_control: ephemeral` + optional few-shot block), calls `client.messages.create()` with `tool_choice` forced to `submit_rag_decision`, retries up to `config.LLM_RETRIES` times on `ValidationError` (with defensive JSON-string coercion), **de-anonymises** the response, computes and accumulates the estimated call cost (warning if over `ANTHROPIC_SPEND_CAP_USD`), then logs the LLM call, step, and token usage.

#### `act(state) → None`
Prints the formatted report (LLM verdicts, Python cross-check, analyst narrative, client summary, and estimated cost), and unless dry-run: calls `log_rag_run()` to persist the audit rows, logs the act step and trace, calls `self._store.finalize(..., estimated_cost_usd=...)` to generate the LLM summary and tags, then calls `check_agreement_alert()` to surface any drift warning.

#### `run(period=None) → LLMDecision`
Orchestrates the full loop: `observe(period)` → `think()` → `act()`. Returns `LLMDecision` for optional downstream use (e.g. HITL review).

#### `_build_few_shot_block(overrides) → str | None`
Module-level helper. Formats recent analyst overrides into a "Recent Analyst Corrections" system block (agent verdict → analyst verdict + reasoning + confidence). Returns `None` when there are no overrides so the caller can skip the block. Company names are omitted (current-session aliases can't be linked to past real names).

### Prompt Formatting Functions

These are module-level private functions called inside `think()`.

#### `_fmt_stats(stats) → str`
Formats `StatisticalAssessment` as a multi-line text block with value, mean, σ bounds, range category and direction per metric per company.

#### `_fmt_changes(changes) → str`
Formats `PeriodChangeAssessment` as relative change % + category label per metric per company.

#### `_fmt_trend(trend) → str`
Formats `MarketTrendAssessment` as a one-line verdict per company showing both % changes.

#### `_build_prompt(state) → str`
Assembles the **user-message** portion of the prompt — metrics only. Rules have moved to the system prompt (Backlog #23). Three sections:
1. Market trend block
2. Statistical assessment block
3. Period change block

---

## `src/data/rag_audit.py`

Persists every agent run's LLM vs Python comparison to `data/rag_audit.db`. One row per company per run.

### Database schema: `rag_audit`

| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Auto-increment primary key |
| `logged_at` | TEXT | UTC ISO timestamp |
| `prod_period` | INTEGER | YYWW production period |
| `company` | TEXT | Company name |
| `llm_color` | TEXT | LLM's colour verdict |
| `python_color` | TEXT | Python RAG's colour verdict |
| `agreed` | INTEGER | 1 if verdicts match, 0 if not |
| `llm_justification` | TEXT | LLM's free-text justification |
| `python_justification` | TEXT | Python's rule-based justification |
| `llm_conditions` | TEXT | JSON: `{"c1": bool, "c2": bool, "c3": bool, "c4": bool}` |
| `python_conditions` | TEXT | JSON: `{"c1": bool, "c2": bool, "c3": bool, "c4": bool}` |

### Functions

#### `_ensure_db(conn) → None`
Runs the `CREATE TABLE IF NOT EXISTS` DDL on an open connection.

#### `log_rag_run(prod_period, llm_results, python_results, db_path) → None`
Persists one row per company. Each item in `llm_results` and `python_results` must be a dict with keys: `company`, `color`, `justification`, `conditions` (dict with `c1`–`c4` booleans).

```python
log_rag_run(
    prod_period=2619,
    llm_results=[{
        "company": "Babyfun",
        "color": "green",
        "justification": "All conditions met.",
        "conditions": {"c1": True, "c2": True, "c3": True, "c4": True},
    }],
    python_results=[{
        "company": "Babyfun",
        "color": "green",
        "justification": "All four conditions met.",
        "conditions": {"c1": True, "c2": True, "c3": True, "c4": True},
    }],
)
```

---

## `src/data/session_store.py`

Manages the three-tier logging databases for a single agent run.

### Database schemas

**`data/tags.db`** — `tags` table:
| Column | Description |
|---|---|
| `session_id` | Matches `sessions.session_id` |
| `tag` | Keyword tag string |
| `created_at` | UTC ISO timestamp |

**`data/session.db`** — `sessions` + `step_log` + `human_reviews` tables:
- `sessions`: one row per agent run (session_id, started/ended_at, prod_period, status, summary)
- `step_log`: one row per step (observe/think/act) with duration and result summary
- `human_reviews`: human analyst verdicts (see `human_feedback.py`)

**`data/traces.db`** — `trace_steps` + `llm_calls` + `token_usage` tables:
- `trace_steps`: full input/output JSON per step
- `llm_calls`: full (anonymised) prompt, response, token counts, and the `anon_mapping` per LLM call
- `token_usage`: per-run input / output / cache-read / cache-creation token counts and estimated cost

The `sessions` table also carries `review_duration_seconds` (HITL KPI) and `estimated_cost_usd` columns.

### Class: `SessionStore`

#### `__init__()`
Generates a 12-character hex `session_id`. Ensures all three databases and their tables exist (creates them if not). Runs idempotent `ALTER TABLE` migrations to add newer columns (`sessions.review_duration_seconds`, `sessions.estimated_cost_usd`, `llm_calls.anon_mapping`) and the `token_usage` table to databases created by older versions.

#### `start(prod_period) → str`
Inserts the session row into `sessions` with status `"running"`. Returns `session_id`. Called after `fetch_production_data()` so the `prod_period` is known.

#### `log_step(step_name, started_at, result_summary, status) → None`
Appends a row to `step_log`. Computes `duration_ms` from `started_at` to now. Called at the end of each observe/think/act step.

#### `log_trace(step_name, input_data, output_data, duration_ms) → None`
Appends a row to `trace_steps` with the full input and output dicts serialised as JSON.

#### `log_llm_call(step_name, model, prompt, response, input_tokens, output_tokens, duration_ms, anon_mapping=None) → None`
Appends a row to `llm_calls` with the full (anonymised) prompt and response text, token counts, duration, and the `anon_mapping` (stored as JSON) so the prompt can be reconstructed during debugging.

#### `log_token_usage(prod_period, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens, estimated_cost_usd) → None`
Persists one row per run to the `token_usage` table. Called by `agent.think()` so cost is recorded even if the run crashes before `finalize()`.

#### `finalize(state, llm_decision, client, estimated_cost_usd=0.0) → None`
Two actions at end-of-run:
1. Calls `_generate_summary()` — a cheap `claude-haiku` call that summarises the session in 2–3 sentences (max 150 tokens, temperature=0).
2. Calls `_generate_tags()` — deterministic, no LLM, produces keyword tags.

Updates `sessions.status` to `"completed"`, writes the summary and `estimated_cost_usd`. Inserts all tags into `tags`.

#### `fetch_token_usage_report() → dict` (module-level)
Aggregates the `token_usage` table across all sessions: total/average cost, cumulative token counts, and the 10 most recent rows. Returns zeroed totals if the table doesn't exist yet. Backs the `--usage` CLI report.

### Tag format examples

| Tag | Meaning |
|---|---|
| `period:2619` | This session covered production period 2619 |
| `babyfun:green` | Babyfun was assigned GREEN |
| `llm_python:babyfun:agreed` | LLM and Python agreed on Babyfun |
| `llm_python:happybaby:disagreed` | LLM and Python disagreed on Happybaby |
| `market_trend_failed:happybaby` | C2 failed for Happybaby |
| `stat_range_failed:babyfun` | C1 failed for Babyfun |
| `large_change:babyfun` | C3 failed for Babyfun (large relative change) |
| `data_share_failed:happybaby` | C4 failed for Happybaby |
| `outside:wrmsle:babyfun` | Babyfun's wrmsle was outside the 2σ band |
| `market:babyfun:follows` | Babyfun's market trend verdict was "follows" |

---

## `src/data/human_feedback.py`

Stores human analyst reviews of the agent's verdicts.

### Database schema: `human_reviews` (in `data/session.db`)

| Column | Type | Description |
|---|---|---|
| `session_id` | TEXT | Links to the agent session |
| `prod_period` | INTEGER | YYWW period reviewed |
| `company` | TEXT | Company name |
| `reviewed_at` | TEXT | UTC ISO timestamp |
| `reviewer_id` | TEXT | Analyst initials or username |
| `llm_color` | TEXT | LLM's verdict for reference |
| `python_color` | TEXT | Python RAG's verdict for reference |
| `human_color` | TEXT | Analyst's verdict |
| `agrees_with_llm` | INTEGER | 1 if human_color == llm_color |
| `agrees_with_python` | INTEGER | 1 if human_color == python_color |
| `override` | INTEGER | 1 if human_color != llm_color |
| `reasoning` | TEXT | Analyst's explanation (optional) |
| `confidence` | INTEGER | 1 (low) to 5 (high) |

### Functions

#### `_ensure_table(db_path) → None`
Creates `human_reviews` table and its indexes if they do not exist.

#### `log_human_review(session_id, prod_period, company, reviewer_id, llm_color, python_color, human_color, reasoning, confidence, db_path) → None`
Inserts one human review row. Computes `agrees_with_llm`, `agrees_with_python`, and `override` automatically from the colour values.

#### `fetch_recent_overrides(n=5, db_path) → list[dict]`
Returns the `n` most recent rows where `override = 1` (analyst changed the LLM verdict), newest first. Each dict has `prod_period`, `company`, `llm_color`, `human_color`, `reasoning`, `confidence`. This is the source of the few-shot calibration block built at agent start-up in `agent.py`.

#### `prompt_human_review(session_id, prod_period, llm_verdicts, python_verdicts, db_path, reviewer_id=None) → None`
Interactive CLI that walks the analyst through each company:
1. Uses `reviewer_id` if supplied (from `REVIEWER_ID` in `.env`), else prompts for it.
2. Shows LLM colour and Python cross-check per company.
3. Asks agree/disagree.
4. If disagree: prompts for a colour from the valid set `{green, yellow, special_yellow, red}` (re-prompts on invalid input).
5. Prompts for optional reasoning.
6. Prompts for confidence 1–5 (re-prompts on invalid input).
7. Calls `log_human_review()` and prints confirmation.
8. Records total review time to `sessions.review_duration_seconds` (analyst-review-time KPI).

---

## `src/data/leaderboard.py`

Builds the four-level MLOps leaderboard from all three databases.

### Pydantic Models

#### `ColourCount`
One colour's share of all verdicts: `color`, `count`, `pct`.

#### `AgreementStats`
LLM/Python agreement and (optionally) human/LLM and human/Python agreement rates, with totals and agreed counts. Human fields are `Optional` — present only when human reviews exist.

#### `ConditionFailure`
One condition's failure statistics: `condition` (label), `failures` (count), `rate` (%).

#### `Override`
One LLM→Human override direction: `from_color`, `to_color`, `count`.

#### `ColourLeaderboard`
Per-colour detail for one colour: `total_sessions` (company-verdicts assigned this colour), `llm_python_agreement_rate`, `human_llm_agreement_rate` (Optional), `top_failed_conditions`, `top_tags`, `recent_prod_periods`.

#### `AgentQuality`
`llm_stricter_than_python` (count), `llm_looser_than_python` (count), `condition_failure_rates` (overall).

#### `HumanValidation`
`sessions_reviewed`, `total_sessions`, `review_coverage_pct`, `human_llm_rate`, `human_python_rate`, `overrides`, `avg_confidence`.

#### `Leaderboard`
Top-level container: `generated_at`, `total_sessions` (distinct prod_periods), `colour_distribution`, `agreement`, `by_colour`, `agent_quality`, `human_validation`.

### Internal Helper Functions

| Function | What it does |
|---|---|
| `_rate(n, d)` | Safe percentage: `n/d*100`, returns 0.0 if d==0 |
| `_parse_conditions(json_str)` | Safely parses the JSON conditions column |
| `_audit_rows(audit_db)` | Fetches all rag_audit rows ordered by logged_at |
| `_human_rows(session_db)` | Fetches all human_reviews rows; returns [] on OperationalError (table may not exist yet) |
| `_tag_rows(tags_db)` | Fetches all tag rows |

### Level Builder Functions

#### `_build_colour_distribution(audit) → list[ColourCount]`
Counts `llm_color` occurrences across all audit rows, computes percentages.

#### `_build_agreement(audit, human) → AgreementStats`
Computes LLM/Python agreement from the `agreed` column. Computes human agreement from `agrees_with_llm` and `agrees_with_python` columns if human rows exist.

#### `_build_condition_failures(audit, subset) → list[ConditionFailure]`
Parses `llm_conditions` JSON for each row, counts False values per condition key (c1–c4), returns sorted by failure count descending.

#### `_build_colour_leaderboard(color, audit, human, tags) → ColourLeaderboard`
Filters audit and human rows to the given colour, computes per-colour agreement and top failing conditions, finds recent periods and common tags (period: tags excluded as noise).

#### `_build_agent_quality(audit) → AgentQuality`
Compares `_COLOR_RANK` of llm_color vs python_color for each row. Rank order: `green=0, yellow=1, special_yellow=2, red=3`. LLM stricter = LLM has higher rank (worse colour). LLM looser = LLM has lower rank (better colour).

#### `_build_human_validation(audit, human) → HumanValidation`
Counts distinct prod_periods reviewed vs total, computes agreement rates, builds override histogram, averages confidence scores.

#### `fetch_leaderboard(audit_db, session_db, tags_db) → Leaderboard`
Main public entry point. Loads all rows from all three databases, calls all level builders, assembles and returns the `Leaderboard` model.

```python
lb = fetch_leaderboard()
lb.total_sessions                            # 12  (distinct prod_periods run)
lb.agreement.llm_python_rate                 # 83.3  (% agreement)
lb.by_colour[0].color                        # "green"
lb.by_colour[0].total_sessions               # 18  (company-verdicts assigned green)
lb.human_validation.review_coverage_pct      # 25.0
```

---

## `src/agent/leaderboard_report.py`

Renders the `Leaderboard` model to stdout with progress bars and formatted sections.

### Functions

#### `_bar(pct, width) → str`
ASCII progress bar: `██████░░░░░░░░░░░░░░` (filled with █, empty with ░). Default width is 20 characters.

```python
_bar(75.0)  →  "███████████████░░░░░"
_bar(0.0)   →  "░░░░░░░░░░░░░░░░░░░░"
_bar(100.0) →  "████████████████████"
```

#### `_agreement_line(label, rate, agreed, total) → str`
Formats one agreement row: label, percentage, progress bar, and fraction. Returns "no data yet" if `rate is None`.

```
  LLM / Python                  83.3%  ████████████████░░░░  (10/12)
```

#### `print_leaderboard(lb) → None`
Main render function. Fetches the leaderboard if `lb` is not provided. Prints all four sections — handles the no-data case gracefully. Uses `_SYMBOL` dict to map colour names to emoji+label strings.

#### `print_usage_report() → None`
Renders the token-usage & cost report (from `fetch_token_usage_report()`): aggregate sessions/cost, average cost per session, cumulative token counts, and a table of the 10 most recent runs. A non-zero "Cache reads" figure indicates Haiku's prompt-cache threshold has been crossed. Backs `main.py --usage`.

---

## `src/agent/main.py`

CLI entry point. Parses arguments, runs the agent, and optionally triggers HITL, leaderboard, or rules refinement.

### Flags

| Flag | Action |
|---|---|
| _(none)_ | Run the agent for the current production period (or `RUN_PERIOD` from `.env`) |
| `--period YYWW` | Run the agent for a specific historical period |
| `--backfill-range START END` | Run the agent for every period in a YYWW range |
| `--review` | Run the agent, then prompt for human review (not supported with `--backfill-range`) |
| `--leaderboard` | Print the leaderboard and exit (no agent run) |
| `--refine-rules` | Run the rules governance cycle (no agent run) |
| `--usage` | Print the token-usage & cost report and exit (no agent run) |
| `--dry-run` | Run observe + think but skip all DB writes (combines with `--period` / `--backfill-range`) |
| `--model ID` | Override `config.MODEL` for this invocation (e.g. `claude-sonnet-4-6`) |

### Environment variable defaults

All flags have corresponding `.env` equivalents (`RUN_MODE`, `RUN_PERIOD`, `BACKFILL_START`, `BACKFILL_END`, `REVIEWER_ID`). CLI flags always take precedence. This allows `scripts/run_scheduled.py` to invoke `main()` with no arguments for a fully `.env`-driven scheduled run.

### `main() → None`

Dispatch order (highest priority first). `--model` is applied first if present, then `.env` defaults fill in any flag not passed on the CLI (CLI always wins):
1. `--leaderboard` → `print_leaderboard()`, return.
2. `--usage` → `print_usage_report()`, return.
3. `--refine-rules` → `run_refine_rules(reviewer_id)`, return.
4. `--backfill-range` → iterate `_periods_in_range()`, call `_run_single()` for each.
5. Default / `--period` / `--review` → `_run_single(period, review, reviewer_id, dry_run)`.

### `_run_single(period, review, reviewer_id, dry_run=False) → None`

Runs one full agent cycle. With `--review` (and not dry-run): extracts LLM and Python verdicts from the agent output and the most-recent `rag_audit` rows, then calls `prompt_human_review()`.

---

## `src/agent/refine_rules.py`

Rules governance cycle with human-in-the-loop sign-off (Backlog #24).

### Why this module exists

Three signals indicate that `rules.md` may have drifted from the intended logic:
1. **LLM/Python disagreements** — repeated condition-level mismatches between the LLM and Python engines suggest an ambiguous rule.
2. **Human analyst overrides** — direct evidence that the rules (as applied by the LLM) don't match the analyst's mental model.
3. **Systematic tag patterns** — repeated `*_failed:*` tags indicate conditions that fail more than expected, possibly because a threshold needs recalibration.

### Functions

#### `_gather_evidence(window) → dict`
Queries the most recent `window` distinct production periods from `rag_audit.db`, `session.db` (human_reviews), and `tags.db`. Returns a dict with keys: `periods`, `disagreements`, `human_overrides`, `tag_counts`, `total_audit_rows`.

#### `_generate_proposals(evidence, rules_text, client) → list[dict]`
Sends evidence + current `rules.md` to `claude-sonnet-4-6` (via tool_use for structured output). Returns a list of proposal dicts, each with: `rule_section`, `current_text`, `proposed_text`, `rationale`.

**Why Sonnet?** This is a synthesis/reasoning task — cross-referencing patterns across many rows and proposing coherent rule edits. Haiku is optimised for classification, not multi-document reasoning.

#### `_interactive_review(proposals, rules_text, reviewer_id) → tuple[str, list[dict]]`
Interactive CLI: for each proposal, the analyst types `a` (accept), `e` (edit), or `r` (reject). Applies accepted changes to `rules_text` in-place and returns `(updated_rules_text, accepted_amendments)`.

#### `_score_holdout(labels, result) → None`
Re-runs the deterministic Python RAG engine against every holdout label and populates `result` in-place with total scored, agreed count, agreement rate, per-colour counts, and per-condition (C1–C4) analyst-vs-Python agreement. Uses late imports to keep module load light.

#### `_shadow_backtest(audit_periods) → dict`
Scores the **current** rules against the analyst-labelled holdout set (`holdout.db` + `simulation.db`) after proposals are reviewed but before they are applied. Returns a dict with an `available` flag (False when holdout data is missing), agreement rate, and per-colour / per-condition breakdowns — a measured baseline for the analyst.

#### `_print_backtest_and_confirm(backtest, n_amendments) → bool`
Prints the shadow-backtest summary and asks the analyst to confirm before amendments are applied. Returns whether to proceed.

#### `_append_log_entry(accepted, periods, reviewer_id) → None`
Appends a structured Markdown entry to `docs/rules_refinement_log.md` recording what changed, why, when, and who approved it. Creates the file with a header if it does not exist.

#### `run_refine_rules(reviewer_id) → None`
Public entry point called by `main.py`. Orchestrates the full cycle: gather evidence → propose (Sonnet) → interactive review → **shadow backtest + confirm** → apply. Writes updated `rules.md` and appends to the refinement log.

| Config variable | Default | Meaning |
|---|---|---|
| `REFINE_RULES_WINDOW` | 26 | Periods to analyse (`config.REFINE_WINDOW`) |

---

## `src/data/rag_audit.py` — agreement alerting addition

In addition to `log_rag_run()`, this module now provides:

#### `check_agreement_alert(db_path, threshold, window) → bool`

Examines the `agreed` column for the most recent `window` rows. If the agreement rate is below `threshold`, prints a formatted warning and returns `True`.

Called automatically at the end of every `ModellingAgent.act()`. Can also be called standalone for monitoring checks.

| Config variable | Default | Meaning |
|---|---|---|
| `AGREEMENT_ALERT_THRESHOLD` | 0.70 | Minimum acceptable agreement fraction |
| `AGREEMENT_ALERT_WINDOW` | 10 | Number of most-recent rows to examine |

---

## `scripts/run_scheduled.py`

Thin wrapper for scheduled/automated runs (Backlog #22). Adds `src/` to `sys.path` and calls `agent.main.main()` directly. All configuration comes from `.env` — no CLI arguments needed.

```bash
# Typical weekly cron invocation:
python scripts/run_scheduled.py
```

See `scripts/cron_example.sh` for a production-ready bash wrapper with log rotation and error alerting.

---

## `scripts/cron_example.sh`

Annotated bash template showing how to invoke `run_scheduled.py` from cron, systemd, or any other scheduler. Includes:
- Path and venv configuration
- Environment variable injection
- Exit code capture
- Optional email/Slack alerting on failure
- Log file rotation (keeps last 30 log files)

---

## `src/agent/anonymise.py`

Per-session company-name anonymisation, applied at the LLM boundary. Real names are
replaced with random `AdjectiveAnimal` aliases (e.g. `AmberFalcon`) and company order is
randomised, before the prompt leaves the process; the mapping is reversed after the
response is parsed. Eliminates **name bias** (model priors about real brands) and
**position bias** (early-token over-weighting).

#### `build_anon_mapping(companies) → tuple[dict, list]`
Returns `({real_name: alias}, shuffled_companies)`. Aliases are drawn without replacement from fixed 26-adjective × 22-animal wordlists (572 unique pairs). Raises `ValueError` if there are more companies than available aliases.

#### `anonymise(text, mapping) → str`
Replaces every real name with its alias (longest name first to avoid substring shadowing).

#### `deanonymise(text, mapping) → str`
Reverse of `anonymise` — applied to the LLM's JSON response and narratives before any display or DB write (longest alias first).

---

## `src/data/holdout.py`

Ground-truth label store for the evaluation harness. Backs `data/holdout.db`, whose
`holdout_set` table stores analyst-labelled RAG verdicts plus the four condition flags
per (period, company).

| Function | What it does |
|---|---|
| `_ensure_db(db_path)` | Creates `holdout_set` (PK `(period, company)`) if absent |
| `save_holdout_label(period, company, analyst_color, condition_1..4, notes, db_path)` | `INSERT OR REPLACE` one label row |
| `already_labelled(period, company, db_path) → bool` | Whether a label already exists |
| `fetch_holdout_labels(db_path) → list[dict]` | All labels, ordered by period then company |

Storing the four condition flags alongside the colour lets the harness audit whether the agent's *condition* assessments match the analyst's, not just the final colour.

---

## `scripts/create_holdout_data.py`

Adds **2023–2024** synthetic rows to `data/simulation.db` — the historical window the
holdout labels refer to. Uses the same generator shape as `create_database.py` but a
different random seed (`2024`) so the holdout distribution differs from the 2025–2026
operational window. The 2024 rows are the ones labelled by `label_holdout.py`.

```bash
python scripts/create_holdout_data.py
```

---

## `scripts/label_holdout.py`

Interactive CLI for an analyst to assign ground-truth verdicts to the holdout periods.
For each (period, company) it displays the computed metrics (range categories, changes,
market trend) and prompts for the four condition outcomes, a colour (`g` / `y` / `sy` /
`r`), and optional notes, then calls `save_holdout_label()`. Skips already-labelled
rows so labelling can be resumed across sessions.

```bash
python scripts/label_holdout.py
```

---

## `scripts/evaluate.py`

Evaluation harness — measures the deterministic Python engine's **accuracy** against the
analyst ground-truth labels (independent of the LLM/Python agreement rate, which only
measures rule-fidelity).

#### `run_evaluation(verbose=False) → dict`
For each labelled (period, company): re-runs the Python RAG engine and compares its colour to `analyst_color`. Builds a confusion matrix, per-colour precision/recall/F1 (one-vs-rest), condition-level agreement (C1–C4), and — for any holdout rows also present in `rag_audit.db` — an LLM-vs-analyst comparison. Caches the pipeline per period.

#### `_print_report(results, verbose)` / `main()`
Renders the report (or emits JSON with `--json`). `--verbose` prints per-row disagreements.

```bash
python scripts/evaluate.py            # human-readable report
python scripts/evaluate.py --json     # machine-readable
python scripts/evaluate.py --verbose  # + per-row disagreements
```

Prerequisite pipeline: `create_database.py` → `create_holdout_data.py` → `label_holdout.py` → `evaluate.py`.
