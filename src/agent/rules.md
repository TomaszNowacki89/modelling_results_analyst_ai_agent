# Modelling Results Acceptance Rules

These rules define how the agent evaluates whether modelling results can be accepted
for a given production period. Each rule produces a structured verdict. The agent must
apply all rules and report the outcome of each before forming an overall recommendation.

---

## Rule 1 — Market Trend Alignment

**Purpose:** Determine whether the direction of change in modelled toy sales follows
the direction of change observed in the overall market (UK) between the previous and
current production period.

### Inputs

| Input | Source |
|---|---|
| `modelling_current` | `toys_sold` for the current production period (per company) |
| `modelling_previous` | `toys_sold` for the previous production period (per company) |
| `market_current` | `toys_sold` in `market_trend` for the current production period |
| `market_previous` | `toys_sold` in `market_trend` for the previous production period |

### Calculations

```
modelling_change (%) = (modelling_current - modelling_previous) / modelling_previous × 100
market_change    (%) = (market_current    - market_previous)    / market_previous    × 100
```

### Classification Logic

Evaluate **both** changes independently first:

1. If `|modelling_change| <= 5%` **and** `|market_change| <= 5%` → verdict is **stable**
2. Otherwise, compare directions:
   - If both changes are positive **or** both are negative → verdict is **follows**
   - If the changes have opposite signs → verdict is **not_follows**

> **Note:** If the market change is within ±5% but the modelling change is not (or
> vice versa), do not apply the stable verdict — proceed to direction comparison.
> Stable requires **both** to be within the ±5% band.

### Verdicts

| Verdict | Meaning |
|---|---|
| `stable` | Both modelling and market changed by ≤ ±5% — no meaningful trend to follow |
| `follows` | Modelling and market moved in the same direction (both up or both down) |
| `not_follows` | Modelling and market moved in opposite directions — flag for review |

### Acceptance Guidance

| Verdict | Recommendation |
|---|---|
| `stable` | Accept — no trend deviation |
| `follows` | Accept — modelling is consistent with market movement |
| `not_follows` | **Do not accept automatically** — escalate for manual review |

### Example

> Market went up 8% (outside stable band). Modelling went down 3%.
> Directions are opposite → verdict: **not_follows**.

> Market went up 3% and modelling went up 4%.
> Both within ±5% → verdict: **stable**.

> Market went up 12% and modelling went up 9%.
> Both outside ±5% band, same direction → verdict: **follows**.

---

## Rule 2 — Statistical Range Assessment

**Purpose:** Evaluate each model quality metric for the current production period
against the statistical baseline computed from the last **26 weeks** (configurable).
Use the labels produced by `fetch_statistical_assessment(weeks=26)` from
`src/data/stats.py`.

### Inputs

For each company, for each metric (`toys_sold`, `wrmsle`, `input_data_share`,
`wpse`, `wpse_total`), the `StatisticalAssessment` provides:

| Field | Description |
|---|---|
| `range_category` | `range_1` / `range_2` / `outside` |
| `direction` | `positive` / `negative` / `stable` |
| `mean`, `std_dev` | Baseline statistics from the last 26 weeks |
| `range_1_lower/upper` | mean ± 1σ |
| `range_2_lower/upper` | mean ± 2σ |

### Classification Logic

Apply the following assessment to each metric independently:

| `range_category` | `direction` | Assessment |
|---|---|---|
| `range_1` | `stable` | **Normal** — value is typical |
| `range_1` | `positive` or `negative` | **Normal** — within expected variation |
| `range_2` | `positive` | **Elevated** — above typical range, monitor |
| `range_2` | `negative` | **Suppressed** — below typical range, monitor |
| `outside` | `positive` | **Anomaly high** — significantly above baseline, flag |
| `outside` | `negative` | **Anomaly low** — significantly below baseline, flag |

### Metric-specific Interpretation

| Metric | High is... | Low is... |
|---|---|---|
| `toys_sold` | Expected near seasonal peaks | Unexpected outside troughs |
| `wrmsle` | Worse (higher error) — flag if `outside`/`positive` | Better than usual |
| `input_data_share` | Good | Flag if `range_2`/`negative` or `outside`/`negative` |
| `wpse` | Over-prediction bias | Under-prediction bias |
| `wpse_total` | Systematic over-prediction | Systematic under-prediction |

### Acceptance Guidance

| Outcome | Recommendation |
|---|---|
| All metrics `range_1` | Accept |
| Any metric `range_2` | Accept with note |
| Any metric `outside` on `wrmsle`, `wpse`, or `wpse_total` | **Do not accept automatically** — escalate |
| `input_data_share` `outside`/`negative` | **Do not accept automatically** — data quality risk |

---

## Rule 3 — Period-on-Period Relative Change

**Purpose:** Quantify how much each metric changed between the previous and current
production period. Produces a `ChangeCategory` label per metric per company.

### Inputs

For each metric, use the values from `ModellingResult` in `ProductionData`
(`src/data/db_fetcher.py`):

| Input | Field |
|---|---|
| Current value | `prod_period_<metric>` |
| Previous value | `previous_period_<metric>` |

### Calculation

```
relative_change (%) = (current - previous) / |previous| × 100
```

### Change Categories (Pydantic Enum: `ChangeCategory`)

| Label | Condition |
|---|---|
| `large_positive` | change > +50% |
| `considerable_positive` | +30% < change ≤ +50% |
| `medium_positive` | +15% < change ≤ +30% |
| `small` | −15% ≤ change ≤ +15% |
| `medium_negative` | −30% ≤ change < −15% |
| `considerable_negative` | −50% ≤ change < −30% |
| `large_negative` | change < −50% |

### Structured Output

The result is a `PeriodChangeAssessment` Pydantic model (defined in
`src/data/change.py`) with one `MetricChange` per metric per company:

```
PeriodChangeAssessment
  └── assessments: list[CompanyChange]
        ├── company: str
        ├── period: int
        ├── toys_sold:        MetricChange
        ├── wrmsle:           MetricChange
        ├── input_data_share: MetricChange
        ├── wpse:             MetricChange
        └── wpse_total:       MetricChange

MetricChange
  ├── current_value:   float
  ├── previous_value:  float
  ├── relative_change: float   (percentage, rounded to 2 dp)
  └── category:        ChangeCategory
```

### Acceptance Guidance

| Outcome | Recommendation |
|---|---|
| All metrics `small` | Accept — stable run |
| `toys_sold` `large_positive` or `large_negative` | Expected near seasonal peaks — cross-check Rule 1 |
| `wrmsle` `large_positive` or `considerable_positive` | **Flag** — error deteriorated sharply |
| `wpse` or `wpse_total` `large_positive` or `large_negative` | **Flag** — bias shifted significantly |
| `input_data_share` any negative category | **Flag** — data availability dropped |

---

## Rule 4 — Rule Priority and Overall Verdict

**Purpose:** Define how the verdicts from Rules 1–3 are combined into a single
overall recommendation.

### Priority Order

```
Rule 1  (highest priority — market trend alignment)
   │
   ├── if not_follows → overall verdict is REJECT regardless of Rules 2 and 3
   │
Rules 2 and 3  (equal weight, subordinate to Rule 1)
   │
   └── if any escalation flag from Rule 2 or Rule 3 → overall verdict is REVIEW
```

### Combination Logic

| Rule 1 verdict | Rules 2 & 3 outcome | Overall verdict |
|---|---|---|
| `not_follows` | any | **REJECT** — do not accept, escalate immediately |
| `follows` or `stable` | all clear | **ACCEPT** |
| `follows` or `stable` | accept with note(s) | **ACCEPT WITH NOTES** |
| `follows` or `stable` | any escalation flag | **REVIEW** — manual check required |

### Definitions

- **ACCEPT** — modelling results are consistent with expectations; no action needed
- **ACCEPT WITH NOTES** — results are broadly acceptable but analyst should review flagged metrics
- **REVIEW** — at least one metric is outside normal range or changed sharply; do not publish without manual sign-off
- **REJECT** — modelling results contradict the market direction; results must not be accepted

### Agent Output Requirements

The agent must state:
1. The Rule 1 verdict and the percentage changes that produced it
2. The Rule 2 assessment for each metric (range category + direction label)
3. The Rule 3 change category for each metric
4. The overall verdict with a one-sentence justification

---

## RAG Status Rules

**Purpose:** Combine the outputs of Rules 1–4 into a single traffic-light colour
(`GREEN`, `YELLOW`, `SPECIAL_YELLOW`, `RED`) per company, per production period.
The RAG system is implemented in `src/agent/rag.py`.

---

### The Four RAG Conditions

Each condition is evaluated independently and marked **met** or **not met**.

#### Condition 1 — Statistical Range

**Met when** all model quality metrics (`wrmsle`, `input_data_share`, `wpse`,
`wpse_total`) have `range_category = range_1` in the `StatisticalAssessment`.

**Partially met (modified by Condition 4):** if any metric is in `range_2`,
the condition is still considered met provided Condition 4 justifies the deviation
(see below). Metrics at `outside` are never justified — Condition 1 is **not met**.

#### Condition 2 — Market Trend Alignment

**Met when** the Rule 1 verdict is `follows` or `stable`.
**Not met when** the Rule 1 verdict is `not_follows`.

#### Condition 3 — Relative Change Magnitude

**Met when** no metric has a `ChangeCategory` of `large_positive` or `large_negative`
in the `PeriodChangeAssessment`.

**Exception (green override):** if Condition 3 is the *only* failing condition AND
Conditions 1, 2, and 4 are all "very well met" (all metrics in `range_1` AND market
verdict is `follows`), the overall colour is still **GREEN**.

#### Condition 4 — Input Data Share Context

Evaluates whether the level of `input_data_share` explains any `range_2` deviations
seen in Condition 1.

| `input_data_share` | Justifies |
|---|---|
| ≥ 0.75 | Metrics in `range_2` / `positive` side |
| ≤ 0.35 | Metrics in `range_2` / `negative` side |
| Between 0.35 and 0.75 | No `range_2` deviations justified |

**Met when:**
- There are no `range_2` deviations (Condition 1 is clean — Condition 4 is trivially met), OR
- `input_data_share ≥ 0.75` and all `range_2` deviations are on the `positive` side, OR
- `input_data_share ≤ 0.35` and all `range_2` deviations are on the `negative` side.

**Not met when** `range_2` deviations exist but the data share level does not justify
their direction.

---

### RAG Colour Assignment

Let `N` = number of conditions not met (0–4).

| Conditions not met | Pattern | Colour |
|---|---|---|
| 0 | — | **GREEN** |
| 1 (Condition 3 only, others very well met) | green override | **GREEN** |
| 1 (any other) | — | **GREEN** (with note) |
| 2 | any | **YELLOW** |
| 3 | Condition 2 is the one that IS met | **SPECIAL YELLOW** |
| 3 | Condition 2 is among those NOT met | **RED** |
| 4 | all failing | **RED** |

### Colour Definitions

| Colour | Meaning |
|---|---|
| **GREEN** | Results are within normal expectations; safe to accept |
| **GREEN (with note)** | One minor condition unmet; acceptable but worth logging |
| **YELLOW** | Two conditions unmet; analyst review recommended before acceptance |
| **SPECIAL YELLOW** | Market trend is aligned but statistical quality and data are poor; do not reject outright but escalate for review — the market signal provides some confidence |
| **RED** | Three or more conditions unmet including market trend; do not accept without full manual review |

---

### Structured Output (`src/agent/rag.py`)

```
RAGResult
  ├── company:                   str
  ├── prod_period:               int
  ├── stat_range_condition:      ConditionStatus   # Condition 1
  ├── market_trend_condition:    ConditionStatus   # Condition 2
  ├── relative_change_condition: ConditionStatus   # Condition 3
  ├── data_share_condition:      ConditionStatus   # Condition 4
  ├── conditions_not_met:        int
  ├── color:                     RAGColor
  └── justification:             str

ConditionStatus
  ├── met:    bool
  └── reason: str

RAGColor (enum): green | yellow | special_yellow | red
```

---

*End of rules.*
