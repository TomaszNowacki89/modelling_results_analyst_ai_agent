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

*Further rules will be appended below as they are defined.*
