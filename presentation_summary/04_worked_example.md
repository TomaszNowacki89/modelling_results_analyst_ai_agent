# A Fully Worked Example — One Real Run, End to End

> **Source file 4 of 4.** A single production period traced through the entire pipeline
> with **real numbers** computed from the project's `simulation.db`. Every metric,
> range, and condition outcome below is the actual output of the deterministic engine
> for period **2307**. Use this as the concrete anchor for the deep-dive — it makes the
> abstract rules in files 1–3 click.
>
> *(The metric values and the Python RAG verdicts are real. The two free-text narratives
> at the end are illustrative of what the LLM writes — they are marked as such, since
> generating them requires a live model call.)*

---

## The setup

- **Production period:** `2307` (2023, ISO week 07). Previous period: `2306`.
- **Companies:** Babyfun, Happybaby.
- **UK market this period:** 97,438 → 90,766 units = **−6.85%** (the whole market is
  cooling this week).

The question the agent answers: *for each company, are this week's modelling results
healthy enough to accept?*

---

## Step 1 — OBSERVE (pure Python, no LLM)

### 1a. Raw data pulled from the database

| Company | Modelled toys_sold (prev → cur) | Direction |
|---|---|---|
| Babyfun | 254 → 209 | down −17.7% |
| Happybaby | 324 → 272 | down −16.1% |
| UK market | 97,438 → 90,766 | down −6.85% |

Both companies' models predict a drop — and so did the market. That's the first thing
the engine checks.

### 1b. Market-trend alignment (Rule 1 / C2)

```
market_change = -6.85%
Babyfun   modelling -17.7%  vs market -6.85%  → both negative → FOLLOWS
Happybaby modelling -16.1%  vs market -6.85%  → both negative → FOLLOWS
```

Both companies **follow** the market direction. Neither is contradicting the market, so
C2 (market trend) will be **met** for both — hold that thought, it becomes decisive for
Happybaby.

### 1c. Statistical baseline (26-week mean ± σ) and range classification

Only the four **quality** metrics drive the decision (`toys_sold` is a business output,
not a quality signal, so it's excluded from C1).

**Babyfun**

| Metric | Value | 26-wk mean | 1σ band | 2σ band | Range | Dir |
|---|---|---|---|---|---|---|
| wrmsle | 0.1399 | 0.1782 | [0.153, 0.204] | [0.127, 0.229] | **range_2** | negative |
| input_data_share | 0.8839 | 0.8897 | [0.864, 0.915] | [0.838, 0.941] | range_1 | stable |
| wpse | 0.1107 | 0.0094 | [−0.119, 0.138] | [−0.248, 0.267] | range_1 | positive |
| wpse_total | 0.0898 | −0.0314 | [−0.132, 0.069] | [−0.232, 0.169] | **range_2** | positive |

**Happybaby**

| Metric | Value | 26-wk mean | 1σ band | 2σ band | Range | Dir |
|---|---|---|---|---|---|---|
| wrmsle | 0.1167 | 0.1939 | [0.170, 0.218] | [0.145, 0.242] | **outside** | negative |
| input_data_share | 0.8625 | 0.8986 | [0.875, 0.922] | [0.851, 0.947] | **range_2** | stable |
| wpse | 0.0299 | 0.0172 | [−0.089, 0.123] | [−0.194, 0.229] | range_1 | stable |
| wpse_total | −0.1063 | 0.0503 | [−0.030, 0.131] | [−0.110, 0.211] | **range_2** | negative |

The tell-tale difference: Babyfun's worst metric is only `range_2` (mild), while
Happybaby's `wrmsle` is **`outside`** the 2σ band — a hard anomaly with no exception path.

### 1d. Period-on-period change (Rule 3 / C3)

Large = a swing beyond ±50% week-on-week.

| Metric | Babyfun | Happybaby |
|---|---|---|
| wrmsle | −4.6% (small) | −30.2% (considerable_negative) |
| input_data_share | +0.2% (small) | −1.6% (small) |
| wpse | −24.0% (medium_negative) | **+273.8% (large_positive)** |
| wpse_total | −29.5% (medium_negative) | **−337.3% (large_negative)** |

Babyfun has no large swings. Happybaby's bias metrics (`wpse`, `wpse_total`) swung
violently — both are "large", so C3 will fail for Happybaby.

---

## Step 2 — THINK (the LLM applies the rules)

The LLM receives the three blocks above (with company names anonymised to random aliases
and in randomised order) plus `rules.md`, and returns a structured verdict. The
deterministic Python engine evaluates the same four conditions in parallel as a silent
cross-check. Here is what that condition evaluation produces:

### Babyfun → 🟢 GREEN (0 conditions unmet)

| Condition | Met? | Why (actual engine reason) |
|---|---|---|
| C1 statistical range | ✅ | "range_2 deviations present but justified by data share context (Condition 4)." |
| C2 market trend | ✅ | "Market trend 'follows' (modelling −17.7%, market −6.8%)." |
| C3 relative change | ✅ | "No large relative changes detected." |
| C4 data-share context | ✅ | "input_data_share=0.884 (≥0.75) justifies range_2 positive deviations." |

No `outside` metrics, no large swings, direction follows the market, and the mild
`range_2` deviations are covered by a healthy data-share level. **Zero conditions unmet →
GREEN.** Safe to accept.

### Happybaby → 🟡 SPECIAL YELLOW (3 conditions unmet, but C2 is met)

| Condition | Met? | Why (actual engine reason) |
|---|---|---|
| C1 statistical range | ❌ | "Metrics outside range_2 boundary: wrmsle." |
| C2 market trend | ✅ | "Market trend 'follows' (modelling −16.1%, market −6.8%)." |
| C3 relative change | ❌ | "Large relative changes on: wpse, wpse_total." |
| C4 data-share context | ❌ | "range_2 negative on input_data_share, wpse_total but input_data_share=0.863 > 0.35." |

Three conditions fail — but **the one that holds is C2 (market trend)**. That is exactly
the situation SPECIAL YELLOW is designed for:

```
3 conditions unmet AND C2 (market trend) IS met   →  SPECIAL YELLOW
3 conditions unmet AND C2 is among those unmet     →  RED
```

The model's numbers are shaky (an out-of-band error metric and wild bias swings), **but
it still moved in the same direction as the market** — so it is not simply broken. The
engine withholds a RED and instead escalates for review while giving weight to the market
signal. Had Happybaby *also* contradicted the market (C2 unmet), the same three failures
would have produced **RED**.

> **This single contrast is the best one-slide argument for the whole design:** two
> companies, same week, same market — one clean GREEN, one nuanced SPECIAL YELLOW — and
> the colour is fully explained by four inspectable, logged conditions rather than a
> black-box hunch.

---

## Step 3 — ACT (report, cross-check, log)

The run prints the report, logs one `rag_audit` row per company (LLM colour vs Python
colour + all four conditions), writes tags, generates a cheap summary, and fires a drift
alert if recent agreement has dropped.

**Deterministic tags written for this run (Tier 1, `tags.db`):**

```
period:2307
babyfun:green          happybaby:special_yellow
market:babyfun:follows market:happybaby:follows
outside:wrmsle:happybaby            ← Happybaby's wrmsle breached the 2σ band
large_change:happybaby              ← C3 failed for Happybaby
data_share_failed:happybaby         ← C4 failed for Happybaby
llm_python:babyfun:agreed           ← LLM and Python matched on Babyfun
llm_python:happybaby:agreed         ← …and on Happybaby
```

Those tags alone let you later answer questions like *"show every week where Happybaby's
wrmsle went out of band"* at near-zero query cost — without opening a single full trace.

### The narratives the LLM adds *(illustrative — real wording varies per run)*

> **Analyst narrative:** "Period 2307. The UK market declined ~6.9% and both companies'
> models tracked that decline, so market alignment holds throughout. Babyfun is healthy:
> its only deviations are mild and consistent with its data-share level, and there were no
> sharp week-on-week moves — GREEN. Happybaby is the concern: its error metric fell
> outside the normal 2σ band and its bias metrics swung sharply week-on-week, none of
> which its data-share level justifies. Because it still followed the market direction it
> is not rejected outright, but it should not be published without analyst review —
> SPECIAL YELLOW."

> **Client summary (jargon-free):** "This week the overall toy market softened, and the
> forecasts for both brands moved down in step with it. For the first brand, performance
> looked stable and in line with what we normally see. For the second brand, a few
> figures behaved unusually this week even though the overall direction still matched the
> market, so our team is taking a closer look before these numbers are relied upon."

---

## What this example demonstrates (for the talk)

1. **The four conditions are legible.** Every colour reduces to four booleans, each with a
   printed reason — no hand-waving.
2. **C1↔C4 coupling in action.** Babyfun's `range_2` deviations were *justified* by a
   healthy data-share level; Happybaby's were not. Same range category, different verdict,
   for a stated reason.
3. **Why SPECIAL YELLOW exists.** Three failures but an aligned market → escalate, don't
   reject. The market signal buys the model the benefit of the doubt.
4. **LLM and Python agreed here.** That agreement is logged; a *disagreement* would have
   been the interesting alert. Agreement measures rule-fidelity — correctness is measured
   separately by the holdout evaluation (file 3, Part C).
5. **Everything is queryable afterwards** via cheap tags before you ever touch a full
   trace.

*(Reproduce this yourself: `python agent/main.py --period 2307` for the full run, or the
deterministic portion offline with no API key via the observe-phase functions.)*
