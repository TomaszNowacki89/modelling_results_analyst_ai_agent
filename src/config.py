# Central configuration — single source of truth for model IDs, pricing, and tuning parameters.
# Import from here rather than hard-coding values in individual modules.

# Primary interpretation model for think() — Sonnet per decision D2: the
# Phase 2 investigation loop (multi-turn tool use + structured verdicts)
# needs stronger reasoning and more reliable structured output than Haiku,
# which proved shaky at returning stable tool-input schemas.
# Side benefit: Sonnet's prompt-cache activation minimum is 1,024 tokens
# (vs Haiku's 4,096), so the ~2,600-token rules.md system block now
# actually caches within a session's retry/tool loop.
THINK_MODEL = "claude-sonnet-4-6"

# Summary generation stays on Haiku (cheap one-paragraph call per session).
SUMMARY_MODEL = "claude-haiku-4-5-20251001"
SUMMARY_TOKENS = 150

# Rules refinement: Sonnet is used here because synthesising evidence across
# dozens of sessions requires multi-step reasoning that Haiku cannot reliably do.
REFINE_MODEL = "claude-sonnet-4-6"

# Number of most-recent production periods analysed during rules refinement.
REFINE_WINDOW = 26

# Number of historical weeks used to build the statistical baseline.
# 26 weeks = one full half-year, capturing both seasonal peaks.
STAT_WEEKS = 26

# Retries on schema-validation failure before raising.
LLM_RETRIES = 5

# Temperature=0 minimises run-to-run variance for a fixed prompt.
# Note: this is not a strict determinism guarantee — identical inputs can
# still occasionally produce different narrative wording.
LLM_TEMPERATURE = 0

# ── Skills layer (development plan §1.5, decisions D4/D5) ──────────────────
# Master switch for the agentic tool loop in think().  Per decision D5 the
# scheduled weekly run keeps skills OFF by default until segmented
# leaderboard data builds confidence; enable per-run with --skills (or flip
# this constant once trusted).  The CLI --skill runner works regardless of
# this flag (it never calls the LLM).
SKILLS_ENABLED = False

# Maximum number of skill-calling turns think() may take before the runner
# forces a final submit_rag_decision call (decision D4).  Bounds both cost
# and run-to-run variance of the investigation loop.
SKILL_MAX_TURNS = 5

# Explicit allowlist of non-read-only skill names (e.g. future delivery
# skills that post messages).  Empty = every write-capable skill is refused.
# Read-only skills never need to be listed here.
SKILL_ALLOW_WRITE: list[str] = []

# ── Per-model token pricing (USD per million tokens) ───────────────────────
# The D2 model split (Sonnet for think(), Haiku for the summary) means one
# flat set of COST_* constants can no longer describe both calls — pricing
# is now a per-model table, and cost computation looks up rates by the model
# that actually served the call.  Multipliers follow the standard billing
# rules: cache reads ≈ 10% of the input rate, 5-minute-TTL cache writes are
# 1.25× the input rate.
# Last verified: 2026-08 — check platform.claude.com/docs/en/pricing before quoting costs.
COST_LAST_VERIFIED = "2026-08"
MODEL_PRICING: dict[str, dict[str, float]] = {
    "claude-sonnet-4-6": {
        "input": 3.00,
        "output": 15.00,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "claude-haiku-4-5-20251001": {
        "input": 1.00,
        "output": 5.00,
        "cache_read": 0.10,
        "cache_write": 1.25,
    },
}

# Fallback rates for a model missing from MODEL_PRICING (e.g. a one-off
# --model override): the most expensive known entry, so estimated cost
# errs high rather than silently under-reporting spend.
_FALLBACK_PRICING = MODEL_PRICING["claude-sonnet-4-6"]


def compute_call_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
) -> float:
    """Estimate the USD cost of one LLM call, priced by the model that ran it.

    ``input_tokens`` must be the NON-cached portion (total input minus
    cache reads) — the same convention the previous inline computation in
    ``agent.think()`` used.  Cache-read and cache-creation tokens are billed
    at their own per-model rates.
    """
    rates = MODEL_PRICING.get(model, _FALLBACK_PRICING)
    return (
        input_tokens * rates["input"] / 1_000_000
        + output_tokens * rates["output"] / 1_000_000
        + cache_read_tokens * rates["cache_read"] / 1_000_000
        + cache_creation_tokens * rates["cache_write"] / 1_000_000
    )
