# Central configuration — single source of truth for model IDs, pricing, and tuning parameters.
# Import from here rather than hard-coding values in individual modules.

# Primary agent model: Haiku 4.5 is fast and cost-efficient for structured-output RAG verdicts.
MODEL = "claude-haiku-4-5-20251001"

# Summary generation (cheap one-paragraph call at the end of each session).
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

# Approximate token pricing for MODEL (USD per million tokens).
# Last verified: 2026-06 — check platform.claude.com/docs/en/pricing before quoting costs.
COST_LAST_VERIFIED = "2026-06"
COST_INPUT_PER_MTOK = 1.00
COST_OUTPUT_PER_MTOK = 5.00
COST_CACHE_READ_PER_MTOK = 0.10  # cache-read tokens billed at ~10% of input rate
COST_CACHE_WRITE_PER_MTOK = 1.25  # cache-write tokens billed at 1.25× input rate
