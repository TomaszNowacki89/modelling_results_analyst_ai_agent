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

# ── Skills layer (development plan §1.5, decisions D4/D5) ──────────────────
# Master switch for the Phase 2 agentic tool loop in think().  Phase 1 ships
# with the loop not yet implemented, and per decision D5 the scheduled weekly
# run keeps skills OFF until segmented leaderboard data builds confidence.
# The CLI --skill runner works regardless of this flag (it never calls the LLM).
SKILLS_ENABLED = False

# Maximum number of skill-calling turns think() may take before the runner
# forces a final submit_rag_decision call (decision D4).  Bounds both cost
# and run-to-run variance of the investigation loop.
SKILL_MAX_TURNS = 5

# Explicit allowlist of non-read-only skill names (e.g. future delivery
# skills that post messages).  Empty = every write-capable skill is refused.
# Read-only skills never need to be listed here.
SKILL_ALLOW_WRITE: list[str] = []

# Approximate token pricing for MODEL (USD per million tokens).
# Last verified: 2026-06 — check platform.claude.com/docs/en/pricing before quoting costs.
COST_LAST_VERIFIED = "2026-06"
COST_INPUT_PER_MTOK = 1.00
COST_OUTPUT_PER_MTOK = 5.00
COST_CACHE_READ_PER_MTOK = 0.10  # cache-read tokens billed at ~10% of input rate
COST_CACHE_WRITE_PER_MTOK = 1.25  # cache-write tokens billed at 1.25× input rate
