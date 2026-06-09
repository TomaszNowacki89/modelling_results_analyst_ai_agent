"""
Core Observe → Think → Act agent for weekly modelling results review.

Architecture
------------
The agent follows the classic ReAct loop, but with all computation
pre-done in Python before the LLM is ever called:

  1. **Observe** — Pure Python: fetch DB data, compute stats, changes,
     market trend, and a deterministic Python RAG verdict.
  2. **Think**   — LLM (Haiku): receives all pre-computed metrics plus the
     ``rules.md`` document; returns a structured JSON verdict.
  3. **Act**     — Display results, write audit log, finalize session.

Separation of concerns: the Python RAG (``rag.py``) is a *silent
cross-check*, not the primary decision-maker.  The LLM verdict is what
gets displayed and logged; the Python verdict appears alongside it so
analysts can spot systematic LLM drift over time.

Three-tier logging (managed by ``SessionStore``):
  Tier 1  tags.db    — deterministic keyword tags, O(1) lookup
  Tier 2  session.db — LLM-written one-paragraph summary per session
  Tier 3  traces.db  — full prompt / response payloads for debugging

LLM structured output
---------------------
Anthropic tool use with a forced ``tool_choice`` is used for structured
outputs: the model must call the ``submit_rag_decision`` tool, whose
``input_schema`` is derived from the ``LLMDecision`` Pydantic model,
guaranteeing a schema-valid response.  A retry loop re-attempts on
``ValidationError`` for additional robustness.
"""

import os
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError, field_validator, model_validator

import config
from agent.anonymise import anonymise, build_anon_mapping, deanonymise
from agent.rag import RAGAssessment, RAGColor, compute_rag
from data.change import PeriodChangeAssessment, compute_period_change
from data.db_fetcher import ProductionData, fetch_production_data
from data.human_feedback import fetch_recent_overrides
from data.rag_audit import check_agreement_alert, log_rag_run
from data.session_store import SessionStore, _now
from data.stats import StatisticalAssessment, fetch_statistical_assessment
from data.trend import MarketTrendAssessment, compute_market_trend

# Load environment variables from .env file
load_dotenv()

# Path to the business rules document that the LLM reads every run.
# Storing rules in Markdown (rather than hard-coding in the prompt) makes
# them editable by non-engineers without touching Python source.
_RULES_PATH = Path(__file__).parent / "rules.md"

# Display symbols for each RAG colour used when printing to the terminal.
_RAG_SYMBOL = {
    RAGColor.green: "🟢 GREEN",
    RAGColor.yellow: "🟡 YELLOW",
    RAGColor.special_yellow: "🟡 SPECIAL YELLOW",
    RAGColor.red: "🔴 RED",
}


# ------------------------------------------------------------------
# Structured output models for the LLM decision
# ------------------------------------------------------------------


class LLMConditions(BaseModel):
    """Boolean flags for each of the four RAG conditions, as assessed by the LLM.

    The LLM must evaluate every condition even if it doesn't change the
    final colour; this forces it to reason through each rule explicitly
    rather than pattern-matching to an output label.

    Attributes
    ----------
    condition_1_stat_range_met :
        True if all quality metrics fall within the 2-sigma statistical range
        (possibly justified by Condition 4 data share context).
    condition_2_market_trend_met :
        True if the model's week-on-week direction matches the UK market
        direction (or both sides are in a "stable" band ≤ 5 %).
    condition_3_relative_change_met :
        True if no metric has a >50 % week-on-week relative change
        (with a green-override exception when all other conditions are met).
    condition_4_data_share_met :
        True if the input_data_share value provides valid context for any
        range_2 deviations found in Condition 1.
    """

    condition_1_stat_range_met: bool
    condition_2_market_trend_met: bool
    condition_3_relative_change_met: bool
    condition_4_data_share_met: bool


class LLMCompanyVerdict(BaseModel):
    """Full RAG verdict for one company, produced by the LLM.

    Attributes
    ----------
    company :
        Company name exactly as it appears in the database.  During
        ``think()``, aliases are used in the prompt; ``act()`` always
        reads deanonymised real names from this field.
    conditions :
        Condition-by-condition boolean breakdown.
    color :
        Final RAG colour assigned by the LLM.
    justification :
        One-sentence plain-English explanation of the colour decision.
    """

    company: str
    conditions: LLMConditions
    color: RAGColor
    justification: str


class LLMDecision(BaseModel):
    """Top-level structured output returned by the LLM for one run.

    Attributes
    ----------
    verdicts :
        One ``LLMCompanyVerdict`` per company in the production data.
    narrative :
        Multi-sentence analyst narrative covering market trend, statistical
        health, period-on-period changes, data quality, and final verdict.
        Written for an internal analyst audience.
    client_narrative :
        3-5 sentence plain-English summary written for an external client
        with no modelling background. Must avoid all technical terms
        (metric names, sigma bands, condition numbers, RAG colour labels).
        Covers what the model's performance looks like this week, whether
        anything notable has changed, and what the client should be aware of.
    """

    verdicts: list[LLMCompanyVerdict]
    narrative: str = ""
    client_narrative: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_stringified_input(cls, data: object) -> object:
        import json

        if not isinstance(data, dict):
            return data

        # LLM packed everything (verdicts + narratives) into the verdicts key
        # as a stringified dict. Parse and merge at the top level.
        if isinstance(data.get("verdicts"), str) and (
            "narrative" not in data or "client_narrative" not in data
        ):
            try:
                parsed = json.loads(data["verdicts"])
                if isinstance(parsed, dict):
                    merged = {**data, **parsed}
                    merged.pop("verdicts", None)
                    return merged
            except Exception:
                pass

        return data

    @field_validator("verdicts", mode="before")
    @classmethod
    def _parse_verdicts_string(cls, v: object) -> object:
        import json

        if isinstance(v, str):
            return json.loads(v)
        return v


# ------------------------------------------------------------------
# Agent state
# ------------------------------------------------------------------


@dataclass
class AgentState:
    """Carries all data between the three agent phases (observe / think / act).

    Using a dataclass (rather than passing individual arguments) means we
    can add new pre-computed fields without changing method signatures, and
    the ``think`` step can read anything ``observe`` computed without
    coupling them tightly.

    Attributes
    ----------
    data :
        Raw production data fetched from simulation.db.
    stats :
        Statistical baseline and range categorisation per company.
    changes :
        Period-on-period relative % change per metric per company.
    trend :
        UK market trend verdict per company (Rule 1).
    python_rag :
        Deterministic Python RAG colours — the silent cross-check.
    llm_decision :
        Populated by ``think()``; ``None`` until then.
    anon_mapping :
        Forward mapping ``{real_name: alias}`` built in ``observe()`` and
        consumed in ``think()`` to anonymise the prompt.  The LLM reasons
        about aliases throughout; ``act()`` reverses the mapping before any
        DB write.  Empty dict when anonymisation produced no companies.
    shuffled_companies :
        Company names in a randomly shuffled order, produced alongside
        ``anon_mapping`` by ``build_anon_mapping()``.  Passed to the prompt
        formatters so every section (trend, stats, changes) presents companies
        in the same randomised sequence, eliminating position-based LLM bias.
    run_cost_usd :
        Cumulative estimated USD cost of all LLM calls in this session.
    """

    data: ProductionData
    stats: StatisticalAssessment
    changes: PeriodChangeAssessment
    trend: MarketTrendAssessment
    python_rag: RAGAssessment
    llm_decision: LLMDecision = field(default=None)
    anon_mapping: dict = field(default_factory=dict)
    shuffled_companies: list = field(default_factory=list)
    run_cost_usd: float = field(default=0.0)


# ------------------------------------------------------------------
# Agent
# ------------------------------------------------------------------


class ModellingAgent:
    """Observe → Think → Act agent for weekly modelling results review.

    The LLM reads all pre-computed metrics plus ``rules.md`` and assigns
    the RAG colour.  Python ``rag.py`` runs as a silent cross-check.
    Every run is logged across three tiers: tags.db → session.db → traces.db.

    Examples
    --------
    Standard run (called by ``main.py``):
        >>> agent = ModellingAgent()
        >>> decision = agent.run()
        >>> # decision.verdicts is a list of LLMCompanyVerdict objects
        >>> decision.verdicts[0].color  # e.g. RAGColor.green

    Running phases individually (useful for testing):
        >>> agent = ModellingAgent()
        >>> state = agent.observe()
        >>> state.llm_decision = agent.think(state)
        >>> agent.act(state)
    """

    def __init__(self, dry_run: bool = False) -> None:
        """Initialise the Anthropic client, load rules, and create a new session store.

        ``max_retries=3`` means transient HTTP errors (rate-limit 429, network
        timeouts) are retried automatically with exponential back-off.

        Raises
        ------
        KeyError
            If the ``ANTHROPIC_API_KEY`` environment variable is not set.
        """
        self._dry_run = dry_run
        self._client = anthropic.Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=3
        )

        # Read the entire rules document into memory once at startup so
        # every call to think() uses the same snapshot for the session.
        self._rules = _RULES_PATH.read_text(encoding="utf-8")

        # SessionStore sets up all three SQLite databases (creating tables
        # if they don't exist) and generates the 12-char hex session_id.
        self._store = SessionStore()

        # Load recent analyst overrides once at startup so every think() call
        # in this session uses the same few-shot calibration snapshot.
        _overrides = fetch_recent_overrides(n=5)
        self._few_shot_block = _build_few_shot_block(_overrides)
        if _overrides:
            print(f"[few-shot: {len(_overrides)} recent analyst correction(s) loaded]")

    # ------------------------------------------------------------------
    # Observe
    # ------------------------------------------------------------------

    def observe(self, period: int | None = None) -> AgentState:
        """Fetch and pre-compute all metrics; return a fully populated AgentState.

        All computation here is deterministic Python — no LLM call is made.
        The results form the context given to the LLM in ``think()``.

        Pipeline (in order):
          1. ``fetch_production_data``        — raw DB rows for prod + prev period
          2. ``fetch_statistical_assessment`` — 26-week mean / σ / range categories
          3. ``compute_period_change``        — week-on-week relative % changes
          4. ``compute_market_trend``         — Rule 1 UK market direction verdict
          5. ``compute_rag``                  — deterministic Python RAG colours

        After computing these, the session is registered in session.db with
        the resolved ``prod_period`` (e.g. 2521 = 2025 week 21).

        Parameters
        ----------
        period :
            YYWW integer of the production period to analyse (e.g. ``2519``).
            When ``None`` (default) the period is derived from the system clock
            as ``current_week - 1``.

        Returns
        -------
        AgentState
            Fully populated state object; ``llm_decision`` is still ``None``.

        Examples
        --------
        >>> agent = ModellingAgent()
        >>> state = agent.observe()
        >>> state.python_rag.prod_period  # e.g. 2521
        >>> [r.color.value for r in state.python_rag.results]  # ['green', 'yellow']
        >>> state = agent.observe(period=2510)
        >>> state.python_rag.prod_period
        2510
        """
        # Capture ISO timestamp before the work starts so the step_log
        # duration reflects wall-clock time including DB I/O.
        t0 = _now()
        t = time.monotonic()

        data = fetch_production_data(prod_period=period)
        stats = fetch_statistical_assessment(
            weeks=config.STAT_WEEKS, prod_period=period
        )
        changes = compute_period_change(data)
        trend = compute_market_trend(data)
        python_rag = compute_rag(stats, changes, trend)

        duration_ms = int((time.monotonic() - t) * 1000)

        # prod_period is resolved inside compute_rag so we read it back
        # from the RAG result rather than computing it again.
        prod_period = python_rag.prod_period

        # Register the session now that we know which production period
        # we are reviewing; this writes the row to sessions table in session.db.
        if self._dry_run:
            print(f"[dry-run] observe — period {prod_period} (no DB writes)")
        else:
            session_id = self._store.start(prod_period)
            print(f"[session: {session_id}]")

        companies = ", ".join(r.company for r in python_rag.results)

        if not self._dry_run:
            # Tier 2 log: lightweight one-line summary for quick querying.
            self._store.log_step(
                "observe",
                t0,
                f"Fetched data for period {prod_period}. Companies: {companies}.",
            )
            # Tier 3 log: full I/O payload for debugging and audit.
            self._store.log_trace(
                "observe",
                input_data={
                    "prod_period": prod_period,
                    "stat_weeks": config.STAT_WEEKS,
                },
                output_data={
                    "companies": companies,
                    "market_change_pct": trend.market_change_pct,
                    "python_rag": {
                        r.company: r.color.value for r in python_rag.results
                    },
                },
                duration_ms=duration_ms,
            )

        # Build a per-session anonymisation mapping so the LLM reasons about
        # aliases (e.g. "AmberFalcon") rather than real company names.
        # shuffled_companies is a randomly ordered copy of the company list;
        # all three prompt sections iterate in this order so the LLM never sees
        # the same company in the same position across sessions.
        company_names = [r.company for r in python_rag.results]
        anon_mapping, shuffled_companies = build_anon_mapping(company_names)

        return AgentState(
            data=data,
            stats=stats,
            changes=changes,
            trend=trend,
            python_rag=python_rag,
            anon_mapping=anon_mapping,
            shuffled_companies=shuffled_companies,
        )

    # ------------------------------------------------------------------
    # Think — LLM applies the rules and decides the colour
    # ------------------------------------------------------------------

    def think(self, state: AgentState) -> LLMDecision:
        """Call the LLM with the pre-computed metrics and return a structured verdict.

        Uses Anthropic tool use with ``tool_choice`` forced to
        ``submit_rag_decision``, whose ``input_schema`` is the
        ``LLMDecision`` JSON schema.  The model must populate the tool
        input — it cannot return free text.  A retry loop (up to
        ``config.LLM_RETRIES``) re-attempts on ``ValidationError``.

        ``temperature=0`` minimises run-to-run variance for a fixed prompt:
        running the same week twice should normally produce the same colours,
        though identical output is not strictly guaranteed.

        Parameters
        ----------
        state :
            AgentState populated by ``observe()``.

        Returns
        -------
        LLMDecision
            Validated Pydantic object with per-company verdicts and narrative.

        Raises
        ------
        RuntimeError
            If the LLM returns a refusal or the parsed field is ``None``
            (can happen if the model declines due to content policy).

        Examples
        --------
        >>> agent = ModellingAgent()
        >>> state = agent.observe()
        >>> decision = agent.think(state)
        >>> decision.verdicts[0].justification  # plain-English one-liner
        """
        t0 = _now()
        t = time.monotonic()

        # Assemble the user-facing portion of the prompt from the pre-computed
        # metric sections plus the rules document.
        # Metrics-only prompt — rules have moved to the system blocks below.
        raw_prompt = _build_prompt(state)

        # Apply per-session anonymisation: replace real company names with
        # random aliases before the prompt leaves Python.  The LLM reasons
        # about aliases throughout; we reverse the mapping after parsing.
        prompt = anonymise(raw_prompt, state.anon_mapping)

        # ── Prompt caching ────────────────────────────────────────────────
        # The system parameter is a list of content blocks.  Blocks with
        # ``cache_control: ephemeral`` are served from the Anthropic cache
        # on repeated calls within the same TTL window.
        #
        # Block layout:
        # 1. Role description (no cache_control) — short, changes rarely.
        # 2. rules.md (cache_control: ephemeral) — ~2,600 tokens, stable
        #    within and across sessions.  This is the primary caching target.
        # 3. Few-shot corrections (cache_control: ephemeral, optional) — recent
        #    analyst overrides injected when present.  Placed AFTER the rules
        #    block so the rules cache key is unaffected by override updates.
        #    Also cached within the retry loop.
        #
        # Activation threshold: Haiku 4.5 requires ≥ 4,096 tokens before
        # server-side caching activates.  Rules alone are ~2,600 tokens; the
        # combined rules + few-shot prefix crosses the threshold once a handful
        # of overrides have accumulated.
        system_blocks = [
            {
                "type": "text",
                "text": _SYSTEM_PROMPT,
            },
            {
                "type": "text",
                "text": "## Acceptance Rules\n" + self._rules,
                "cache_control": {"type": "ephemeral"},
            },
        ]
        if self._few_shot_block:
            system_blocks.append(
                {
                    "type": "text",
                    "text": self._few_shot_block,
                    "cache_control": {"type": "ephemeral"},
                }
            )

        last_error: Exception | None = None
        last_raw_input: object = None
        for attempt in range(config.LLM_RETRIES):
            response = self._client.messages.create(  # type: ignore[call-overload]
                model=config.MODEL,
                max_tokens=4096,
                temperature=config.LLM_TEMPERATURE,
                system=system_blocks,
                tools=[
                    {
                        "name": "submit_rag_decision",
                        "description": (
                            "Submit the structured RAG verdict for all companies. "
                            "IMPORTANT: `verdicts` MUST be a JSON array of objects "
                            "(not a stringified JSON array). `narrative` and "
                            "`client_narrative` MUST be top-level string fields "
                            "on the tool input — do not nest them inside `verdicts` "
                            "and do not return any field as a JSON-encoded string."
                        ),
                        "input_schema": LLMDecision.model_json_schema(),
                    }
                ],
                tool_choice={"type": "tool", "name": "submit_rag_decision"},
                messages=[{"role": "user", "content": prompt}],
            )
            try:
                tool_block = next(b for b in response.content if b.type == "tool_use")
                raw_input = tool_block.input
                last_raw_input = raw_input
                if isinstance(raw_input, str):
                    import json as _json

                    raw_input = _json.loads(raw_input)
                decision = LLMDecision.model_validate(raw_input)
                break
            except (StopIteration, ValidationError, ValueError) as exc:
                last_error = exc
                print(
                    f"[think] attempt {attempt + 1}/{config.LLM_RETRIES} "
                    f"failed schema validation: {type(exc).__name__}: {exc}"
                )
                try:
                    import json as _json

                    preview = _json.dumps(last_raw_input)[:2000]
                except Exception:
                    preview = repr(last_raw_input)[:2000]
                print(f"[think] raw tool input (truncated): {preview}")
                continue
        else:
            raise RuntimeError(
                f"LLM failed to return a valid structured response after "
                f"{config.LLM_RETRIES} attempts. Last raw input: "
                f"{repr(last_raw_input)[:1000]}"
            ) from last_error

        # Reverse the anonymisation: the LLM responded with aliases in both
        # the structured ``company`` fields and the free-text narratives.
        # A JSON round-trip lets us deanonymise everything in one pass.
        decision = LLMDecision.model_validate_json(
            deanonymise(decision.model_dump_json(), state.anon_mapping)
        )

        duration_ms = int((time.monotonic() - t) * 1000)

        usage = response.usage
        cache_read_tok = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_creation_tok = getattr(usage, "cache_creation_input_tokens", 0) or 0
        # Non-cached input = total input minus the tokens already in cache.
        regular_in_tok = max(0, usage.input_tokens - cache_read_tok)
        call_cost = (
            regular_in_tok * config.COST_INPUT_PER_MTOK / 1_000_000
            + usage.output_tokens * config.COST_OUTPUT_PER_MTOK / 1_000_000
            + cache_read_tok * config.COST_CACHE_READ_PER_MTOK / 1_000_000
            # Cache-write tokens are billed at 1.25× the standard input rate;
            # omitting this understates cost on the first run of each session.
            + cache_creation_tok * config.COST_CACHE_WRITE_PER_MTOK / 1_000_000
        )
        state.run_cost_usd += call_cost

        spend_cap = os.getenv("ANTHROPIC_SPEND_CAP_USD")
        if spend_cap and state.run_cost_usd > float(spend_cap):
            print(
                f"[WARNING] Estimated run cost ${state.run_cost_usd:.4f} exceeds "
                f"ANTHROPIC_SPEND_CAP_USD=${spend_cap}"
            )

        verdicts_str = ", ".join(
            f"{v.company}:{v.color.value}" for v in decision.verdicts
        )

        if not self._dry_run:
            self._store.log_step(
                "think",
                t0,
                f"LLM assigned colours: {verdicts_str}. "
                f"Tokens: {usage.input_tokens} in / {usage.output_tokens} out.",
            )
            self._store.log_llm_call(
                step_name="think",
                model=config.MODEL,
                # Log the anonymised prompt — the anon_mapping column allows
                # reconstruction of the real prompt during debugging.
                prompt=prompt,
                response=decision.model_dump_json(),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                duration_ms=duration_ms,
                anon_mapping=state.anon_mapping if state.anon_mapping else None,
            )
            self._store.log_token_usage(
                prod_period=state.python_rag.prod_period,
                input_tokens=regular_in_tok,
                output_tokens=usage.output_tokens,
                cache_read_tokens=cache_read_tok,
                cache_creation_tokens=cache_creation_tok,
                estimated_cost_usd=call_cost,
            )

        return decision

    # ------------------------------------------------------------------
    # Act — display verdict, log audit, finalize session
    # ------------------------------------------------------------------

    def act(self, state: AgentState) -> None:
        """Print the final report, write the RAG audit log, and close the session.

        Side-effects (in order):
          1. Prints a formatted report with LLM verdicts, Python cross-check,
             and the analyst narrative.
          2. Writes one ``rag_audit`` row per company to ``data/rag_audit.db``.
          3. Writes a tier-2 step summary and tier-3 trace to the logging DBs.
          4. Calls ``SessionStore.finalize`` which generates an LLM summary
             and deterministic keyword tags for this session.

        Parameters
        ----------
        state :
            AgentState with ``llm_decision`` populated by ``think()``.

        Examples
        --------
        >>> agent = ModellingAgent()
        >>> state = agent.observe()
        >>> state.llm_decision = agent.think(state)
        >>> agent.act(state)  # prints report and persists all logs
        """
        t0 = _now()
        t = time.monotonic()
        decision = state.llm_decision
        prod = state.python_rag.prod_period

        # ── Terminal report ──────────────────────────────────────────
        print(f"\n{'=' * 64}")
        print(f"  Production Period {prod} — Modelling Results Review")
        print(f"{'=' * 64}")

        print("\n── RAG Verdict (LLM) ──")
        for v in decision.verdicts:
            print(
                f"  {v.company:12s}  {_RAG_SYMBOL.get(v.color, v.color.value.upper())}"
            )
            print(f"               {v.justification}")

        print("\n── Python Cross-check ──")
        for r in state.python_rag.results:
            print(
                f"  {r.company:12s}  {_RAG_SYMBOL.get(r.color, r.color.value.upper())}"
            )

        print("\n── Analyst Narrative ──")
        print(decision.narrative)

        print("\n── Client Summary ──")
        print(decision.client_narrative)

        print(f"\n── Cost: ${state.run_cost_usd:.4f} USD ──")
        print(f"{'=' * 64}\n")

        if self._dry_run:
            print("[dry-run] act — skipping all DB writes")
            return

        # ── RAG audit log ────────────────────────────────────────────
        # Flatten Pydantic objects to plain dicts so log_rag_run stays
        # independent of the agent's Pydantic schema.
        llm_rows = [
            {
                "company": v.company,
                "color": v.color.value,
                "justification": v.justification,
                "conditions": {
                    "c1": v.conditions.condition_1_stat_range_met,
                    "c2": v.conditions.condition_2_market_trend_met,
                    "c3": v.conditions.condition_3_relative_change_met,
                    "c4": v.conditions.condition_4_data_share_met,
                },
            }
            for v in decision.verdicts
        ]
        python_rows = [
            {
                "company": r.company,
                "color": r.color.value,
                "justification": r.justification,
                "conditions": {
                    "c1": r.stat_range_condition.met,
                    "c2": r.market_trend_condition.met,
                    "c3": r.relative_change_condition.met,
                    "c4": r.data_share_condition.met,
                },
            }
            for r in state.python_rag.results
        ]
        log_rag_run(prod, llm_rows, python_rows)

        # ── Agreement count for the step log ─────────────────────────
        # A "match" requires both company name AND colour to be identical.
        # We iterate over LLM verdicts and look up each one in the Python
        # results list — O(n²) but n is always very small (≤10 companies).
        agreements = sum(
            1
            for v in decision.verdicts
            if any(
                r.company == v.company and r.color.value == v.color.value
                for r in state.python_rag.results
            )
        )
        duration_ms = int((time.monotonic() - t) * 1000)

        self._store.log_step(
            "act",
            t0,
            f"Displayed report. LLM/Python agreement: {agreements}/{len(decision.verdicts)}.",
        )
        self._store.log_trace(
            "act",
            input_data={"prod_period": prod},
            output_data={
                "llm_verdicts": {v.company: v.color.value for v in decision.verdicts},
                "python_verdicts": {
                    r.company: r.color.value for r in state.python_rag.results
                },
                "agreements": agreements,
            },
            duration_ms=duration_ms,
        )

        # Finalize: generate an LLM summary sentence and write keyword tags.
        # This is intentionally the last step so it captures the full session.
        self._store.finalize(
            state, decision, self._client, estimated_cost_usd=state.run_cost_usd
        )

        # ── Agreement-rate alerting ────────────────────────────────────────
        # Check whether LLM/Python agreement has declined over the recent
        # window of runs.  A sustained drop is an early signal of LLM drift
        # relative to the deterministic Python rules — useful before it
        # accumulates into unreliable verdicts seen by analysts.
        check_agreement_alert()

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------

    def run(self, period: int | None = None) -> LLMDecision:
        """Execute the full observe → think → act cycle and return the LLM verdict.

        Parameters
        ----------
        period :
            YYWW integer of the production period to analyse (e.g. ``2519``).
            When ``None`` (default) the period is derived from the system clock
            as ``current_week - 1``.

        Returns
        -------
        LLMDecision
            The structured verdict produced by the LLM for this run.

        Examples
        --------
        >>> agent = ModellingAgent()
        >>> decision = agent.run()
        >>> [v.color.value for v in decision.verdicts]
        ['green', 'yellow']
        >>> decision = agent.run(period=2510)
        >>> decision.verdicts[0].color
        """
        state = self.observe(period=period)
        state.llm_decision = self.think(state)
        self.act(state)
        return state.llm_decision


# ------------------------------------------------------------------
# Few-shot block builder
# ------------------------------------------------------------------


def _build_few_shot_block(overrides: list[dict]) -> str | None:
    """Format recent analyst corrections as a few-shot calibration block.

    Returns ``None`` when there are no overrides so the caller can skip
    adding the system block entirely.

    Each entry shows what the agent said, what the analyst changed it to,
    and the analyst's reasoning — giving the LLM concrete examples of the
    judgment calls that the written rules don't fully capture.

    Parameters
    ----------
    overrides :
        List of override dicts from ``fetch_recent_overrides``.

    Returns
    -------
    str | None
        Formatted block ready for injection as a system content block,
        or ``None`` if ``overrides`` is empty.

    Examples
    --------
    >>> block = _build_few_shot_block([
    ...     {"prod_period": 2523, "company": "Babyfun",
    ...      "llm_color": "green", "human_color": "yellow",
    ...      "reasoning": "wrmsle at range_2 boundary with diverging trend",
    ...      "confidence": 4}
    ... ])
    >>> "Week 2523" in block
    True
    """
    if not overrides:
        return None

    lines = [
        "## Recent Analyst Corrections",
        "",
        "The following are recent cases where a human analyst reviewed the agent's",
        "colour verdict and changed it.  Use them as calibration examples — they",
        "reveal where the written rules require nuanced judgment beyond their",
        "literal wording.  Give these cases weight when similar situations arise.",
        "",
    ]
    for i, o in enumerate(overrides, 1):
        period = o["prod_period"]
        llm = o["llm_color"].upper()
        human = o["human_color"].upper()
        conf = o["confidence"]
        reason = o["reasoning"].strip()

        # Company names are omitted — current-session aliases are random and
        # can't be linked to past names, so naming the real company here would
        # only leak identity without adding calibration value.
        lines.append(f"Week {period} — Case {i}")
        lines.append(
            f"  Agent verdict: {llm}  →  Analyst changed to: {human}  (confidence: {conf}/5)"
        )
        if reason:
            lines.append(f'  Analyst reasoning: "{reason}"')
        lines.append("")

    return "\n".join(lines).rstrip()


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------

_SYSTEM_PROMPT = textwrap.dedent("""\
    You are a senior data analyst reviewing weekly toy sales modelling results.
    All metrics have been pre-computed for you. Your job is to:
      1. Apply the RAG rules provided to assign a colour (green, yellow,
         special_yellow, or red) to each company.
      2. For each company assess all four conditions as true or false.
      3. Write a concise analyst narrative covering: market trend, statistical
         health, period-on-period changes, data quality, and final verdict.
      4. Write a client_narrative: a 3-5 sentence plain-English summary for
         an external client who has no modelling or data science background.
         Rules for client_narrative:
           - Do NOT mention metric names (wrmsle, wpse, input_data_share, etc.)
           - Do NOT mention sigma, statistical ranges, or condition numbers
           - Do NOT use RAG colour labels (green, red, yellow)
           - DO describe what happened in business terms: whether the model's
             performance was stable, whether anything changed notably this week,
             and whether the client should be aware of anything going forward
           - Cover all companies in one combined paragraph

    Apply the rules exactly as written. Do not invent new criteria.
    Be consistent and precise.
""")


def _fmt_stats(stats: StatisticalAssessment, company_order: list[str]) -> str:
    """Format the statistical assessment block for the LLM prompt.

    Each metric line shows the current value, the 26-week mean, and both
    sigma bands.  Formatting is aligned so the LLM can parse structure
    without needing Markdown tables.

    Companies are emitted in ``company_order`` (the session's random shuffle)
    so the LLM never sees the same company in the same position twice.

    Parameters
    ----------
    stats :
        Populated ``StatisticalAssessment`` from ``fetch_statistical_assessment``.
    company_order :
        Randomly shuffled list of company names from ``AgentState.shuffled_companies``.

    Returns
    -------
    str
        Multi-line string ready for direct inclusion in the prompt.

    Examples
    --------
    >>> block = _fmt_stats(stats, company_order)
    >>> block.startswith("STATISTICAL ASSESSMENT")
    True
    """
    by_company = {a.company: a for a in stats.assessments}
    lines = [f"STATISTICAL ASSESSMENT (baseline: last {stats.weeks_analysed} weeks):"]
    for company in company_order:
        a = by_company[company]
        lines.append(f"  {a.company}:")
        for name in ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"):
            m = getattr(a, name)
            lines.append(
                f"    {name:20s} value={m.value:>8.4f}  mean={m.mean:>8.4f}  "
                f"1σ=[{m.range_1_lower:.4f},{m.range_1_upper:.4f}]  "
                f"2σ=[{m.range_2_lower:.4f},{m.range_2_upper:.4f}]  "
                f"range={m.range_category.value:<8}  dir={m.direction.value}"
            )
    return "\n".join(lines)


def _fmt_changes(changes: PeriodChangeAssessment, company_order: list[str]) -> str:
    """Format the period-on-period change block for the LLM prompt.

    Companies are emitted in ``company_order`` (the session's random shuffle)
    so the position is consistent with ``_fmt_stats`` and ``_fmt_trend``.

    Parameters
    ----------
    changes :
        Populated ``PeriodChangeAssessment`` from ``compute_period_change``.
    company_order :
        Randomly shuffled list of company names from ``AgentState.shuffled_companies``.

    Returns
    -------
    str
        Multi-line string with relative change, category, and raw values.

    Examples
    --------
    >>> block = _fmt_changes(changes, company_order)
    >>> "PERIOD-ON-PERIOD CHANGES" in block
    True
    """
    by_company = {c.company: c for c in changes.assessments}
    lines = ["PERIOD-ON-PERIOD CHANGES:"]
    for company in company_order:
        c = by_company[company]
        lines.append(f"  {c.company}:")
        for name in ("toys_sold", "wrmsle", "input_data_share", "wpse", "wpse_total"):
            m = getattr(c, name)
            lines.append(
                f"    {name:20s} {m.relative_change:>+7.1f}%  [{m.category.value}]"
                f"  ({m.previous_value:.4f} → {m.current_value:.4f})"
            )
    return "\n".join(lines)


def _fmt_trend(trend: MarketTrendAssessment, company_order: list[str]) -> str:
    """Format the market trend block for the LLM prompt.

    Companies are emitted in ``company_order`` (the session's random shuffle)
    so the position is consistent with ``_fmt_stats`` and ``_fmt_changes``.

    Parameters
    ----------
    trend :
        Populated ``MarketTrendAssessment`` from ``compute_market_trend``.
    company_order :
        Randomly shuffled list of company names from ``AgentState.shuffled_companies``.

    Returns
    -------
    str
        One header line (overall UK market change) plus one line per company.

    Examples
    --------
    >>> block = _fmt_trend(trend, company_order)
    >>> "MARKET TREND" in block
    True
    """
    by_company = {r.company: r for r in trend.results}
    lines = [f"MARKET TREND (UK market change: {trend.market_change_pct:+.1f}%):"]
    for company in company_order:
        r = by_company[company]
        lines.append(
            f"  {r.company}: modelling {r.modelling_change_pct:+.1f}%  "
            f"→ Rule 1 verdict: {r.verdict.value.upper()}"
        )
    return "\n".join(lines)


def _build_prompt(state: AgentState) -> str:
    """Assemble the user prompt from pre-computed metric blocks only.

    The ``rules.md`` document is no longer included here — it has been moved
    to the system prompt as a ``cache_control: ephemeral`` block.
    This keeps the user message focused on the per-run data, while the stable
    rules text is served from cache on repeated runs.

    The prompt order mirrors the rule evaluation sequence so the LLM can
    work through the data in the same order as a human analyst:
      1. Market trend   (Rule 1 — highest priority)
      2. Statistical assessment  (Rule 2)
      3. Period-on-period changes (Rules 3 / 4)

    All three sections iterate companies in ``state.shuffled_companies`` order
    so every section presents the same randomised sequence, eliminating
    position-based LLM bias across sessions.

    Parameters
    ----------
    state :
        Fully populated ``AgentState`` from ``observe()``.

    Returns
    -------
    str
        User-message portion of the prompt, ready to send to the LLM.
    """
    order = state.shuffled_companies
    return "\n\n".join(
        [
            _fmt_trend(state.trend, order),
            _fmt_stats(state.stats, order),
            _fmt_changes(state.changes, order),
            "Apply the RAG rules (provided in the system prompt) to assign a colour "
            "and conditions assessment for each company, then write the analyst narrative.",
        ]
    )
