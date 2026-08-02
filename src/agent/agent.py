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

# Skills layer (Phase 2): importing only the public API here triggers no
# skill discovery — get_registry() does that lazily, and only when skills
# are actually enabled for this agent instance.
from skills import AnonView, SkillContext, get_registry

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
    skills_used :
        Names of the skills invoked during ``think()``, in call order
        (repeats preserved).  Empty for plain (non-skills) runs.  Consumed
        by ``act()`` for the report + ``rag_audit`` row and by
        ``SessionStore.finalize`` for ``skill:<name>`` tags.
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
    skills_used: list = field(default_factory=list)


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

    def __init__(self, dry_run: bool = False, use_skills: bool | None = None) -> None:
        """Initialise the Anthropic client, load rules, and create a new session store.

        ``max_retries=3`` means transient HTTP errors (rate-limit 429, network
        timeouts) are retried automatically with exponential back-off.

        Parameters
        ----------
        dry_run :
            Skip all database writes (LLM calls still happen).
        use_skills :
            Enable the agentic skill loop in ``think()``.  ``None`` (default)
            defers to ``config.SKILLS_ENABLED`` — which per decision D5 ships
            ``False``, so the scheduled weekly run stays single-shot until
            skills are explicitly turned on (CLI ``--skills`` flag).

        Raises
        ------
        KeyError
            If the ``ANTHROPIC_API_KEY`` environment variable is not set.
        """
        self._dry_run = dry_run
        self._client = anthropic.Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=3
        )

        # ── Skills layer (Phase 2) ─────────────────────────────────────────
        # Resolve the per-run switch against the config default, then build
        # the Anthropic tool list ONCE at startup: registry order is sorted
        # (stable prompt-cache key) and the set must not change mid-session
        # (a changed tool list would invalidate the cache prefix).
        self._skills_enabled = (
            config.SKILLS_ENABLED if use_skills is None else use_skills
        )
        self._skill_registry = None
        self._skill_tools: list[dict] = []
        if self._skills_enabled:
            self._skill_registry = get_registry()
            # Gate at tool-list construction: write-capable skills that are
            # not explicitly allowlisted are never even offered to the LLM.
            # (_run_skill re-checks at execution time as defence in depth.)
            self._skill_tools = [
                skill.to_anthropic_tool()
                for skill in self._skill_registry.all()
                if skill.read_only or skill.name in config.SKILL_ALLOW_WRITE
            ]
            print(
                f"[skills: {len(self._skill_tools)} available, "
                f"max {config.SKILL_MAX_TURNS} investigation turn(s)]"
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

        Phase 2: this is a **bounded tool-use loop**.  When skills are
        enabled, the LLM may invoke registered analysis skills (metric
        history, period comparison, condition drill-down, …) to investigate
        before committing to a verdict — up to ``config.SKILL_MAX_TURNS``
        turns, after which (or when the spend cap is hit) the final
        ``submit_rag_decision`` call is forced.  With skills disabled
        (decision D5 default) the loop degenerates to exactly the pre-Phase-2
        behaviour: one call with ``tool_choice`` forced to the verdict tool.

        The verdict schema is unchanged either way: ``LLMDecision`` via
        Anthropic tool use, validated with Pydantic and retried up to
        ``config.LLM_RETRIES`` times on ``ValidationError``.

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
        # Activation threshold: Sonnet 4.6 (THINK_MODEL since D2) caches
        # prefixes ≥ 1,024 tokens, so the ~2,600-token rules block activates
        # on its own — a material improvement over Haiku's 4,096 minimum.
        # Within a skill loop, every iteration re-reads the cached prefix.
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

        # ── Tool definitions ──────────────────────────────────────────────
        # The verdict tool is always last; skill tools (empty list when
        # skills are disabled) precede it.  The combined list is stable for
        # the whole session, keeping the prompt-cache prefix intact.
        submit_tool = {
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
        tools = self._skill_tools + [submit_tool]

        # Context handed to every skill call this session: the production
        # period, the anonymisation view (skills translate alias↔real via
        # it), and the live AgentState for metric reuse.
        skill_ctx = SkillContext(
            prod_period=state.python_rag.prod_period,
            anon=AnonView(state.anon_mapping),
            state=state,
        )

        # ── Bounded tool-use loop (plan §1.3) ─────────────────────────────
        # Each iteration = one LLM call.  The model must call SOME tool
        # (tool_choice is never "auto"): either a skill — executed, logged,
        # and appended as a tool_result — or submit_rag_decision, which ends
        # the loop.  Three conditions force the final verdict: skills
        # disabled (degenerates to today's single forced call), the
        # investigation-turn budget spent (D4), or the spend cap exceeded.
        # Schema-validation failures retry the SAME request state up to
        # LLM_RETRIES times, exactly as before Phase 2.
        messages: list[dict] = [{"role": "user", "content": prompt}]
        skill_turns = 0
        schema_failures = 0
        last_error: Exception | None = None
        last_raw_input: object = None
        decision: LLMDecision | None = None

        while True:
            force_submit = (
                not self._skill_tools
                or skill_turns >= config.SKILL_MAX_TURNS
                or self._spend_cap_exceeded(state)
            )
            tool_choice = (
                {"type": "tool", "name": "submit_rag_decision"}
                if force_submit
                else {"type": "any"}
            )

            response = self._client.messages.create(  # type: ignore[call-overload]
                model=config.THINK_MODEL,
                max_tokens=4096,
                temperature=config.LLM_TEMPERATURE,
                system=system_blocks,
                tools=tools,
                tool_choice=tool_choice,
                messages=messages,
            )

            # Cost + token accounting per call — the loop makes 1..N calls,
            # and each one must be priced (by model) and persisted.
            self._track_usage(state, response)

            tool_block = next(
                (b for b in response.content if b.type == "tool_use"), None
            )

            if tool_block is None or tool_block.name == "submit_rag_decision":
                # ── Final-verdict path (with the pre-Phase-2 retry logic) ──
                try:
                    if tool_block is None:
                        raise ValueError("no tool_use block in LLM response")
                    raw_input = tool_block.input
                    last_raw_input = raw_input
                    if isinstance(raw_input, str):
                        import json as _json

                        raw_input = _json.loads(raw_input)
                    decision = LLMDecision.model_validate(raw_input)
                    break
                except (ValidationError, ValueError) as exc:
                    last_error = exc
                    schema_failures += 1
                    print(
                        f"[think] attempt {schema_failures}/{config.LLM_RETRIES} "
                        f"failed schema validation: {type(exc).__name__}: {exc}"
                    )
                    try:
                        import json as _json

                        preview = _json.dumps(last_raw_input)[:2000]
                    except Exception:
                        preview = repr(last_raw_input)[:2000]
                    print(f"[think] raw tool input (truncated): {preview}")
                    if schema_failures >= config.LLM_RETRIES:
                        raise RuntimeError(
                            f"LLM failed to return a valid structured response after "
                            f"{config.LLM_RETRIES} attempts. Last raw input: "
                            f"{repr(last_raw_input)[:1000]}"
                        ) from last_error
                    continue  # retry: same messages, next iteration

            else:
                # ── Skill-call path ────────────────────────────────────────
                # Execute the skill, then extend the conversation with the
                # assistant turn and the tool_result so the next LLM call
                # sees the investigation so far.
                result_content, ok = self._run_skill(tool_block, state, skill_ctx)
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_block.id,
                                "content": result_content,
                                # is_error lets the LLM distinguish "data
                                # says X" from "your call failed, adjust it".
                                "is_error": not ok,
                            }
                        ],
                    }
                )
                skill_turns += 1

        # Reverse the anonymisation: the LLM responded with aliases in both
        # the structured ``company`` fields and the free-text narratives.
        # A JSON round-trip lets us deanonymise everything in one pass.
        decision = LLMDecision.model_validate_json(
            deanonymise(decision.model_dump_json(), state.anon_mapping)
        )

        duration_ms = int((time.monotonic() - t) * 1000)

        # Per-call token accounting already happened inside the loop via
        # _track_usage(); what remains here is the once-per-think() logging.
        usage = response.usage
        verdicts_str = ", ".join(
            f"{v.company}:{v.color.value}" for v in decision.verdicts
        )
        skills_note = (
            f" Skills used: {', '.join(state.skills_used)}."
            if state.skills_used
            else ""
        )

        if not self._dry_run:
            self._store.log_step(
                "think",
                t0,
                f"LLM assigned colours: {verdicts_str}.{skills_note} "
                f"Final call tokens: {usage.input_tokens} in / "
                f"{usage.output_tokens} out.",
            )
            self._store.log_llm_call(
                step_name="think",
                model=config.THINK_MODEL,
                # Log the anonymised prompt — the anon_mapping column allows
                # reconstruction of the real prompt during debugging.  Skill
                # exchanges are logged separately as think.skill.* traces.
                prompt=prompt,
                response=decision.model_dump_json(),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                duration_ms=duration_ms,
                anon_mapping=state.anon_mapping if state.anon_mapping else None,
            )

        return decision

    # ------------------------------------------------------------------
    # Think helpers — usage tracking and skill execution
    # ------------------------------------------------------------------

    def _track_usage(self, state: AgentState, response) -> None:
        """Price one LLM response, accumulate run cost, persist the usage row.

        Called once per loop iteration in ``think()``.  Pricing is looked up
        per-model via ``config.compute_call_cost`` (D2: think() runs Sonnet
        while the summary runs Haiku, so a flat rate would misprice one of
        them).  The row is written immediately — not at the end of think() —
        so cost is recorded even if a later iteration crashes.
        """
        usage = response.usage
        cache_read_tok = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_creation_tok = getattr(usage, "cache_creation_input_tokens", 0) or 0
        # Non-cached input = total input minus the tokens already in cache.
        regular_in_tok = max(0, usage.input_tokens - cache_read_tok)

        call_cost = config.compute_call_cost(
            model=config.THINK_MODEL,
            input_tokens=regular_in_tok,
            output_tokens=usage.output_tokens,
            cache_read_tokens=cache_read_tok,
            cache_creation_tokens=cache_creation_tok,
        )
        state.run_cost_usd += call_cost

        # The warning fires as soon as the cumulative cost crosses the cap;
        # the loop itself reacts via _spend_cap_exceeded() on its NEXT
        # iteration by forcing the final verdict (no further investigation).
        spend_cap = os.getenv("ANTHROPIC_SPEND_CAP_USD")
        if spend_cap and state.run_cost_usd > float(spend_cap):
            print(
                f"[WARNING] Estimated run cost ${state.run_cost_usd:.4f} exceeds "
                f"ANTHROPIC_SPEND_CAP_USD=${spend_cap}"
            )

        if not self._dry_run:
            self._store.log_token_usage(
                prod_period=state.python_rag.prod_period,
                input_tokens=regular_in_tok,
                output_tokens=usage.output_tokens,
                cache_read_tokens=cache_read_tok,
                cache_creation_tokens=cache_creation_tok,
                estimated_cost_usd=call_cost,
                model=config.THINK_MODEL,
            )

    def _spend_cap_exceeded(self, state: AgentState) -> bool:
        """True when the cumulative run cost has crossed ANTHROPIC_SPEND_CAP_USD.

        Used by the think() loop to abort further investigation turns and
        force the final verdict — the run still completes (a verdict is
        always produced), it just stops spending on optional skill calls.
        Read at call time so .env changes apply without a restart.
        """
        spend_cap = os.getenv("ANTHROPIC_SPEND_CAP_USD")
        if not spend_cap:
            return False
        try:
            return state.run_cost_usd > float(spend_cap)
        except ValueError:
            return False  # malformed cap value — treat as no cap

    def _run_skill(
        self, tool_block, state: AgentState, ctx: SkillContext
    ) -> tuple[str, bool]:
        """Execute one skill call requested by the LLM; return (content, ok).

        This is the runner from plan §1.3–§1.4 — the single choke point where
        every cross-cutting concern lives so individual skills can't skip it:

          * **allowlist gate** — write-capable skills refused unless in
            ``config.SKILL_ALLOW_WRITE`` (defence in depth; they're already
            excluded from the tool list at __init__).
          * **argument validation** — Pydantic via ``skill.validate_args``;
            a violation returns a readable error the LLM can correct from.
          * **anonymisation boundary** (plan §4.1) — the returned ``content``
            is passed through ``anonymise()`` before it re-enters the LLM
            conversation, as a backstop over the skills' own ctx.anon usage.
          * **three-tier logging** — tier-2 step row + tier-3 trace per call,
            under step name ``think.skill.<name>``.
          * **skills_used tracking** — every attempted invocation is recorded
            (even failed ones: an attempt consumed a turn of the budget).

        Never raises: any failure becomes an (error_message, False) result
        so a broken skill degrades the investigation, not the weekly run.
        """
        name = tool_block.name
        state.skills_used.append(name)
        t0 = _now()
        t = time.monotonic()

        # Resolve the skill.  An unknown name should be impossible (the LLM
        # can only call tools we declared) but is handled for robustness.
        try:
            skill = self._skill_registry.get(name)
        except KeyError:
            return f"Unknown skill '{name}'.", False

        # Defence in depth for the write gate (primary gate is the tool list).
        if not skill.read_only and name not in config.SKILL_ALLOW_WRITE:
            return (
                f"Skill '{name}' is write-capable and not allowlisted "
                f"(config.SKILL_ALLOW_WRITE).",
                False,
            )

        raw_args = tool_block.input if isinstance(tool_block.input, dict) else {}

        # Validate arguments; a schema violation goes back to the LLM as an
        # is_error tool_result so it can fix its call on the next turn.
        try:
            args = skill.validate_args(raw_args)
        except ValidationError as exc:
            print(f"[think] skill {name}: invalid arguments — {exc}")
            return f"Invalid arguments for skill '{name}': {exc}", False

        # Run the skill.  Expected data problems come back as ok=False
        # SkillResults; anything raised here is a programmer error that we
        # still convert to a structured failure to protect the run.
        try:
            result = skill.run(args, ctx)
        except Exception as exc:  # noqa: BLE001 — deliberate catch-all
            print(f"[think] skill {name}: crashed — {type(exc).__name__}: {exc}")
            return f"Skill '{name}' failed internally: {exc}", False

        duration_ms = int((time.monotonic() - t) * 1000)
        print(f"[think] skill {name}: {result.summary}")

        if not self._dry_run:
            # Tier 2: one step row per skill call (summary maps to
            # SkillResult.summary — see the tier table in skills/base.py).
            self._store.log_step(
                f"think.skill.{name}",
                t0,
                result.summary,
                status="ok" if result.ok else "error",
            )
            # Tier 3: full validated args + structured payload for audit.
            self._store.log_trace(
                f"think.skill.{name}",
                input_data=args.model_dump(),
                output_data=result.data if result.ok else {"error": result.error},
                duration_ms=duration_ms,
            )

        if not result.ok:
            return result.error or f"Skill '{name}' failed.", False

        # Anonymisation backstop (plan §4.1): skills already alias names via
        # ctx.anon, but the runner re-applies the full mapping over the
        # prompt-bound content so a forgetful skill cannot leak a real name.
        return anonymise(result.content, state.anon_mapping), True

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

        # Investigations section: present only when the think() loop actually
        # called skills, so plain runs keep the exact pre-Phase-2 report.
        if state.skills_used:
            print("\n── Investigations (skills used) ──")
            # Collapse repeats into "name ×N" while preserving first-use order.
            counts: dict[str, int] = {}
            for name in state.skills_used:
                counts[name] = counts.get(name, 0) + 1
            print(
                "  "
                + ", ".join(
                    name if n == 1 else f"{name} ×{n}" for name, n in counts.items()
                )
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
        # skills_used is stored on every row of the run so the leaderboard
        # can segment agreement rates (skills-assisted vs plain — plan §4.3).
        log_rag_run(prod, llm_rows, python_rows, skills_used=state.skills_used or None)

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
