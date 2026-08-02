"""
Skill contract — the interface every skill must implement.

This module defines the three building blocks of the skills layer
(see ``docs/skills_layer.md`` and ``docs/development_plan_skills_mcp.md`` §1):

  * ``SkillContext`` — everything a skill is allowed to *read*.  Built by the
    caller (CLI runner today, the ``think()`` tool loop in Phase 2), never by
    the skill itself.  This is dependency injection: skills receive their
    world instead of reaching out for it, which keeps them testable.
  * ``SkillResult`` — the uniform envelope every skill returns.  Its three
    payload fields (``summary`` / ``content`` / ``data``) map 1:1 onto the
    project's three logging tiers (tags+step_log / prompt-visible text /
    full trace), so the Phase 2 runner can log a skill call without knowing
    anything about the specific skill.
  * ``Skill`` — the abstract base class.  A skill declares a ``name``, a
    ``description`` written *for the LLM* (it becomes the Anthropic tool
    description in Phase 2), a Pydantic ``input_schema``, and implements
    ``run()``.

Design decision D1 (see the development plan): skills are **deterministic
Python only**.  A skill fetches, computes, and formats — it never calls the
LLM itself.  The LLM is always the *caller*.  This keeps every skill unit-
testable exactly like the observe-phase modules (``stats.py``, ``change.py``).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel

# Default database path reused from the observe phase so skills read the same
# simulation.db the agent reads, regardless of the process working directory.
from data.db_fetcher import DB_PATH

# Type variable binding a Skill subclass to its own argument schema.  Making
# Skill generic over ArgsT lets each subclass type its run() method with its
# concrete schema (e.g. ``run(self, args: MetricHistoryArgs, ...)``) without
# violating the Liskov substitution principle — a plain ``args: BaseModel``
# base signature would make every such narrowing an invalid override, which
# mypy correctly rejects.
ArgsT = TypeVar("ArgsT", bound=BaseModel)


class AnonView:
    """Two-way view over one session's anonymisation mapping.

    The agent anonymises company names before anything reaches the LLM
    (``agent/anonymise.py``).  In Phase 2 the LLM will therefore pass
    *aliases* (e.g. ``"AmberFalcon"``) as skill arguments, while the
    databases store *real* names.  ``AnonView`` is the small translation
    shim between those two worlds:

      * ``to_real(name)``  — alias → real name (used on skill *arguments*,
        so DB queries hit real rows).
      * ``to_alias(name)`` — real name → alias (used on skill *output*
        headed back to the LLM; note the Phase 2 runner additionally runs
        the full ``anonymise()`` pass over ``SkillResult.content``).

    When constructed with no mapping (Phase 1 CLI usage, tests) both methods
    are identity functions — names pass through unchanged.  This means skill
    code can call ``ctx.anon.to_real(...)`` unconditionally and behave
    correctly in every execution mode.
    """

    def __init__(self, mapping: dict[str, str] | None = None) -> None:
        # ``mapping`` follows the convention used throughout the agent:
        # {real_name: alias}.  We keep the forward dict and derive the
        # reverse dict once at construction time (the mapping is bijective
        # by design — see build_anon_mapping()).
        self._real_to_alias: dict[str, str] = dict(mapping or {})
        self._alias_to_real: dict[str, str] = {
            alias: real for real, alias in self._real_to_alias.items()
        }

    def to_real(self, name: str) -> str:
        """Translate an alias to the real company name (identity if unknown)."""
        # .get(name, name) = "translate if we know it, pass through if not":
        # an unmapped name is either already real or unknown to this session,
        # and in both cases the DB lookup downstream gives the right outcome.
        return self._alias_to_real.get(name, name)

    def to_alias(self, name: str) -> str:
        """Translate a real company name to its session alias (identity if unknown)."""
        return self._real_to_alias.get(name, name)

    @property
    def is_identity(self) -> bool:
        """True when no mapping is loaded (Phase 1 CLI mode / tests)."""
        return not self._real_to_alias


@dataclass(frozen=True)
class SkillContext:
    """Read-only execution context injected into every skill invocation.

    ``frozen=True`` makes the dataclass immutable — a skill cannot mutate
    its context and accidentally affect the next skill call or the agent
    state.  Skills receive this object as the second argument to ``run()``.

    Attributes
    ----------
    prod_period :
        YYWW integer of the production period under review, or ``None`` to
        let the underlying fetchers derive "current week − 1" from the
        system clock (same default behaviour as ``ModellingAgent.observe()``).
    db_path :
        Path to the simulation database.  Parameterised (rather than each
        skill importing ``DB_PATH`` directly) so tests can point a skill at
        a fixture database without monkeypatching.
    anon :
        The session's :class:`AnonView`.  Defaults to an identity view, so
        Phase 1 CLI invocations need no anonymisation setup.
    state :
        Reserved for Phase 2: the live ``AgentState`` when a skill runs
        inside the ``think()`` tool loop, letting skills reuse metrics that
        ``observe()`` already computed instead of re-querying.  Typed as
        ``Any`` deliberately — importing ``AgentState`` here would create a
        skills → agent dependency, and the layering must stay agent → skills.
    """

    prod_period: int | None = None
    db_path: Path = DB_PATH
    anon: AnonView = field(default_factory=AnonView)
    state: Any = None


class SkillResult(BaseModel):
    """Uniform return envelope for every skill invocation.

    The three payload fields deliberately mirror the three logging tiers
    (``docs/architecture.md`` — Three-Tier Session Logging), so the Phase 2
    runner can persist a skill call mechanically:

    ==========  ==========================  =================================
    Field       Logging destination          Audience
    ==========  ==========================  =================================
    summary     tags.db / session.step_log  humans scanning session history
    content     LLM conversation (Phase 2)  the model — plain prompt-ready text
    data        traces.db trace_steps       debugging / audit / downstream code
    ==========  ==========================  =================================

    Attributes
    ----------
    skill :
        Name of the skill that produced this result (self-identification so
        a result object is meaningful even after being detached from its
        call site, e.g. in a trace row).
    ok :
        ``True`` on success.  ``False`` means the skill could not do its job
        — but *returned* rather than raised, so the caller (and in Phase 2
        the LLM) receives a structured, recoverable failure instead of a
        crashed run.  Skills should reserve exceptions for programmer errors.
    summary :
        One line describing what happened; loggable at tier 2 verbatim.
    content :
        The full formatted answer.  Plain text (no Markdown tables — the
        LLM prompt convention in this project is aligned plain text, see
        ``_fmt_stats`` in ``agent.py``).  Empty when ``ok`` is False.
    data :
        Structured payload for traces and for future skill-to-skill reuse.
        Keep it JSON-serialisable — it will be stored in SQLite as JSON.
    error :
        Human/LLM-readable explanation when ``ok`` is False, else ``None``.
    """

    skill: str
    ok: bool
    summary: str
    content: str = ""
    data: dict = {}
    error: str | None = None


class Skill(ABC, Generic[ArgsT]):
    """Abstract base class every skill must subclass.

    Generic over ``ArgsT`` — the skill's own argument schema.  A subclass
    declares the binding in its base list and is then free to use the
    concrete type in its ``run()`` signature::

        class MetricHistorySkill(Skill[MetricHistoryArgs]):
            input_schema = MetricHistoryArgs
            def run(self, args: MetricHistoryArgs, ctx: SkillContext) -> SkillResult:
                ...

    Class attributes (declared, not instance state — a skill instance is
    stateless and shared, so all per-call data flows through ``run()``
    arguments):

    ``name``
        Unique snake_case identifier.  Doubles as the Anthropic tool name in
        Phase 2, so it must match the tool-name pattern ``[a-zA-Z0-9_-]+``.
    ``description``
        Written **for the LLM**, not for humans: it should say what the
        skill answers, when to call it, and when *not* to.  This text
        becomes the tool description the model reads when deciding whether
        to invoke the skill.
    ``input_schema``
        A Pydantic model class describing the arguments.  Mirrors the
        existing ``submit_rag_decision`` pattern in ``agent.py``: Pydantic
        validates on the way in, and ``model_json_schema()`` produces the
        Anthropic ``input_schema`` on the way out — one validation idiom
        for the whole codebase.
    ``read_only``
        ``True`` (default) for skills with no side effects.  Anything that
        writes anywhere (file, message, DB) must set this to ``False`` and
        is refused by the runner unless explicitly allowlisted via
        ``config.SKILL_ALLOW_WRITE`` — the safety gate from plan §1.2.
    """

    # ClassVar annotations tell type checkers (mypy runs in CI) that these
    # are class-level declarations, not instance attributes to be set in
    # __init__.  Subclasses override them with concrete values.
    name: ClassVar[str]
    description: ClassVar[str]
    read_only: ClassVar[bool] = True

    # input_schema deliberately has NO ClassVar wrapper: the typing spec
    # forbids type variables inside ClassVar, and binding it to ArgsT is what
    # lets validate_args() return the subclass's concrete schema type.  It is
    # still assigned at class level in every subclass, exactly like the
    # ClassVar attributes above.
    input_schema: type[ArgsT]

    @abstractmethod
    def run(self, args: ArgsT, ctx: SkillContext) -> SkillResult:
        """Execute the skill with validated arguments and a read-only context.

        Parameters
        ----------
        args :
            An instance of ``self.input_schema`` — the caller (registry
            helper or Phase 2 runner) validates raw input *before* calling
            ``run()``, so implementations can trust the types.
        ctx :
            The injected :class:`SkillContext`.

        Returns
        -------
        SkillResult
            Success or structured failure — implementations should catch
            expected data problems (missing period, unknown company) and
            return ``ok=False`` rather than raising.
        """

    # ------------------------------------------------------------------
    # Convenience helpers shared by all skills
    # ------------------------------------------------------------------

    def to_anthropic_tool(self) -> dict:
        """Render this skill as an Anthropic tool definition dict.

        Produces the exact shape the Messages API ``tools=[...]`` parameter
        expects.  Phase 1 doesn't call the LLM, but defining this here means
        the Phase 2 tool loop needs zero per-skill glue — it just maps this
        method over the registry.
        """
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema.model_json_schema(),
        }

    def validate_args(self, raw: dict) -> ArgsT:
        """Validate raw argument dict into a typed ``input_schema`` instance.

        Thin wrapper kept as a method (rather than callers touching
        ``input_schema`` directly) so there is exactly one place to add
        cross-cutting argument handling later — e.g. the Phase 2 runner's
        alias→real translation happens *around* this call, never inside
        individual skills.

        Raises
        ------
        pydantic.ValidationError
            When ``raw`` does not conform to the schema.  Callers decide
            whether that becomes a CLI error message (Phase 1) or a
            structured tool_result the LLM can retry from (Phase 2).
        """
        return self.input_schema.model_validate(raw)

    def fail(self, summary: str, error: str) -> SkillResult:
        """Build a standard failure result — keeps error paths one-liners."""
        return SkillResult(
            skill=self.name, ok=False, summary=summary, content="", error=error
        )
