"""
Tests for src/skills/base.py and src/skills/registry.py — the skill contract.

Covers the AnonView translation shim, the SkillResult envelope, the
@register_skill contract validation, and registry discovery/lookup.
Native-skill behaviour (queries, formatting) is tested separately in
test_native_skills.py.
"""

import pytest
from pydantic import BaseModel

from skills import (
    AnonView,
    Skill,
    SkillContext,
    SkillResult,
    get_registry,
    register_skill,
)
from skills import registry as registry_module

# The skills every fresh checkout ships with; discovery must find them all.
EXPECTED_NATIVE_SKILLS = {"condition_drilldown", "metric_history", "period_comparison"}


class TestAnonView:
    """AnonView must be a faithful two-way view, and identity when empty."""

    def test_identity_when_no_mapping(self):
        # Phase 1 CLI mode: no mapping loaded → names pass through unchanged.
        view = AnonView()
        assert view.to_real("Babyfun") == "Babyfun"
        assert view.to_alias("Babyfun") == "Babyfun"
        assert view.is_identity

    def test_round_trip_with_mapping(self):
        # Mapping convention is {real: alias}, matching build_anon_mapping().
        view = AnonView({"Babyfun": "AmberFalcon"})
        assert view.to_alias("Babyfun") == "AmberFalcon"
        assert view.to_real("AmberFalcon") == "Babyfun"
        assert not view.is_identity

    def test_unknown_names_pass_through(self):
        # Names outside the mapping must not raise — they pass through so a
        # skill can call to_real() unconditionally.
        view = AnonView({"Babyfun": "AmberFalcon"})
        assert view.to_real("Happybaby") == "Happybaby"
        assert view.to_alias("Unmapped") == "Unmapped"


class TestSkillResult:
    """SkillResult envelope defaults and the fail() helper."""

    def test_success_defaults(self):
        r = SkillResult(skill="x", ok=True, summary="did a thing")
        assert r.content == ""
        assert r.data == {}
        assert r.error is None

    def test_fail_helper_builds_failure(self):
        # fail() is defined on the Skill base class; use a minimal concrete
        # skill to exercise it.
        class Args(BaseModel):
            pass

        class Dummy(Skill):
            name = "dummy_fail_helper"
            description = "test"
            input_schema = Args

            def run(self, args, ctx):  # pragma: no cover - not used
                raise NotImplementedError

        r = Dummy().fail(summary="s", error="e")
        assert r.ok is False
        assert r.skill == "dummy_fail_helper"
        assert r.error == "e"
        assert r.content == ""


class TestRegisterSkill:
    """Contract validation performed by the @register_skill decorator."""

    def teardown_method(self):
        # Each test may register throwaway skills; remove anything that is
        # not a real native skill so tests stay order-independent.
        for name in list(registry_module._SKILLS):
            if name not in EXPECTED_NATIVE_SKILLS:
                del registry_module._SKILLS[name]

    def test_rejects_non_skill_class(self):
        with pytest.raises(TypeError, match="must be a subclass"):

            @register_skill
            class NotASkill:  # noqa: F841 - decorator raises before binding matters
                name = "nope"

    def test_rejects_missing_name(self):
        class Args(BaseModel):
            pass

        with pytest.raises(TypeError, match="'name'"):

            @register_skill
            class NoName(Skill):  # noqa: F841
                description = "has no name"
                input_schema = Args

                def run(self, args, ctx):  # pragma: no cover
                    raise NotImplementedError

    def test_rejects_duplicate_name(self):
        class Args(BaseModel):
            pass

        @register_skill
        class First(Skill):
            name = "dup_test_skill"
            description = "first"
            input_schema = Args

            def run(self, args, ctx):  # pragma: no cover
                raise NotImplementedError

        with pytest.raises(ValueError, match="Duplicate skill name"):

            @register_skill
            class Second(Skill):  # noqa: F841
                name = "dup_test_skill"
                description = "second"
                input_schema = Args

                def run(self, args, ctx):  # pragma: no cover
                    raise NotImplementedError

    def test_registered_skill_is_instantiated(self):
        # The registry stores instances (skills are stateless singletons),
        # not classes.
        class Args(BaseModel):
            pass

        @register_skill
        class Inst(Skill):
            name = "inst_test_skill"
            description = "instance check"
            input_schema = Args

            def run(self, args, ctx):  # pragma: no cover
                raise NotImplementedError

        assert isinstance(registry_module._SKILLS["inst_test_skill"], Inst)


class TestRegistryDiscovery:
    """get_registry() must find every native skill and expose lookups."""

    def test_discovers_all_native_skills(self):
        registry = get_registry()
        assert EXPECTED_NATIVE_SKILLS.issubset(set(registry.names()))

    def test_get_unknown_skill_lists_known_names(self):
        registry = get_registry()
        with pytest.raises(KeyError, match="metric_history"):
            registry.get("does_not_exist")

    def test_names_are_sorted(self):
        registry = get_registry()
        assert registry.names() == sorted(registry.names())

    def test_contains_and_len(self):
        registry = get_registry()
        assert "metric_history" in registry
        assert "does_not_exist" not in registry
        assert len(registry) >= len(EXPECTED_NATIVE_SKILLS)


class TestAnthropicToolRendering:
    """Tool definitions must be stable and match the Messages API shape."""

    def test_tool_shape(self):
        registry = get_registry()
        tool = registry.get("metric_history").to_anthropic_tool()
        # Exactly the three keys the Anthropic tools=[...] parameter expects.
        assert set(tool) == {"name", "description", "input_schema"}
        assert tool["name"] == "metric_history"
        assert tool["input_schema"]["type"] == "object"
        assert "company" in tool["input_schema"]["properties"]

    def test_tools_sorted_by_name_for_cache_stability(self):
        # Deterministic ordering keeps the Phase 2 prompt-cache key stable
        # across runs (development plan §4.2).
        registry = get_registry()
        names = [t["name"] for t in registry.as_anthropic_tools()]
        assert names == sorted(names)

    def test_all_native_skills_are_read_only(self):
        # Phase 1 ships read-only skills only (decision gate in plan §1.2);
        # a write-capable skill appearing here should be a deliberate act.
        registry = get_registry()
        for name in EXPECTED_NATIVE_SKILLS:
            assert registry.get(name).read_only is True


class TestSkillContext:
    """Context immutability and defaults."""

    def test_context_is_frozen(self):
        ctx = SkillContext(prod_period=2519)
        with pytest.raises(AttributeError):
            ctx.prod_period = 2520  # type: ignore[misc]

    def test_default_anon_is_identity(self):
        ctx = SkillContext()
        assert ctx.anon.is_identity
