"""
Skills layer — discrete, deterministic analysis capabilities.

Public API (everything the rest of the codebase should import from here):

    from skills import Skill, SkillContext, SkillResult, get_registry

See ``docs/skills_layer.md`` for the full design documentation and
``docs/development_plan_skills_mcp.md`` §1 for the approved plan this
package implements.

Layering rule: this package may import the pure, deterministic modules —
``data.*`` (observe-phase fetchers/computations) and ``agent.rag`` (the
deterministic RAG engine, which itself depends only on ``data.*``) — but
never ``agent.agent`` or anything else that talks to the LLM or needs an
API key.  The dependency direction for the loop is agent → skills, and
keeping it one-way is what allows skills to be tested without an API key
or an agent instance.
"""

# Re-export the contract types and the registry entry point so callers can
# use the short form ``from skills import get_registry`` instead of knowing
# the internal module layout.
from skills.base import AnonView, Skill, SkillContext, SkillResult
from skills.registry import get_registry, register_skill

# __all__ pins the public surface: anything not listed here is an internal
# detail that may change without notice between phases.
__all__ = [
    "AnonView",
    "Skill",
    "SkillContext",
    "SkillResult",
    "get_registry",
    "register_skill",
]
