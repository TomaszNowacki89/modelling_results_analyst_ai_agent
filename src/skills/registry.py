"""
Skill registry — discovery, registration, and lookup.

This is the **only** module the core agent ever imports from the skills
layer (design rule from the development plan §1.1: ``agent.py`` must never
import individual skills).  Adding a new skill therefore requires zero
changes to the agent loop:

  1. Create a module in ``src/skills/native/``.
  2. Subclass :class:`skills.base.Skill` and decorate it with
     ``@register_skill``.
  3. Done — discovery imports the module, the decorator registers the class.

How discovery works
-------------------
``get_registry()`` lazily imports every module found in the
``skills.native`` package (via ``pkgutil.iter_modules``).  Importing a
module executes its ``@register_skill`` decorators, which populate the
module-level ``_SKILLS`` dict.  Discovery runs exactly once per process;
subsequent ``get_registry()`` calls return the same singleton.

Why decorator + import-scan rather than entry points or a config file?
It is the simplest mechanism that satisfies "drop a file in, it works",
it needs no packaging metadata (this repo is a plain source tree, not an
installed package), and a failed import surfaces immediately as a normal
Python traceback pointing at the broken skill module.
"""

import importlib
import pkgutil
from typing import Iterator

from skills.base import Skill

# The single process-wide store of registered skills, keyed by skill name.
# Populated by @register_skill during discovery; read via SkillRegistry.
_SKILLS: dict[str, Skill] = {}

# Guard so the native/ package is only scanned once per process.
_discovered = False


def register_skill(cls: type[Skill]) -> type[Skill]:
    """Class decorator that instantiates and registers a Skill subclass.

    Applied at module import time::

        @register_skill
        class MetricHistorySkill(Skill):
            name = "metric_history"
            ...

    The decorator validates the contract early (fail-fast at import, not at
    first call): the class must subclass ``Skill``, declare a non-empty
    ``name``, ``description`` and ``input_schema``, and the name must be
    unique across the registry.

    Parameters
    ----------
    cls :
        The Skill subclass being decorated.

    Returns
    -------
    type[Skill]
        The same class, unchanged — the decorator's side effect is
        registration, not modification.

    Raises
    ------
    TypeError
        If ``cls`` is not a Skill subclass or is missing contract attributes.
    ValueError
        If another skill already registered the same name.
    """
    # Contract check 1: must actually be a Skill (catches copy-paste errors
    # where someone decorates a plain class or a function).
    if not (isinstance(cls, type) and issubclass(cls, Skill)):
        raise TypeError(
            f"@register_skill target {cls!r} must be a subclass of skills.base.Skill"
        )

    # Contract check 2: the three mandatory declarations must be present and
    # non-empty.  getattr with a falsy default covers both "missing" and
    # "declared but empty".
    for attr in ("name", "description", "input_schema"):
        if not getattr(cls, attr, None):
            raise TypeError(
                f"Skill class {cls.__name__} must declare a non-empty '{attr}'"
            )

    # Contract check 3: names are the registry key AND the Anthropic tool
    # name in Phase 2 — duplicates would make tool dispatch ambiguous.
    if cls.name in _SKILLS:
        raise ValueError(
            f"Duplicate skill name '{cls.name}': already registered by "
            f"{type(_SKILLS[cls.name]).__name__}, cannot register {cls.__name__}"
        )

    # Skills are stateless by contract, so one shared instance per process
    # is safe and avoids re-instantiation on every call.
    _SKILLS[cls.name] = cls()
    return cls


def _discover() -> None:
    """Import every module in ``skills.native`` so decorators can register.

    Runs at most once per process (guarded by ``_discovered``).  Modules
    are imported in sorted name order so registration order — and therefore
    any error message ordering — is deterministic across platforms
    (``iter_modules`` order is filesystem-dependent otherwise).
    """
    global _discovered
    if _discovered:
        return

    # Import the package itself first to obtain its __path__ for scanning.
    native_pkg = importlib.import_module("skills.native")

    # sorted() gives deterministic import order; module_info.name is the
    # bare module name (e.g. "metric_history") without the package prefix.
    for module_info in sorted(
        pkgutil.iter_modules(native_pkg.__path__), key=lambda m: m.name
    ):
        importlib.import_module(f"skills.native.{module_info.name}")

    _discovered = True


class SkillRegistry:
    """Read-only facade over the registered skills.

    The agent (and CLI) interact with this class only — never with the
    module-level ``_SKILLS`` dict — so the storage mechanism can change
    (e.g. when MCP-backed skills join in Phase 3) without touching callers.
    """

    def get(self, name: str) -> Skill:
        """Return the skill registered under ``name``.

        Raises
        ------
        KeyError
            With a message listing all known names — the message doubles as
            usable CLI feedback for a typo in ``--skill``.
        """
        if name not in _SKILLS:
            known = ", ".join(sorted(_SKILLS)) or "(none)"
            raise KeyError(f"Unknown skill '{name}'. Registered skills: {known}")
        return _SKILLS[name]

    def names(self) -> list[str]:
        """All registered skill names, sorted for deterministic output."""
        return sorted(_SKILLS)

    def all(self) -> Iterator[Skill]:
        """Iterate skills in name order (deterministic, like ``names()``)."""
        for name in self.names():
            yield _SKILLS[name]

    def as_anthropic_tools(self) -> list[dict]:
        """Render every skill as an Anthropic tool definition.

        Sorted by name **deliberately**: tool definitions become part of the
        prompt prefix in Phase 2, and a stable ordering keeps the prompt-
        cache key identical across runs (development plan §4.2).
        """
        return [skill.to_anthropic_tool() for skill in self.all()]

    def __len__(self) -> int:
        return len(_SKILLS)

    def __contains__(self, name: object) -> bool:
        return name in _SKILLS


def get_registry() -> SkillRegistry:
    """Return the process-wide skill registry, running discovery on first call.

    This is the single public entry point of the skills layer.  Discovery
    is triggered here (not at module import) so that merely importing
    ``skills.registry`` — e.g. from a test that only exercises the
    decorator — does not pull in every native skill and its dependencies.
    """
    _discover()
    return SkillRegistry()
