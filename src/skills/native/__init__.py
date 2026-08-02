"""
Native (built-in) skills package.

Every module in this directory is imported by ``skills.registry._discover()``
when ``get_registry()`` is first called.  A module registers its skill by
decorating a ``Skill`` subclass with ``@register_skill`` — nothing else is
required; there is no central list to update.

To add a new skill, copy the structure of an existing module here
(``metric_history.py`` is the reference example) and see the step-by-step
guide in ``docs/skills_layer.md``.
"""
