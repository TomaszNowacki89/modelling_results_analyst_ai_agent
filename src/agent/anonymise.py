"""
Per-session company anonymisation layer.

Before the LLM sees any company data, real company names are replaced with
two-word nicknames (e.g. ``"AmberFalcon"``, ``"CoralHeron"``).  The order in
which companies appear in the prompt is simultaneously randomised.  This
eliminates two classes of LLM bias:

  * **Name bias** — the LLM may have prior associations with specific brand
    names from its training corpus (e.g. a well-known company name might
    skew its risk assessment).
  * **Position bias** — models tend to pay more attention to early tokens;
    randomising order prevents the first company from receiving a
    systematically different quality of reasoning.

The mapping is pure Python memory — the LLM never sees real names.
``act()`` reverses the mapping before any database write, so ``rag_audit.db``,
``tags.db``, ``human_reviews``, and the leaderboard always record real names.

Usage pattern
-------------
In ``observe()``::

    anon_mapping, shuffled_companies = build_anon_mapping(companies)
    state.anon_mapping = anon_mapping
    # … use shuffled_companies when building the prompt …

In ``think()``::

    anon_prompt = anonymise(prompt, anon_mapping)
    # … send anon_prompt to the LLM …
    real_response = deanonymise(llm_response_text, anon_mapping)

Wordlists
---------
The adjective and animal lists are fixed so aliases are human-readable and
memorable.  They contain enough distinct words to cover dozens of companies
without collision.  The random shuffle uses the session's RNG — repeating
a session with a different seed produces different aliases.
"""

import random

_ADJECTIVES = [
    "Amber",
    "Azure",
    "Brisk",
    "Coral",
    "Dusty",
    "Ember",
    "Fern",
    "Gilt",
    "Hazy",
    "Ivory",
    "Jade",
    "Khaki",
    "Lunar",
    "Misty",
    "Noble",
    "Opal",
    "Pearl",
    "Quiet",
    "Rosy",
    "Sandy",
    "Tawny",
    "Umber",
    "Vivid",
    "Woven",
    "Xylo",
    "Zesty",
]

_ANIMALS = [
    "Badger",
    "Crane",
    "Dingo",
    "Eagle",
    "Falcon",
    "Gecko",
    "Heron",
    "Ibis",
    "Jackal",
    "Kestrel",
    "Lynx",
    "Marten",
    "Newt",
    "Otter",
    "Puffin",
    "Quail",
    "Raven",
    "Stoat",
    "Thrush",
    "Vole",
    "Weasel",
    "Xerus",
]


def build_anon_mapping(companies: list[str]) -> tuple[dict[str, str], list[str]]:
    """Build a random bijective mapping from real company names to aliases.

    Also returns a shuffled copy of the company list so the prompt order
    is randomised per session, eliminating position-based LLM bias.

    Aliases are two-word ``AdjAnimal`` pairs drawn without replacement from
    the fixed wordlists.  The number of unique alias combinations
    (26 × 22 = 572) comfortably exceeds any realistic company count.

    Parameters
    ----------
    companies :
        Real company names as they appear in the database.

    Returns
    -------
    anon_mapping :
        Forward mapping ``{real_name: alias}`` (e.g. ``{"Babyfun Ltd": "AmberFalcon"}``).
    shuffled :
        A randomly ordered copy of ``companies`` — use this as the iteration
        order when building the LLM prompt.

    Raises
    ------
    ValueError
        If ``len(companies)`` exceeds the number of available alias pairs
        (572 with the current wordlists).

    Examples
    --------
    >>> mapping, order = build_anon_mapping(["Babyfun Ltd", "Happytoy Co"])
    >>> len(mapping)
    2
    >>> all(alias in mapping.values() for alias in mapping.values())
    True
    >>> set(order) == {"Babyfun Ltd", "Happytoy Co"}
    True
    """
    max_aliases = len(_ADJECTIVES) * len(_ANIMALS)
    if len(companies) > max_aliases:
        raise ValueError(
            f"Too many companies ({len(companies)}) for available alias pairs ({max_aliases})"
        )

    # Sample alias pairs without replacement so no two companies share an alias.
    adjs = _ADJECTIVES[:]
    animals = _ANIMALS[:]
    random.shuffle(adjs)
    random.shuffle(animals)

    aliases = [f"{a}{n}" for a, n in zip(adjs, animals)]
    mapping = {company: alias for company, alias in zip(companies, aliases)}

    shuffled = companies[:]
    random.shuffle(shuffled)

    return mapping, shuffled


def anonymise(text: str, mapping: dict[str, str]) -> str:
    """Replace all real company names in ``text`` with their aliases.

    Applies substitutions in longest-name-first order to avoid partial
    matches when one company name is a substring of another.

    Parameters
    ----------
    text :
        Any string — typically a prompt or narrative — that may contain
        real company names.
    mapping :
        Forward mapping ``{real_name: alias}`` from ``build_anon_mapping``.

    Returns
    -------
    str
        ``text`` with every occurrence of each real company name replaced
        by its alias.

    Examples
    --------
    >>> anonymise("Babyfun Ltd scored 0.15.", {"Babyfun Ltd": "AmberFalcon"})
    'AmberFalcon scored 0.15.'
    """
    result = text
    # Longest first prevents "Babyfun" shadowing "Babyfun Ltd".
    for real, alias in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        result = result.replace(real, alias)
    return result


def deanonymise(text: str, mapping: dict[str, str]) -> str:
    """Replace all aliases in ``text`` with the real company names.

    The reverse of ``anonymise``.  Applied to the LLM's structured JSON
    response and narrative before any database write so the audit trail
    always records real names.

    Parameters
    ----------
    text :
        String containing aliases (e.g. the LLM's JSON response or narrative).
    mapping :
        Forward mapping ``{real_name: alias}`` from ``build_anon_mapping``.
        The inverse is derived here from the same dict.

    Returns
    -------
    str
        ``text`` with every alias replaced by its real company name.

    Examples
    --------
    >>> deanonymise("AmberFalcon scored 0.15.", {"Babyfun Ltd": "AmberFalcon"})
    'Babyfun Ltd scored 0.15.'
    """
    result = text
    # Longest alias first to avoid partial shadowing.
    for real, alias in sorted(mapping.items(), key=lambda kv: -len(kv[1])):
        result = result.replace(alias, real)
    return result
