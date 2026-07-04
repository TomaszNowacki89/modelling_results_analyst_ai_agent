# Presentation Diagrams (Mermaid)

> Three slide-ready diagrams for the deep-dive. Each block below is **Mermaid** source.
>
> **Pre-rendered SVG and PNG are already in `presentation_summary/diagrams/`** — drop
> them straight into slides (PNG at 3× / 2352px wide for tools that import raster more
> cleanly; SVG for infinitely scalable vector):
> - `diagrams/01_pipeline.svg` · `diagrams/01_pipeline.png`
> - `diagrams/02_rag_decision.svg` · `diagrams/02_rag_decision.png`
> - `diagrams/03_governance_loops.svg` · `diagrams/03_governance_loops.png`
>
> **To re-theme or edit:** paste the matching Mermaid block below into
> <https://mermaid.live> and export a fresh SVG/PNG, or just screenshot it (GitHub
> renders these inline in this file). All three are editable text.
>
> Suggested use: Diagram 1 for "how one run works", Diagram 2 for "how the colour is
> decided" (pairs with the worked example in file 4), Diagram 3 for "why it stays
> trustworthy over time".

---

## Diagram 1 — The observe → think → act pipeline

The core loop: deterministic Python does all the computation, the LLM makes the call, and
the Python RAG engine shadows it as a silent cross-check.

```mermaid
flowchart TB
    DB[("simulation.db")] --> OBS

    subgraph OBS["1 - OBSERVE  (pure Python, no LLM)"]
        direction TB
        F["fetch current + previous period"]
        S["stats: 26-week baseline<br/>mean / sigma / range"]
        C["change: period-on-period %"]
        T["trend: market alignment"]
        PR["Python RAG engine<br/>4 conditions to colour"]
        F --> S --> PR
        F --> C --> PR
        F --> T --> PR
    end

    subgraph THINK["2 - THINK  (single LLM call)"]
        direction TB
        AN["anonymise names<br/>+ randomise order"]
        RULES["rules.md + few-shot overrides<br/>cached system prompt"]
        LLM["Claude Haiku 4.5<br/>forced tool-use to structured verdict"]
        AN --> LLM
        RULES --> LLM
    end

    subgraph ACT["3 - ACT"]
        direction TB
        RPT["print report:<br/>verdict + narrative + client summary + cost"]
        AUD[("rag_audit.db<br/>LLM vs Python + conditions")]
        LOG[("3-tier logs<br/>tags / session / traces")]
    end

    OBS --> THINK --> ACT
    LLM -->|"authoritative verdict"| RPT
    LLM --> AUD
    PR -.->|"silent cross-check"| AUD
    ACT --> ALERT{{"agreement drift alert"}}
```

---

## Diagram 2 — How the RAG colour is decided

Every colour reduces to four inspectable booleans. This is the exact logic traced in the
worked example (file 4): Babyfun landed at 0-unmet GREEN, Happybaby at 3-unmet with C2
still met = SPECIAL YELLOW.

```mermaid
flowchart TB
    START["Evaluate 4 conditions per company:<br/>C1 stat range | C2 market trend<br/>C3 relative change | C4 data share"] --> N{"How many<br/>conditions unmet?"}
    N -->|"0"| G["GREEN - safe to accept"]
    N -->|"1"| ONE{"C3 only, with<br/>green override?"}
    ONE -->|"yes"| G
    ONE -->|"no"| GN["GREEN with note"]
    N -->|"2"| Y["YELLOW - review recommended"]
    N -->|"3"| THREE{"Is C2 market trend<br/>the one still met?"}
    THREE -->|"yes"| SY["SPECIAL YELLOW<br/>market aligned but stats poor - escalate"]
    THREE -->|"no"| R1["RED - do not accept"]
    N -->|"4"| R2["RED - do not accept"]
```

---

## Diagram 3 — The trust & governance loops

What makes it more than "an LLM guessing": the run feeds monitoring, humans feed
calibration back in, an independent holdout measures accuracy, and the rules improve under
human sign-off.

```mermaid
flowchart LR
    RUN["Weekly agent run"] --> AUDIT[("rag_audit.db<br/>LLM vs Python")]
    RUN --> HITL["Human review<br/>(--review)"]

    AUDIT --> LB["MLOps leaderboard<br/>4 levels"]
    AUDIT --> DRIFT{{"agreement<br/>drift alert"}}

    HITL -->|"overrides"| FEW["few-shot calibration"]
    FEW -.->|"injected into next prompt"| RUN

    subgraph REF["rules governance cycle  (--refine-rules)"]
        direction TB
        EV["gather evidence:<br/>disagreements + overrides + tags"]
        PROP["Sonnet proposes rule edits"]
        REV["analyst accept / edit / reject"]
        BT["shadow backtest<br/>vs holdout labels"]
        CONF["analyst confirms"]
        EV --> PROP --> REV --> BT --> CONF
    end

    AUDIT --> EV
    HITL --> EV
    CONF -->|"approved"| RULES["rules.md updated<br/>+ governance log"]
    RULES -.->|"read every run"| RUN

    HOLD[("holdout.db<br/>analyst ground truth")] --> EVAL["evaluate.py<br/>accuracy / precision / recall / F1"]
    HOLD --> BT
```

---

## Rendering notes

- **mermaid.live** gives the cleanest export (SVG scales perfectly in slides; PNG at 2–3×
  for raster decks).
- If a label wraps awkwardly in your renderer, shorten the text inside the quotes — the
  structure will hold.
- Colour: these use default theming for portability. If your deck has a palette, set it in
  mermaid.live's config panel (`theme: base` + `themeVariables`) rather than editing each
  node.
