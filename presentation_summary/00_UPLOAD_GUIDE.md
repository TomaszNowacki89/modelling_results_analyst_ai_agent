# NotebookLM Upload Guide (read me first — do NOT upload this file)

This folder is the curated source set for building the presentation. To keep NotebookLM
focused and avoid diluting the pitch with repo noise, **upload exactly the set below and
nothing else.**

## ✅ Upload these (the tight, sufficient set)

**Narrative spine (always upload):**
1. `presentation_summary/01_executive_overview.md`
2. `presentation_summary/02_pseudocode_walkthrough.md`
3. `presentation_summary/03_agentic_patterns_and_pitch.md`
4. `presentation_summary/04_worked_example.md`

**Grounding depth (upload so Q&A and detail stay accurate):**
5. `docs/architecture.md`
6. `docs/modules.md`
7. `src/agent/rules.md`

That's **7 files**. They cover the problem, the architecture, the mechanics, a concrete
real-numbers example, the patterns/pitch, and the actual business rules — enough for a
full deep-dive plus accurate follow-up answers.

> **Markdown or PDF?** Every file here has a PDF twin in `presentation_summary/pdf/`
> (NotebookLM tends to prefer PDFs). The 7-file set maps to:
> `pdf/01_executive_overview.pdf`, `pdf/02_pseudocode_walkthrough.pdf`,
> `pdf/03_agentic_patterns_and_pitch.pdf`, `pdf/04_worked_example.pdf`,
> `pdf/grounding_architecture.pdf`, `pdf/grounding_modules.pdf`,
> `pdf/grounding_rules.pdf`. Upload whichever format you prefer — the content is
> identical. (To regenerate the PDFs after editing the Markdown, re-run the
> Markdown → HTML → headless-Chromium conversion.)

## 🖼 Diagrams (for your slides, not for NotebookLM)

- `presentation_summary/diagrams/01_pipeline.svg`
- `presentation_summary/diagrams/02_rag_decision.svg`
- `presentation_summary/diagrams/03_governance_loops.svg`
- Editable Mermaid source + render notes: `presentation_summary/05_diagrams.md`

NotebookLM reads text, not images — put the SVGs in your deck directly. (You *can* upload
`05_diagrams.md` if you want NotebookLM aware of the diagram structure, but it's optional.)

## 🚫 Deliberately excluded (would add noise, not signal)

- `BACKLOG.md`, `pilot_readiness_review.md`, `progress_log.md`, `docs/old_reviews/*` —
  planning/history/review chatter that dilutes the pitch narrative.
- Raw `src/**/*.py` and `scripts/**` — NotebookLM reasons better over the prose docs,
  which already describe every module faithfully.
- `data/`, notebooks, config, CI files — not presentation material.
- This guide (`00_UPLOAD_GUIDE.md`) and `05_diagrams.md` — meta, not content.

## Tip

If NotebookLM starts over-indexing on mechanics at the expense of the "why", temporarily
drop files 5–6 and regenerate from just the four `presentation_summary/*` narrative files
plus `rules.md` — that biases it back toward the persuasion story.
