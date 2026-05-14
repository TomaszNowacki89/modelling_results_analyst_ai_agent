import os
import textwrap
from dataclasses import dataclass

from openai import OpenAI

from data.db_fetcher import MarketData, ModellingResult, ProductionData, fetch_production_data

_MODEL = "gpt-4o-mini"


@dataclass
class AgentState:
    data: ProductionData
    analysis: str = ""


class ModellingAgent:
    """Observe → Think → Act agent for weekly modelling results review."""

    def __init__(self) -> None:
        self._client = OpenAI(api_key=os.environ["OPEN_AI_API_KEY"])

    # ------------------------------------------------------------------
    # Observe
    # ------------------------------------------------------------------

    def observe(self) -> ProductionData:
        return fetch_production_data()

    # ------------------------------------------------------------------
    # Think
    # ------------------------------------------------------------------

    def think(self, data: ProductionData) -> str:
        prompt = _build_prompt(data)
        response = self._client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Act
    # ------------------------------------------------------------------

    def act(self, state: AgentState) -> None:
        """Print a structured report to stdout."""
        prod = state.data.modelling_results[0].prod_period if state.data.modelling_results else "N/A"
        print(f"\n{'=' * 60}")
        print(f"  Modelling Results Review — Production Period {prod}")
        print(f"{'=' * 60}")
        print(state.analysis)
        print(f"{'=' * 60}\n")

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------

    def run(self) -> str:
        data = self.observe()
        analysis = self.think(data)
        state = AgentState(data=data, analysis=analysis)
        self.act(state)
        return analysis


# ------------------------------------------------------------------
# Prompt helpers
# ------------------------------------------------------------------

_SYSTEM_PROMPT = textwrap.dedent("""\
    You are a precise data analyst reviewing weekly toy sales modelling results
    for a retail business. You receive structured data for the latest two
    production periods and must produce a concise, actionable report covering:

    1. Model accuracy — compare wrmsle to wrmsle_baseline. Flag if the model
       is not beating the baseline or if error is unusually high.
    2. Data quality — comment on input_data_share. Flag values below 0.80.
    3. Bias — interpret wpse and wpse_total. Consistent non-zero values
       indicate systematic over- or under-prediction.
    4. Sales trend — note week-on-week change in toys sold for each company
       and for the market.
    5. Overall assessment — one or two sentences summarising the health of
       the modelling run and any actions recommended.

    Be concise. Use bullet points within each section. Avoid repeating raw
    numbers more than necessary.
""")


def _fmt_modelling(r: ModellingResult) -> str:
    return textwrap.dedent(f"""\
        Company: {r.company}
          Production period : {r.prod_period}
          Previous period   : {r.previous_prod_period}
          Toys sold (prod)  : {r.prod_period_modelled_result}
          Toys sold (prev)  : {r.previous_period_modelled_result}
          wrmsle (prod)     : {r.prod_period_wrmsle}
          wrmsle_baseline   : {r.prod_period_wrmsle_baseline}
          input_data_share  : {r.prod_period_input_data_share}
          wpse (prod)       : {r.prod_period_wpse}
          wpse_total (prod) : {r.prod_period_wpse_total}
          wrmsle (prev)     : {r.previous_period_wrmsle}
          wpse (prev)       : {r.previous_period_wpse}
          wpse_total (prev) : {r.previous_period_wpse_total}
    """)


def _fmt_market(m: MarketData) -> str:
    return textwrap.dedent(f"""\
        Country: {m.country}
          Production period : {m.prod_period}
          Previous period   : {m.previous_period}
          Market sales (prod): {m.prod_period_sales}
          Market sales (prev): {m.previous_period_sales}
    """)


def _build_prompt(data: ProductionData) -> str:
    sections = ["## Modelling Results\n"]
    for r in data.modelling_results:
        sections.append(_fmt_modelling(r))

    sections.append("## Market Trend\n")
    for m in data.market_data:
        sections.append(_fmt_market(m))

    return "\n".join(sections)
