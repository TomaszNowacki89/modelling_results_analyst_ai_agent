# src/app/agent_openai.py
import os
from typing import List, Dict

from openai import OpenAI

from app.agent_base import BaseChartAnalysisAgent
from app.prompt_builder import build_chart_prompt


class OpenAIChartAnalysisAgent(BaseChartAnalysisAgent):
    def __init__(self, model_name: str = "gpt-4.1-mini"):
        api_key = os.environ["OPENAI_API_KEY"]
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name

    def analyze(self, chart_summaries: List[Dict]) -> str:
        prompt = build_chart_prompt(chart_summaries)

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You are a precise data analyst."},
                {"role": "user", "content": prompt},
            ],
        )

        return response.choices[0].message.content
