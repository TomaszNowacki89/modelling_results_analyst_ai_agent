# src/app/main.py
import os

from app.config import Settings
from app.agent import OpenAIChartAnalysisAgent
from ingestion.scanner import find_notebooks
from ingestion.loader_ipynb import load_ipynb
from extraction.plotly_extractor import extract_plotly_figures
from extraction.normalizer import normalize_figure
from analysis.summarizer import summarize_figure


def get_agent(provider: str):
    provider = provider.lower()
    if provider == "openai":
        return OpenAIChartAnalysisAgent()
    raise ValueError(f"Unknown provider: {provider}")


def run():
    settings = Settings()
    provider = os.getenv("LLM_PROVIDER", "openai")
    agent = get_agent(provider)

    notebooks = find_notebooks(settings.notebook_dir)

    for nb_path in notebooks:
        nb = load_ipynb(nb_path)
        figures = extract_plotly_figures(nb)
        normalized = [normalize_figure(fig) for fig in figures]
        summaries = [summarize_figure(n) for n in normalized]

        insights = agent.analyze(summaries)

        print(f"\n=== Analysis for {nb_path} using {provider} ===")
        print(insights)


if __name__ == "__main__":
    run()
