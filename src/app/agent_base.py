# src/app/agent_base.py
from abc import ABC, abstractmethod
from typing import List, Dict


class BaseChartAnalysisAgent(ABC):
    @abstractmethod
    def analyze(self, chart_summaries: List[Dict]) -> str: ...
