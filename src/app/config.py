from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    notebook_dir: Path = Path("notebooks")
    model_name: str = "gpt-4o-mini"  # or whatever LLM you use
