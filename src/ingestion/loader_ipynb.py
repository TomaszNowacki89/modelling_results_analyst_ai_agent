import json
from pathlib import Path


def load_ipynb(path: Path) -> dict:
    """
    Loads a Jupyter notebook (.ipynb) as a Python dict.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
