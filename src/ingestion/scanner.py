from pathlib import Path


def find_notebooks(directory: Path) -> list[Path]:
    """
    Returns a list of .ipynb or .html files in the directory.
    """
    return list(directory.glob("**/*.ipynb")) + list(directory.glob("**/*.html"))
