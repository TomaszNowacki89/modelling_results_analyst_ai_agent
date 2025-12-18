def extract_plotly_figures(notebook_json: dict) -> list[dict]:
    """
    Extracts Plotly figure JSON objects from a notebook.
    """
    figures = []

    for cell in notebook_json.get("cells", []):
        for output in cell.get("outputs", []):
            if "data" in output and isinstance(output["data"], dict):
                # Plotly figures appear under "application/vnd.plotly.v1+json"
                for mime, content in output["data"].items():
                    if "plotly" in mime:
                        figures.append(content)

    return figures
