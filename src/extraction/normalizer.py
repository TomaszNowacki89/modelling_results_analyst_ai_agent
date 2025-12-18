def normalize_figure(fig: dict) -> dict:
    """
    Converts raw Plotly JSON into a compact, LLM-friendly structure.
    """
    return {
        "title": fig.get("layout", {}).get("title", {}).get("text", "Untitled"),
        "type": fig.get("data", [{}])[0].get("type", "unknown"),
        "traces": len(fig.get("data", [])),
        "fields": list(fig.get("data", [{}])[0].keys()),
        "raw": fig,  # optional: remove if too large
    }
