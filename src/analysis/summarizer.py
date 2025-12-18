def summarize_figure(normalized: dict) -> dict:
    """
    Creates a structured summary of a normalized figure.
    """
    return {
        "title": normalized["title"],
        "type": normalized["type"],
        "trace_count": normalized["traces"],
        "fields": normalized["fields"],
    }
