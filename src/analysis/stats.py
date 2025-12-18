def compute_basic_stats(values: list[float]) -> dict:
    """
    Computes simple statistics for a numeric list.
    """
    if not values:
        return {}

    return {
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }
