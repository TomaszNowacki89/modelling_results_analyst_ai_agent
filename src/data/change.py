"""
Period-on-period relative change computation for all modelling metrics.

For each company, this module computes the week-on-week relative percentage
change for every metric and labels it with a ``ChangeCategory`` based on
how large the swing is.  These categories feed directly into Condition 3
of the RAG engine (``rag.py``), which flags "large" changes (>50 % in either
direction) as potentially problematic.

Change category thresholds (percentage)
---------------------------------------
  > +50 %  →  large_positive
  > +30 %  →  considerable_positive
  > +15 %  →  medium_positive
  ≥ -15 %  →  small             (includes small negatives and positives ≤15 %)
  ≥ -30 %  →  medium_negative
  ≥ -50 %  →  considerable_negative
  < -50 %  →  large_negative
"""

from enum import Enum

from pydantic import BaseModel

from data.db_fetcher import ProductionData


class ChangeCategory(str, Enum):
    """Seven-level categorical label for the magnitude and sign of a relative change.

    Inheriting from ``str`` allows JSON serialisation without a custom encoder.

    The Condition 3 RAG check specifically targets ``large_positive`` and
    ``large_negative`` as the threshold for flagging a potential issue.
    The intermediate categories (considerable, medium) are informational
    and surfaced in the prompt to the LLM.
    """
    large_positive        = "large_positive"
    considerable_positive = "considerable_positive"
    medium_positive       = "medium_positive"
    small                 = "small"
    medium_negative       = "medium_negative"
    considerable_negative = "considerable_negative"
    large_negative        = "large_negative"


class MetricChange(BaseModel):
    """Relative change for one metric between two consecutive periods.

    Attributes
    ----------
    current_value :
        Metric value in the production period (rounded to 4 d.p.).
    previous_value :
        Metric value in the previous period (rounded to 4 d.p.).
    relative_change :
        ``(current - previous) / |previous| × 100`` (rounded to 2 d.p.).
        Zero when ``previous`` is zero to avoid division by zero.
    category :
        Categorical label based on ``relative_change`` thresholds.
    """
    current_value:   float
    previous_value:  float
    relative_change: float
    category:        ChangeCategory


class CompanyChange(BaseModel):
    """Period-on-period change for all metrics of one company.

    Attributes
    ----------
    company :
        Company name matching the database.
    period :
        Production period (YYWW) of the *current* values.
    toys_sold, wrmsle, input_data_share, wpse, wpse_total :
        One ``MetricChange`` per metric.
    """
    company:          str
    period:           int
    toys_sold:        MetricChange
    wrmsle:           MetricChange
    input_data_share: MetricChange
    wpse:             MetricChange
    wpse_total:       MetricChange


class PeriodChangeAssessment(BaseModel):
    """Collection of per-company change results for one production period.

    Attributes
    ----------
    prod_period :
        YYWW integer of the production period.
    assessments :
        One ``CompanyChange`` per company.
    """
    prod_period: int
    assessments: list[CompanyChange]


def _categorise(change: float) -> ChangeCategory:
    """Map a relative percentage change to a ``ChangeCategory`` label.

    The thresholds are business-defined: ±15 % is considered "small" (normal
    week-to-week volatility in toy retail), ±50 % is "large" and triggers a
    Condition 3 flag.

    Parameters
    ----------
    change :
        Relative percentage change, e.g. ``+25.0`` or ``-60.0``.

    Returns
    -------
    ChangeCategory

    Examples
    --------
    >>> _categorise(60.0)
    ChangeCategory.large_positive
    >>> _categorise(-5.0)
    ChangeCategory.small
    >>> _categorise(-55.0)
    ChangeCategory.large_negative
    """
    if change > 50:
        return ChangeCategory.large_positive
    if change > 30:
        return ChangeCategory.considerable_positive
    if change > 15:
        return ChangeCategory.medium_positive
    if change >= -15:
        return ChangeCategory.small
    if change >= -30:
        return ChangeCategory.medium_negative
    if change >= -50:
        return ChangeCategory.considerable_negative
    return ChangeCategory.large_negative


def _change(current: float, previous: float) -> MetricChange:
    """Compute the relative percentage change from ``previous`` to ``current``.

    Guard against ``previous == 0`` (which is valid for wpse/wpse_total) by
    returning 0.0 % instead of raising ``ZeroDivisionError``.  This is
    acceptable because a 0 → something transition has no meaningful
    percentage interpretation.

    Parameters
    ----------
    current :
        Metric value in the production period.
    previous :
        Metric value in the previous period.

    Returns
    -------
    MetricChange

    Examples
    --------
    >>> _change(0.15, 0.10)
    MetricChange(current_value=0.15, previous_value=0.1, relative_change=50.0, category=ChangeCategory.considerable_positive)
    >>> _change(0.0, 0.0)
    MetricChange(current_value=0.0, previous_value=0.0, relative_change=0.0, category=ChangeCategory.small)
    """
    # Use abs(previous) in the denominator so signed metrics like wpse
    # produce a correct magnitude regardless of sign direction.
    relative = (current - previous) / abs(previous) * 100 if previous != 0 else 0.0
    return MetricChange(
        current_value   = round(current,  4),
        previous_value  = round(previous, 4),
        relative_change = round(relative, 2),
        category        = _categorise(relative),
    )


def compute_period_change(data: ProductionData) -> PeriodChangeAssessment:
    """Compute period-on-period relative change for every metric and company.

    Reads the ``prod_period_*`` and ``previous_period_*`` fields from each
    ``ModellingResult`` in ``data`` and calls ``_change`` per metric pair.

    Parameters
    ----------
    data :
        ``ProductionData`` populated by ``fetch_production_data``.

    Returns
    -------
    PeriodChangeAssessment
        One ``CompanyChange`` per company, ordered as in ``data.modelling_results``.

    Examples
    --------
    >>> data = fetch_production_data()
    >>> pca = compute_period_change(data)
    >>> pca.assessments[0].wrmsle.relative_change   # e.g. +8.3
    8.3
    >>> pca.assessments[0].wrmsle.category
    ChangeCategory.small
    """
    assessments = [
        CompanyChange(
            company          = r.company,
            period           = r.prod_period,
            toys_sold        = _change(r.prod_period_modelled_result,      r.previous_period_modelled_result),
            wrmsle           = _change(r.prod_period_wrmsle,               r.previous_period_wrmsle),
            input_data_share = _change(r.prod_period_input_data_share,     r.previous_period_input_data_share),
            wpse             = _change(r.prod_period_wpse,                 r.previous_period_wpse),
            wpse_total       = _change(r.prod_period_wpse_total,           r.previous_period_wpse_total),
        )
        for r in data.modelling_results
    ]

    return PeriodChangeAssessment(
        # Guard for the empty-list edge case: prod_period defaults to 0 if
        # there are no modelling results (e.g. the database is empty).
        prod_period = data.modelling_results[0].prod_period if data.modelling_results else 0,
        assessments = assessments,
    )
