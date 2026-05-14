from enum import Enum

from pydantic import BaseModel

from data.db_fetcher import ProductionData


class ChangeCategory(str, Enum):
    large_positive = "large_positive"
    considerable_positive = "considerable_positive"
    medium_positive = "medium_positive"
    small = "small"
    medium_negative = "medium_negative"
    considerable_negative = "considerable_negative"
    large_negative = "large_negative"


class MetricChange(BaseModel):
    current_value: float
    previous_value: float
    relative_change: float
    category: ChangeCategory


class CompanyChange(BaseModel):
    company: str
    period: int
    toys_sold: MetricChange
    wrmsle: MetricChange
    input_data_share: MetricChange
    wpse: MetricChange
    wpse_total: MetricChange


class PeriodChangeAssessment(BaseModel):
    prod_period: int
    assessments: list[CompanyChange]


def _categorise(change: float) -> ChangeCategory:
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
    relative = (current - previous) / abs(previous) * 100 if previous != 0 else 0.0
    return MetricChange(
        current_value=round(current, 4),
        previous_value=round(previous, 4),
        relative_change=round(relative, 2),
        category=_categorise(relative),
    )


def compute_period_change(data: ProductionData) -> PeriodChangeAssessment:
    """
    Computes period-on-period relative change for every metric and company
    using the current and previous production period values from ProductionData.
    """
    assessments = [
        CompanyChange(
            company=r.company,
            period=r.prod_period,
            toys_sold=_change(r.prod_period_modelled_result, r.previous_period_modelled_result),
            wrmsle=_change(r.prod_period_wrmsle, r.previous_period_wrmsle),
            input_data_share=_change(r.prod_period_input_data_share, r.previous_period_input_data_share),
            wpse=_change(r.prod_period_wpse, r.previous_period_wpse),
            wpse_total=_change(r.prod_period_wpse_total, r.previous_period_wpse_total),
        )
        for r in data.modelling_results
    ]

    return PeriodChangeAssessment(
        prod_period=data.modelling_results[0].prod_period if data.modelling_results else 0,
        assessments=assessments,
    )
