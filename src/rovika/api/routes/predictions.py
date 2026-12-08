"""Protected prediction API endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from rovika.api.dependencies import require_api_key
from rovika.ml.inference import get_model_service


router = APIRouter(
    tags=["Predictions"],
    dependencies=[Depends(require_api_key)],
)


class CustomerBaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    employee_count: float = Field(ge=0)
    monthly_fee: float = Field(ge=0)
    seats_purchased: float = Field(ge=0)
    seats_active: float = Field(ge=0)
    usage_hours_30d: float = Field(ge=0)

    industry: str
    region: str
    country: str
    plan_type: str
    contract_type: str


class ChurnRequest(CustomerBaseRequest):
    payment_delays_90d: float = Field(ge=0)
    support_tickets_90d: float = Field(ge=0)
    inactivity_days: float = Field(ge=0)


class RevenueRequest(CustomerBaseRequest):
    customer_tenure_days: float = Field(ge=0)


class SegmentationRequest(CustomerBaseRequest):
    pass


class TicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_text: str = Field(min_length=1, max_length=10000)


def _predict(method: Any, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return method(payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.post("/predict/churn")
def predict_churn(request: ChurnRequest) -> dict[str, Any]:
    """Predict whether a customer is likely to churn."""
    service = get_model_service()
    return _predict(
        service.predict_churn,
        request.model_dump(),
    )


@router.post("/predict/revenue")
def predict_revenue(request: RevenueRequest) -> dict[str, Any]:
    """Predict customer revenue."""
    service = get_model_service()
    return _predict(
        service.predict_revenue,
        request.model_dump(),
    )


@router.post("/predict/segmentation")
def predict_segmentation(
    request: SegmentationRequest,
) -> dict[str, Any]:
    """Assign a customer to a K-Means segment."""
    service = get_model_service()
    return _predict(
        service.predict_segment,
        request.model_dump(),
    )


@router.post("/predict/ticket")
def predict_ticket(request: TicketRequest) -> dict[str, Any]:
    """Classify ticket category, priority, sentiment and intent."""
    try:
        return get_model_service().predict_ticket(request.ticket_text)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
