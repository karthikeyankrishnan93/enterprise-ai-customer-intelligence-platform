from __future__ import annotations

from datetime import date
from typing import Any, Literal
import requests

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rovika.agent.tool_registry import ToolRegistry, ToolRisk
from rovika.database.models import SalesTransaction
from rovika.ml.inference import get_model_service
from rovika.api.routes.search import get_retrieval_service


class SalesQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_date: date | None = None
    end_date: date | None = None
    customer_id: str | None = Field(default=None, min_length=1, max_length=50)


class KnowledgeSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=5000)
    limit: int = Field(default=5, ge=1, le=10)


class ChurnPredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any] = Field(min_length=1)


class TicketPredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_text: str = Field(min_length=1, max_length=10000)


class LiveDataInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_currency: str = Field(pattern=r"^[A-Z]{3}$")
    quote_currency: str = Field(pattern=r"^[A-Z]{3}$")


class DraftEmailInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipient: str = Field(min_length=3, max_length=254)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=10000)


class SendEmailInput(DraftEmailInput):
    pass


class UpdateCRMInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str = Field(min_length=1, max_length=50)
    fields: dict[str, Any] = Field(min_length=1)


class GenerateReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report_type: Literal["sales", "customer_support", "agent_summary"]
    summary: str = Field(min_length=1, max_length=5000)


def register_read_tools(
    registry: ToolRegistry,
    session: AsyncSession,
) -> ToolRegistry:
    """Register all Rovika agent tools with explicit risk classifications."""

    async def query_sales_db(
        start_date: date | None = None,
        end_date: date | None = None,
        customer_id: str | None = None,
    ) -> dict[str, Any]:
        if start_date and end_date and start_date > end_date:
            raise ValueError("start_date cannot be later than end_date.")

        statement = select(
            func.count(SalesTransaction.transaction_id).label("transaction_count"),
            func.coalesce(func.sum(SalesTransaction.total_amount), 0).label("total_revenue"),
            func.coalesce(func.avg(SalesTransaction.total_amount), 0).label(
                "average_transaction_value"
            ),
        )
        if start_date:
            statement = statement.where(SalesTransaction.transaction_date >= start_date)
        if end_date:
            statement = statement.where(SalesTransaction.transaction_date <= end_date)
        if customer_id:
            statement = statement.where(SalesTransaction.customer_id == customer_id)

        row = (await session.execute(statement)).one()
        return {
            "transaction_count": int(row.transaction_count),
            "total_revenue": float(row.total_revenue),
            "average_transaction_value": float(row.average_transaction_value),
            "filters": {
                "start_date": start_date,
                "end_date": end_date,
                "customer_id": customer_id,
            },
        }

    def search_knowledge_base(query: str, limit: int = 5) -> dict[str, Any]:
        return get_retrieval_service().search(query=query, limit=limit)

    def predict_customer_churn(features: dict[str, Any]) -> dict[str, Any]:
        return get_model_service().predict_churn(features)

    def predict_ticket(ticket_text: str) -> dict[str, str]:
        return get_model_service().predict_ticket(ticket_text)

    def fetch_live_data(
        base_currency: str,
        quote_currency: str,
    ) -> dict[str, Any]:
        if base_currency == quote_currency:
            raise ValueError("Base and quote currencies must be different.")

        url = (
            "https://api.frankfurter.dev/v2/rate/"
            f"{base_currency}/{quote_currency}"
        )
        response = requests.get(url, timeout=8)
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict) or "rate" not in data:
            raise ValueError("Live API returned an invalid response.")

        return {
            "provider": "Frankfurter",
            "base_currency": base_currency,
            "quote_currency": quote_currency,
            "rate": data["rate"],
            "date": data.get("date"),
        }

    def draft_email(
        recipient: str,
        subject: str,
        body: str,
    ) -> dict[str, Any]:
        return {
            "status": "draft_created",
            "mock": True,
            "recipient": recipient,
            "subject": subject,
            "body": body,
            "message": "Draft created only. No email was sent.",
        }

    def send_email(
        recipient: str,
        subject: str,
        body: str,
    ) -> dict[str, Any]:
        return {
            "status": "mock_sent",
            "mock": True,
            "recipient": recipient,
            "subject": subject,
            "message": "Mock email execution completed after approval.",
        }

    def update_crm(
        customer_id: str,
        fields: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "status": "mock_updated",
            "mock": True,
            "customer_id": customer_id,
            "updated_fields": fields,
            "message": "Mock CRM update completed after approval.",
        }

    def generate_report(
        report_type: str,
        summary: str,
    ) -> dict[str, Any]:
        return {
            "report_type": report_type,
            "summary": summary,
            "generated": True,
            "mock": False,
        }

    definitions = [
        ("query_sales_db", "Read-only sales analytics with optional date and customer filters.", SalesQueryInput, query_sales_db, ToolRisk.READ),
        ("search_knowledge_base", "Search company knowledge documents using hybrid retrieval.", KnowledgeSearchInput, search_knowledge_base, ToolRisk.READ),
        ("predict_customer_churn", "Predict customer churn using the trained ML model.", ChurnPredictionInput, predict_customer_churn, ToolRisk.READ),
        ("predict_ticket", "Predict support ticket category, priority, sentiment and intent.", TicketPredictionInput, predict_ticket, ToolRisk.READ),
        ("fetch_live_data", "Fetch a live currency exchange rate from the Frankfurter API.", LiveDataInput, fetch_live_data, ToolRisk.READ),
        ("draft_email", "Create an email draft without sending it.", DraftEmailInput, draft_email, ToolRisk.READ),
        ("send_email", "Send a mock email. Human approval is mandatory before execution.", SendEmailInput, send_email, ToolRisk.SEND_DELETE),
        ("update_crm", "Update a mock CRM customer record. Human approval is mandatory.", UpdateCRMInput, update_crm, ToolRisk.WRITE),
        ("generate_report", "Generate a structured summary report.", GenerateReportInput, generate_report, ToolRisk.READ),
    ]

    for name, description, input_model, handler, risk in definitions:
        registry.register(
            name=name,
            description=description,
            input_model=input_model,
            handler=handler,
            risk=risk,
        )

    return registry
