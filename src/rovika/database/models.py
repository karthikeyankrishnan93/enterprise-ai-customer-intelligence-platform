"""SQLAlchemy ORM models for the Rovika Enterprise AI Platform."""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column
from rovika.database.base import Base

def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)

class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    company_name: Mapped[str] = mapped_column(String(255), nullable=False)
    industry: Mapped[str | None] = mapped_column(String(100))
    region: Mapped[str | None] = mapped_column(String(100))
    country: Mapped[str | None] = mapped_column(String(100))

    signup_date: Mapped[datetime | None] = mapped_column(Date)
    plan_type: Mapped[str | None] = mapped_column(String(50))
    contract_type: Mapped[str | None] = mapped_column(String(50))

    employee_count: Mapped[int | None] = mapped_column(Integer)
    monthly_fee: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))
    seats_purchased: Mapped[int | None] = mapped_column(Integer)
    seats_active: Mapped[int | None] = mapped_column(Integer)

    usage_hours_30d: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))
    payment_delays_90d: Mapped[int | None] = mapped_column(Integer)
    support_tickets_90d: Mapped[int | None] = mapped_column(Integer)

    last_activity_date: Mapped[datetime | None] = mapped_column(Date)
    renewal_date: Mapped[datetime | None] = mapped_column(Date)
    churned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    country_api_name: Mapped[str | None] = mapped_column(String(150))
    capital: Mapped[str | None] = mapped_column(String(150))
    country_region: Mapped[str | None] = mapped_column(String(100))
    country_income_level: Mapped[str | None] = mapped_column(String(100))
    country_lending_type: Mapped[str | None] = mapped_column(String(100))
    country_latitude: Mapped[Decimal | None] = mapped_column(Numeric(10, 6))
    country_longitude: Mapped[Decimal | None] = mapped_column(Numeric(10, 6))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    __table_args__ = (
        CheckConstraint(
            "employee_count IS NULL OR employee_count >= 0",
            name="employee_count_nonnegative",
        ),
        CheckConstraint(
            "monthly_fee IS NULL OR monthly_fee >= 0",
            name="monthly_fee_nonnegative",
        ),
        CheckConstraint(
            "seats_purchased IS NULL OR seats_purchased >= 0",
            name="seats_purchased_nonnegative",
        ),
        CheckConstraint(
            "seats_active IS NULL OR seats_active >= 0",
            name="seats_active_nonnegative",
        ),
        Index("ix_customers_company_name", "company_name"),
        Index("ix_customers_country", "country"),
        Index("ix_customers_churned", "churned"),
    )

class Product(Base):
    __tablename__ = "products"

    product_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    product_name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str | None] = mapped_column(String(100))
    unit_price: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "unit_price >= 0",
            name="unit_price_nonnegative",
        ),
        Index("ix_products_category", "category"),
    )

class SalesTransaction(Base):
    __tablename__ = "sales_transactions"

    transaction_id: Mapped[str] = mapped_column(String(50), primary_key=True)

    customer_id: Mapped[str] = mapped_column(
        ForeignKey("customers.customer_id", ondelete="RESTRICT"),
        nullable=False,
    )
    product_id: Mapped[str] = mapped_column(
        ForeignKey("products.product_id", ondelete="RESTRICT"),
        nullable=False,
    )

    transaction_date: Mapped[datetime] = mapped_column(Date, nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    discount_pct: Mapped[Decimal] = mapped_column(Numeric(6, 4), default=0)
    total_amount: Mapped[Decimal] = mapped_column(Numeric(14, 2), nullable=False)
    payment_status: Mapped[str | None] = mapped_column(String(50))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "quantity > 0",
            name="quantity_positive",
        ),
        CheckConstraint(
            "unit_price >= 0",
            name="unit_price_nonnegative",
        ),
        CheckConstraint(
            "total_amount >= 0",
            name="total_amount_nonnegative",
        ),
        CheckConstraint(
            "discount_pct >= 0 AND discount_pct <= 1",
            name="discount_pct_range",
        ),
        Index("ix_sales_customer_id", "customer_id"),
        Index("ix_sales_product_id", "product_id"),
        Index("ix_sales_transaction_date", "transaction_date"),
    )

class SupportTicket(Base):
    __tablename__ = "support_tickets"

    ticket_id: Mapped[str] = mapped_column(String(50), primary_key=True)

    customer_id: Mapped[str] = mapped_column(
        ForeignKey("customers.customer_id", ondelete="RESTRICT"),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    subject: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)

    category: Mapped[str | None] = mapped_column(String(100))
    priority: Mapped[str | None] = mapped_column(String(50))
    sentiment: Mapped[str | None] = mapped_column(String(50))
    intent: Mapped[str | None] = mapped_column(String(100))
    status: Mapped[str | None] = mapped_column(String(50))
    resolution_hours: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))

    __table_args__ = (
        CheckConstraint(
            "resolution_hours IS NULL OR resolution_hours >= 0",
            name="resolution_hours_nonnegative",
        ),
        Index("ix_tickets_customer_id", "customer_id"),
        Index("ix_tickets_created_at", "created_at"),
        Index("ix_tickets_priority", "priority"),
    )

class Employee(Base):
    __tablename__ = "employees"

    employee_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), unique=True)
    department: Mapped[str | None] = mapped_column(String(100))
    job_title: Mapped[str | None] = mapped_column(String(150))
    hire_date: Mapped[datetime | None] = mapped_column(Date)
    employment_status: Mapped[str | None] = mapped_column(String(50))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

class Document(Base):
    __tablename__ = "documents"

    document_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_type: Mapped[str | None] = mapped_column(String(50))
    source_path: Mapped[str | None] = mapped_column(Text)
    document_category: Mapped[str | None] = mapped_column(String(100))
    document_date: Mapped[datetime | None] = mapped_column(Date)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    __table_args__ = (
        Index("ix_documents_filename", "filename"),
        Index("ix_documents_category", "document_category"),
    )

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    chunk_id: Mapped[str] = mapped_column(String(100), primary_key=True)

    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(VECTOR(384))

    page_number: Mapped[int | None] = mapped_column(Integer)
    section_name: Mapped[str | None] = mapped_column(String(255))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        Index("ix_document_chunks_document_id", "document_id"),
    )

class Conversation(Base):
    __tablename__ = "conversations"

    conversation_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(100), nullable=False)
    title: Mapped[str | None] = mapped_column(String(500))
    summary: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    __table_args__ = (
        Index("ix_conversations_user_id", "user_id"),
    )

class ConversationMessage(Base):
    __tablename__ = "conversation_messages"

    message_id: Mapped[str] = mapped_column(String(100), primary_key=True)

    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
    )

    role: Mapped[str] = mapped_column(String(30), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    token_count: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "role IN ('system', 'user', 'assistant', 'tool')",
            name="role_allowed",
        ),
        Index("ix_messages_conversation_id", "conversation_id"),
        Index("ix_messages_created_at", "created_at"),
    )

class AgentRun(Base):
    __tablename__ = "agent_runs"

    run_id: Mapped[str] = mapped_column(String(100), primary_key=True)

    conversation_id: Mapped[str | None] = mapped_column(
        ForeignKey("conversations.conversation_id", ondelete="SET NULL")
    )

    user_id: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    input_text: Mapped[str | None] = mapped_column(Text)
    output_text: Mapped[str | None] = mapped_column(Text)

    total_steps: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=0, nullable=False
    )

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "total_steps >= 0",
            name="total_steps_nonnegative",
        ),
        CheckConstraint(
            "total_tokens >= 0",
            name="total_tokens_nonnegative",
        ),
        CheckConstraint(
            "estimated_cost >= 0",
            name="estimated_cost_nonnegative",
        ),
        Index("ix_agent_runs_user_id", "user_id"),
        Index("ix_agent_runs_status", "status"),
    )

class PendingAction(Base):
    __tablename__ = "pending_actions"

    action_id: Mapped[str] = mapped_column(String(100), primary_key=True)

    run_id: Mapped[str] = mapped_column(
        ForeignKey("agent_runs.run_id", ondelete="CASCADE"),
        nullable=False,
    )

    action_type: Mapped[str] = mapped_column(String(100), nullable=False)
    action_payload: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False
    )
    approval_status: Mapped[str] = mapped_column(
        String(30), default="pending", nullable=False
    )

    requested_by: Mapped[str] = mapped_column(String(100), nullable=False)
    reviewed_by: Mapped[str | None] = mapped_column(String(100))
    review_comment: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "approval_status IN ('pending', 'approved', 'rejected')",
            name="approval_status_allowed",
        ),
        Index("ix_pending_actions_run_id", "run_id"),
        Index("ix_pending_actions_status", "approval_status"),
    )

class AuditLog(Base):
    __tablename__ = "audit_logs"

    audit_id: Mapped[str] = mapped_column(String(100), primary_key=True)

    run_id: Mapped[str | None] = mapped_column(
        ForeignKey("agent_runs.run_id", ondelete="SET NULL")
    )

    user_id: Mapped[str | None] = mapped_column(String(100))
    action: Mapped[str] = mapped_column(String(150), nullable=False)
    tool_name: Mapped[str | None] = mapped_column(String(100))
    risk_level: Mapped[str | None] = mapped_column(String(30))
    status: Mapped[str | None] = mapped_column(String(50))

    details: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    __table_args__ = (
        Index("ix_audit_logs_run_id", "run_id"),
        Index("ix_audit_logs_created_at", "created_at"),
        Index("ix_audit_logs_action", "action"),
    )