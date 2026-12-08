"""create initial database schema

Revision ID: 9db2fa65b35a
Revises:
Create Date: 2026-12-05

"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import VECTOR

# Revision identifiers used by Alembic.
revision: str = "9db2fa65b35a"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    """Apply this database migration."""

    # Ensure pgvector is available before creating vector columns.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # Conversations
    op.create_table(
        "conversations",
        sa.Column("conversation_id", sa.String(length=100), nullable=False),
        sa.Column("user_id", sa.String(length=100), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=True),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint(
            "conversation_id",
            name=op.f("pk_conversations"),
        ),
    )
    op.create_index(
        "ix_conversations_user_id",
        "conversations",
        ["user_id"],
        unique=False,
    )

    # Customers
    op.create_table(
        "customers",
        sa.Column("customer_id", sa.String(length=50), nullable=False),
        sa.Column("company_name", sa.String(length=255), nullable=False),
        sa.Column("industry", sa.String(length=100), nullable=True),
        sa.Column("region", sa.String(length=100), nullable=True),
        sa.Column("country", sa.String(length=100), nullable=True),
        sa.Column("signup_date", sa.Date(), nullable=True),
        sa.Column("plan_type", sa.String(length=50), nullable=True),
        sa.Column("contract_type", sa.String(length=50), nullable=True),
        sa.Column("employee_count", sa.Integer(), nullable=True),
        sa.Column("monthly_fee", sa.Numeric(precision=12, scale=2), nullable=True),
        sa.Column("seats_purchased", sa.Integer(), nullable=True),
        sa.Column("seats_active", sa.Integer(), nullable=True),
        sa.Column("usage_hours_30d", sa.Numeric(precision=12, scale=2), nullable=True),
        sa.Column("payment_delays_90d", sa.Integer(), nullable=True),
        sa.Column("support_tickets_90d", sa.Integer(), nullable=True),
        sa.Column("last_activity_date", sa.Date(), nullable=True),
        sa.Column("renewal_date", sa.Date(), nullable=True),
        sa.Column("churned", sa.Boolean(), nullable=False),
        sa.Column("country_api_name", sa.String(length=150), nullable=True),
        sa.Column("capital", sa.String(length=150), nullable=True),
        sa.Column("country_region", sa.String(length=100), nullable=True),
        sa.Column("country_income_level", sa.String(length=100), nullable=True),
        sa.Column("country_lending_type", sa.String(length=100), nullable=True),
        sa.Column("country_latitude", sa.Numeric(precision=10, scale=6), nullable=True),
        sa.Column("country_longitude", sa.Numeric(precision=10, scale=6), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "employee_count IS NULL OR employee_count >= 0",
            name=op.f("ck_customers_employee_count_nonnegative"),
        ),
        sa.CheckConstraint(
            "monthly_fee IS NULL OR monthly_fee >= 0",
            name=op.f("ck_customers_monthly_fee_nonnegative"),
        ),
        sa.CheckConstraint(
            "seats_active IS NULL OR seats_active >= 0",
            name=op.f("ck_customers_seats_active_nonnegative"),
        ),
        sa.CheckConstraint(
            "seats_purchased IS NULL OR seats_purchased >= 0",
            name=op.f("ck_customers_seats_purchased_nonnegative"),
        ),
        sa.PrimaryKeyConstraint(
            "customer_id",
            name=op.f("pk_customers"),
        ),
    )
    op.create_index("ix_customers_churned", "customers", ["churned"], unique=False)
    op.create_index(
        "ix_customers_company_name",
        "customers",
        ["company_name"],
        unique=False,
    )
    op.create_index("ix_customers_country", "customers", ["country"], unique=False)

    # Documents
    op.create_table(
        "documents",
        sa.Column("document_id", sa.String(length=100), nullable=False),
        sa.Column("filename", sa.String(length=500), nullable=False),
        sa.Column("file_type", sa.String(length=50), nullable=True),
        sa.Column("source_path", sa.Text(), nullable=True),
        sa.Column("document_category", sa.String(length=100), nullable=True),
        sa.Column("document_date", sa.Date(), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint(
            "document_id",
            name=op.f("pk_documents"),
        ),
    )
    op.create_index(
        "ix_documents_category",
        "documents",
        ["document_category"],
        unique=False,
    )
    op.create_index(
        "ix_documents_filename",
        "documents",
        ["filename"],
        unique=False,
    )

    # Employees
    op.create_table(
        "employees",
        sa.Column("employee_id", sa.String(length=50), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=True),
        sa.Column("department", sa.String(length=100), nullable=True),
        sa.Column("job_title", sa.String(length=150), nullable=True),
        sa.Column("hire_date", sa.Date(), nullable=True),
        sa.Column("employment_status", sa.String(length=50), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint(
            "employee_id",
            name=op.f("pk_employees"),
        ),
        sa.UniqueConstraint(
            "email",
            name=op.f("uq_employees_email"),
        ),
    )

    # Products
    op.create_table(
        "products",
        sa.Column("product_id", sa.String(length=50), nullable=False),
        sa.Column("product_name", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=100), nullable=True),
        sa.Column("unit_price", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "unit_price >= 0",
            name=op.f("ck_products_unit_price_nonnegative"),
        ),
        sa.PrimaryKeyConstraint(
            "product_id",
            name=op.f("pk_products"),
        ),
    )
    op.create_index("ix_products_category", "products", ["category"], unique=False)

    # Agent runs
    op.create_table(
        "agent_runs",
        sa.Column("run_id", sa.String(length=100), nullable=False),
        sa.Column("conversation_id", sa.String(length=100), nullable=True),
        sa.Column("user_id", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("input_text", sa.Text(), nullable=True),
        sa.Column("output_text", sa.Text(), nullable=True),
        sa.Column("total_steps", sa.Integer(), nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False),
        sa.Column("estimated_cost", sa.Numeric(precision=12, scale=6), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "estimated_cost >= 0",
            name=op.f("ck_agent_runs_estimated_cost_nonnegative"),
        ),
        sa.CheckConstraint(
            "total_steps >= 0",
            name=op.f("ck_agent_runs_total_steps_nonnegative"),
        ),
        sa.CheckConstraint(
            "total_tokens >= 0",
            name=op.f("ck_agent_runs_total_tokens_nonnegative"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_agent_runs_conversation_id_conversations"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint(
            "run_id",
            name=op.f("pk_agent_runs"),
        ),
    )
    op.create_index("ix_agent_runs_status", "agent_runs", ["status"], unique=False)
    op.create_index("ix_agent_runs_user_id", "agent_runs", ["user_id"], unique=False)

    # Conversation messages
    op.create_table(
        "conversation_messages",
        sa.Column("message_id", sa.String(length=100), nullable=False),
        sa.Column("conversation_id", sa.String(length=100), nullable=False),
        sa.Column("role", sa.String(length=30), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("citations", sa.JSON(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "role IN ('system', 'user', 'assistant', 'tool')",
            name=op.f("ck_conversation_messages_role_allowed"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_conversation_messages_conversation_id_conversations"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "message_id",
            name=op.f("pk_conversation_messages"),
        ),
    )
    op.create_index(
        "ix_messages_conversation_id",
        "conversation_messages",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_messages_created_at",
        "conversation_messages",
        ["created_at"],
        unique=False,
    )

    # Document chunks with vector embeddings
    op.create_table(
        "document_chunks",
        sa.Column("chunk_id", sa.String(length=100), nullable=False),
        sa.Column("document_id", sa.String(length=100), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", VECTOR(384), nullable=True),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("section_name", sa.String(length=255), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.document_id"],
            name=op.f("fk_document_chunks_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "chunk_id",
            name=op.f("pk_document_chunks"),
        ),
        sa.UniqueConstraint(
            "document_id",
            "chunk_index",
            name=op.f("uq_document_chunks_document_id"),
        ),
    )
    op.create_index(
        "ix_document_chunks_document_id",
        "document_chunks",
        ["document_id"],
        unique=False,
    )

    # Sales transactions
    op.create_table(
        "sales_transactions",
        sa.Column("transaction_id", sa.String(length=50), nullable=False),
        sa.Column("customer_id", sa.String(length=50), nullable=False),
        sa.Column("product_id", sa.String(length=50), nullable=False),
        sa.Column("transaction_date", sa.Date(), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("unit_price", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("discount_pct", sa.Numeric(precision=6, scale=4), nullable=False),
        sa.Column("total_amount", sa.Numeric(precision=14, scale=2), nullable=False),
        sa.Column("payment_status", sa.String(length=50), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "discount_pct >= 0 AND discount_pct <= 1",
            name=op.f("ck_sales_transactions_discount_pct_range"),
        ),
        sa.CheckConstraint(
            "quantity > 0",
            name=op.f("ck_sales_transactions_quantity_positive"),
        ),
        sa.CheckConstraint(
            "total_amount >= 0",
            name=op.f("ck_sales_transactions_total_amount_nonnegative"),
        ),
        sa.CheckConstraint(
            "unit_price >= 0",
            name=op.f("ck_sales_transactions_unit_price_nonnegative"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            name=op.f("fk_sales_transactions_customer_id_customers"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["product_id"],
            ["products.product_id"],
            name=op.f("fk_sales_transactions_product_id_products"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint(
            "transaction_id",
            name=op.f("pk_sales_transactions"),
        ),
    )
    op.create_index(
        "ix_sales_customer_id",
        "sales_transactions",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        "ix_sales_product_id",
        "sales_transactions",
        ["product_id"],
        unique=False,
    )
    op.create_index(
        "ix_sales_transaction_date",
        "sales_transactions",
        ["transaction_date"],
        unique=False,
    )

    # Support tickets
    op.create_table(
        "support_tickets",
        sa.Column("ticket_id", sa.String(length=50), nullable=False),
        sa.Column("customer_id", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("subject", sa.String(length=500), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("category", sa.String(length=100), nullable=True),
        sa.Column("priority", sa.String(length=50), nullable=True),
        sa.Column("sentiment", sa.String(length=50), nullable=True),
        sa.Column("intent", sa.String(length=100), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=True),
        sa.Column("resolution_hours", sa.Numeric(precision=10, scale=2), nullable=True),
        sa.CheckConstraint(
            "resolution_hours IS NULL OR resolution_hours >= 0",
            name=op.f("ck_support_tickets_resolution_hours_nonnegative"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            name=op.f("fk_support_tickets_customer_id_customers"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint(
            "ticket_id",
            name=op.f("pk_support_tickets"),
        ),
    )
    op.create_index(
        "ix_tickets_created_at",
        "support_tickets",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_tickets_customer_id",
        "support_tickets",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        "ix_tickets_priority",
        "support_tickets",
        ["priority"],
        unique=False,
    )

    # Audit logs
    op.create_table(
        "audit_logs",
        sa.Column("audit_id", sa.String(length=100), nullable=False),
        sa.Column("run_id", sa.String(length=100), nullable=True),
        sa.Column("user_id", sa.String(length=100), nullable=True),
        sa.Column("action", sa.String(length=150), nullable=False),
        sa.Column("tool_name", sa.String(length=100), nullable=True),
        sa.Column("risk_level", sa.String(length=30), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=True),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["agent_runs.run_id"],
            name=op.f("fk_audit_logs_run_id_agent_runs"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint(
            "audit_id",
            name=op.f("pk_audit_logs"),
        ),
    )
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"], unique=False)
    op.create_index(
        "ix_audit_logs_created_at",
        "audit_logs",
        ["created_at"],
        unique=False,
    )
    op.create_index("ix_audit_logs_run_id", "audit_logs", ["run_id"], unique=False)

    # Pending actions for human approval
    op.create_table(
        "pending_actions",
        sa.Column("action_id", sa.String(length=100), nullable=False),
        sa.Column("run_id", sa.String(length=100), nullable=False),
        sa.Column("action_type", sa.String(length=100), nullable=False),
        sa.Column("action_payload", sa.JSON(), nullable=False),
        sa.Column("approval_status", sa.String(length=30), nullable=False),
        sa.Column("requested_by", sa.String(length=100), nullable=False),
        sa.Column("reviewed_by", sa.String(length=100), nullable=True),
        sa.Column("review_comment", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "approval_status IN ('pending', 'approved', 'rejected')",
            name=op.f("ck_pending_actions_approval_status_allowed"),
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["agent_runs.run_id"],
            name=op.f("fk_pending_actions_run_id_agent_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "action_id",
            name=op.f("pk_pending_actions"),
        ),
    )
    op.create_index(
        "ix_pending_actions_run_id",
        "pending_actions",
        ["run_id"],
        unique=False,
    )
    op.create_index(
        "ix_pending_actions_status",
        "pending_actions",
        ["approval_status"],
        unique=False,
    )

def downgrade() -> None:
    """Revert this database migration."""

    op.drop_index("ix_pending_actions_status", table_name="pending_actions")
    op.drop_index("ix_pending_actions_run_id", table_name="pending_actions")
    op.drop_table("pending_actions")

    op.drop_index("ix_audit_logs_run_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_created_at", table_name="audit_logs")
    op.drop_index("ix_audit_logs_action", table_name="audit_logs")
    op.drop_table("audit_logs")

    op.drop_index("ix_tickets_priority", table_name="support_tickets")
    op.drop_index("ix_tickets_customer_id", table_name="support_tickets")
    op.drop_index("ix_tickets_created_at", table_name="support_tickets")
    op.drop_table("support_tickets")

    op.drop_index("ix_sales_transaction_date", table_name="sales_transactions")
    op.drop_index("ix_sales_product_id", table_name="sales_transactions")
    op.drop_index("ix_sales_customer_id", table_name="sales_transactions")
    op.drop_table("sales_transactions")

    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")

    op.drop_index("ix_messages_created_at", table_name="conversation_messages")
    op.drop_index("ix_messages_conversation_id", table_name="conversation_messages")
    op.drop_table("conversation_messages")

    op.drop_index("ix_agent_runs_user_id", table_name="agent_runs")
    op.drop_index("ix_agent_runs_status", table_name="agent_runs")
    op.drop_table("agent_runs")

    op.drop_index("ix_products_category", table_name="products")
    op.drop_table("products")

    op.drop_table("employees")

    op.drop_index("ix_documents_filename", table_name="documents")
    op.drop_index("ix_documents_category", table_name="documents")
    op.drop_table("documents")

    op.drop_index("ix_customers_country", table_name="customers")
    op.drop_index("ix_customers_company_name", table_name="customers")
    op.drop_index("ix_customers_churned", table_name="customers")
    op.drop_table("customers")

    op.drop_index("ix_conversations_user_id", table_name="conversations")
    op.drop_table("conversations")
