"""Integration tests for PostgreSQL database operations."""

import asyncio
from datetime import date, datetime, timezone
from decimal import Decimal
from uuid import uuid4
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from rovika.database.database import AsyncSessionLocal, engine
from rovika.database.models import (
    AgentRun,
    Conversation,
    ConversationMessage,
    Customer,
    PendingAction,
    Product,
    SalesTransaction,
    SupportTicket,
)

def run_async_test(coroutine):
    """Run an async database test and dispose pooled connections afterwards."""

    async def run_with_cleanup():
        try:
            await coroutine
        finally:
            # Prevent asyncpg connections from leaking across event loops.
            await engine.dispose()

    asyncio.run(
        run_with_cleanup(),
        loop_factory=asyncio.SelectorEventLoop,
    )

def test_database_connection():
    """Verify that the application can connect to PostgreSQL."""

    async def run_test():
        async with AsyncSessionLocal() as session:
            result = await session.execute(text("SELECT 1"))
            assert result.scalar_one() == 1

    run_async_test(run_test())

def test_customer_crud_operations():
    """Verify customer create, read, update, and delete operations."""

    async def run_test():
        customer_id = f"IT-{uuid4().hex}"

        async with AsyncSessionLocal() as session:
            async with session.begin():
                # CREATE
                customer = Customer(
                    customer_id=customer_id,
                    company_name="Rovika Integration Test",
                    industry="Technology",
                    country="India",
                    monthly_fee=Decimal("99.99"),
                    employee_count=10,
                    seats_purchased=10,
                    seats_active=8,
                )
                session.add(customer)
                await session.flush()

                # READ
                saved_customer = await session.get(Customer, customer_id)
                assert saved_customer is not None
                assert saved_customer.company_name == "Rovika Integration Test"

                # UPDATE
                saved_customer.company_name = "Rovika Updated Integration Test"
                await session.flush()

                updated_customer = await session.get(Customer, customer_id)
                assert updated_customer is not None
                assert updated_customer.company_name == (
                    "Rovika Updated Integration Test"
                )

                # DELETE
                await session.delete(updated_customer)
                await session.flush()

                deleted_customer = await session.get(Customer, customer_id)
                assert deleted_customer is None

    run_async_test(run_test())


def test_database_transaction_rollback():
    """Verify that rolled-back transactions do not persist data."""

    async def run_test():
        customer_id = f"RB-{uuid4().hex}"

        async with AsyncSessionLocal() as session:
            customer = Customer(
                customer_id=customer_id,
                company_name="Rollback Test Customer",
                industry="Technology",
            )
            session.add(customer)
            await session.flush()
            await session.rollback()

        async with AsyncSessionLocal() as verification_session:
            result = await verification_session.get(Customer, customer_id)
            assert result is None

    run_async_test(run_test())


async def _assert_customer_constraint_rejected(**invalid_values):
    """Verify that PostgreSQL rejects invalid customer values."""

    customer_id = f"CHK-{uuid4().hex}"

    async with AsyncSessionLocal() as session:
        with pytest.raises(IntegrityError):
            async with session.begin():
                customer = Customer(
                    customer_id=customer_id,
                    company_name="Customer Constraint Test",
                    **invalid_values,
                )
                session.add(customer)
                await session.flush()


def test_customer_negative_monthly_fee_rejected():
    """Verify that PostgreSQL rejects a negative customer monthly fee."""

    run_async_test(
        _assert_customer_constraint_rejected(
            monthly_fee=Decimal("-100.00"),
        )
    )


def test_customer_negative_employee_count_rejected():
    """Verify that PostgreSQL rejects negative employee count."""

    run_async_test(
        _assert_customer_constraint_rejected(
            employee_count=-5,
        )
    )


def test_customer_negative_seats_purchased_rejected():
    """Verify that PostgreSQL rejects negative purchased seats."""

    run_async_test(
        _assert_customer_constraint_rejected(
            seats_purchased=-5,
        )
    )


def test_customer_negative_seats_active_rejected():
    """Verify that PostgreSQL rejects negative active seats."""

    run_async_test(
        _assert_customer_constraint_rejected(
            seats_active=-3,
        )
    )


def test_sales_transaction_invalid_customer_rejected():
    """Verify that sales transactions require an existing customer."""

    async def run_test():
        invalid_customer_id = f"INVALID-{uuid4().hex}"
        product_id = f"PROD-{uuid4().hex}"
        transaction_id = f"TXN-{uuid4().hex}"

        with pytest.raises(IntegrityError):
            async with AsyncSessionLocal() as session:
                async with session.begin():
                    product = Product(
                        product_id=product_id,
                        product_name="Integration Test Product",
                        category="Testing",
                        unit_price=Decimal("25.00"),
                    )
                    session.add(product)
                    await session.flush()

                    transaction = SalesTransaction(
                        transaction_id=transaction_id,
                        customer_id=invalid_customer_id,
                        product_id=product_id,
                        transaction_date=date.today(),
                        quantity=1,
                        unit_price=Decimal("25.00"),
                        total_amount=Decimal("25.00"),
                    )
                    session.add(transaction)
                    await session.flush()

    run_async_test(run_test())


def test_product_negative_unit_price_rejected():
    """Verify that PostgreSQL rejects a negative product unit price."""

    async def run_test():
        product_id = f"PRICE-{uuid4().hex}"

        with pytest.raises(IntegrityError):
            async with AsyncSessionLocal() as session:
                async with session.begin():
                    product = Product(
                        product_id=product_id,
                        product_name="Invalid Price Test Product",
                        category="Testing",
                        unit_price=Decimal("-25.00"),
                    )
                    session.add(product)
                    await session.flush()

    run_async_test(run_test())


async def _assert_sales_constraint_rejected(
    quantity: int = 1,
    unit_price: Decimal = Decimal("25.00"),
    total_amount: Decimal = Decimal("25.00"),
    discount_pct: Decimal = Decimal("0"),
):
    """Verify that invalid sales data violates a database constraint."""

    customer_id = f"CUST-{uuid4().hex}"
    product_id = f"PROD-{uuid4().hex}"
    transaction_id = f"TXN-{uuid4().hex}"

    async with AsyncSessionLocal() as session:
        with pytest.raises(IntegrityError):
            async with session.begin():
                # Create valid parent records for foreign keys.
                customer = Customer(
                    customer_id=customer_id,
                    company_name="Sales Constraint Test Customer",
                )
                product = Product(
                    product_id=product_id,
                    product_name="Sales Constraint Test Product",
                    unit_price=Decimal("25.00"),
                )

                session.add_all([customer, product])
                await session.flush()

                # Insert sales data containing one invalid value.
                transaction = SalesTransaction(
                    transaction_id=transaction_id,
                    customer_id=customer_id,
                    product_id=product_id,
                    transaction_date=date.today(),
                    quantity=quantity,
                    unit_price=unit_price,
                    total_amount=total_amount,
                    discount_pct=discount_pct,
                )
                session.add(transaction)
                await session.flush()


def test_sales_zero_quantity_rejected():
    """Verify that PostgreSQL rejects zero sales quantity."""

    run_async_test(
        _assert_sales_constraint_rejected(quantity=0)
    )


def test_sales_negative_unit_price_rejected():
    """Verify that PostgreSQL rejects negative sales unit price."""

    run_async_test(
        _assert_sales_constraint_rejected(
            unit_price=Decimal("-10.00"),
        )
    )


def test_sales_negative_total_amount_rejected():
    """Verify that PostgreSQL rejects negative sales total amount."""

    run_async_test(
        _assert_sales_constraint_rejected(
            total_amount=Decimal("-10.00"),
        )
    )


def test_sales_discount_above_maximum_rejected():
    """Verify that PostgreSQL rejects discount percentages above 100%."""

    run_async_test(
        _assert_sales_constraint_rejected(
            discount_pct=Decimal("1.50"),
        )
    )


def test_support_ticket_negative_resolution_hours_rejected():
    """Verify that PostgreSQL rejects negative ticket resolution hours."""

    async def run_test():
        customer_id = f"TICKET-CUST-{uuid4().hex}"
        ticket_id = f"TICKET-{uuid4().hex}"

        async with AsyncSessionLocal() as session:
            with pytest.raises(IntegrityError):
                async with session.begin():
                    customer = Customer(
                        customer_id=customer_id,
                        company_name="Support Ticket Test Customer",
                    )
                    session.add(customer)
                    await session.flush()

                    ticket = SupportTicket(
                        ticket_id=ticket_id,
                        customer_id=customer_id,
                        created_at=datetime.now(timezone.utc),
                        subject="Integration test ticket",
                        description="Testing negative resolution hours",
                        resolution_hours=Decimal("-2.00"),
                    )
                    session.add(ticket)
                    await session.flush()

    run_async_test(run_test())


def test_conversation_message_invalid_role_rejected():
    """Verify that PostgreSQL rejects unsupported conversation message roles."""

    async def run_test():
        conversation_id = f"CONV-{uuid4().hex}"
        message_id = f"MSG-{uuid4().hex}"

        async with AsyncSessionLocal() as session:
            with pytest.raises(IntegrityError):
                async with session.begin():
                    conversation = Conversation(
                        conversation_id=conversation_id,
                        user_id="integration-test-user",
                        title="Database Constraint Test",
                    )
                    session.add(conversation)
                    await session.flush()

                    message = ConversationMessage(
                        message_id=message_id,
                        conversation_id=conversation_id,
                        role="administrator",
                        content="This role should be rejected.",
                    )
                    session.add(message)
                    await session.flush()

    run_async_test(run_test())


async def _assert_agent_run_constraint_rejected(**invalid_values):
    """Verify that PostgreSQL rejects invalid agent run metrics."""

    run_id = f"RUN-{uuid4().hex}"

    async with AsyncSessionLocal() as session:
        with pytest.raises(IntegrityError):
            async with session.begin():
                agent_run = AgentRun(
                    run_id=run_id,
                    user_id="integration-test-user",
                    status="completed",
                    **invalid_values,
                )
                session.add(agent_run)
                await session.flush()


def test_agent_run_negative_total_steps_rejected():
    """Verify that PostgreSQL rejects negative agent run steps."""

    run_async_test(
        _assert_agent_run_constraint_rejected(total_steps=-1)
    )


def test_agent_run_negative_total_tokens_rejected():
    """Verify that PostgreSQL rejects negative agent run tokens."""

    run_async_test(
        _assert_agent_run_constraint_rejected(total_tokens=-100)
    )


def test_agent_run_negative_estimated_cost_rejected():
    """Verify that PostgreSQL rejects negative estimated agent cost."""

    run_async_test(
        _assert_agent_run_constraint_rejected(
            estimated_cost=Decimal("-0.50"),
        )
    )


def test_pending_action_invalid_approval_status_rejected():
    """Verify that PostgreSQL rejects unsupported approval statuses."""

    async def run_test():
        run_id = f"RUN-{uuid4().hex}"
        action_id = f"ACTION-{uuid4().hex}"

        async with AsyncSessionLocal() as session:
            with pytest.raises(IntegrityError):
                async with session.begin():
                    agent_run = AgentRun(
                        run_id=run_id,
                        user_id="integration-test-user",
                        status="waiting_for_approval",
                    )
                    session.add(agent_run)
                    await session.flush()

                    pending_action = PendingAction(
                        action_id=action_id,
                        run_id=run_id,
                        action_type="update_crm",
                        action_payload={"customer_id": "TEST-001"},
                        approval_status="unknown",
                        requested_by="integration-test-user",
                    )
                    session.add(pending_action)
                    await session.flush()

    run_async_test(run_test())