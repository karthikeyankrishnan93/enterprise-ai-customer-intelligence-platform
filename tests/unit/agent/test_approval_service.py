"""Unit tests for the Rovika HITL approval service."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from rovika.agent.approval_service import (
    ActionNotFoundError,
    ApprovalConflictError,
    ApprovalError,
    ApprovalService,
)
from rovika.agent.tool_registry import ToolRegistry, ToolRisk
from rovika.database.models import AuditLog, PendingAction


class ActionInput(BaseModel):
    customer_id: str


def successful_handler(customer_id: str):
    return {"updated": True, "customer_id": customer_id}


class FakeResult:
    def __init__(self, item=None, rows=None):
        self.item = item
        self.rows = rows or []

    def scalar_one_or_none(self):
        return self.item

    def scalars(self):
        return self

    def all(self):
        return self.rows


class FakeSession:
    """Minimal asynchronous database session for isolated tests."""

    def __init__(self, action=None):
        self.action = action
        self.pending_actions = []
        self.audit_logs = []
        self.commit_count = 0
        self.rollback_count = 0

    def add(self, obj):
        if isinstance(obj, PendingAction):
            self.pending_actions.append(obj)
            self.action = obj

        elif isinstance(obj, AuditLog):
            self.audit_logs.append(obj)

    async def execute(self, statement):
        entity = statement.column_descriptions[0]["entity"]

        if entity is PendingAction:
            return FakeResult(item=self.action)

        if entity is AuditLog:
            return FakeResult(rows=list(self.audit_logs))

        raise AssertionError(f"Unexpected database entity: {entity}")

    async def commit(self):
        self.commit_count += 1

    async def rollback(self):
        self.rollback_count += 1


def create_registry(risk=ToolRisk.WRITE, handler=successful_handler):
    registry = ToolRegistry()

    registry.register(
        name="update_customer",
        description="Update a customer record.",
        input_model=ActionInput,
        handler=handler,
        risk=risk,
    )

    return registry


def create_pending_action(status="pending"):
    return SimpleNamespace(
        action_id="act_test_001",
        run_id="run_test_001",
        action_type="update_customer",
        action_payload={
            "tool_name": "update_customer",
            "arguments": {"customer_id": "CUST-001"},
        },
        approval_status=status,
        requested_by="user_001",
        reviewed_by="reviewer_001" if status != "pending" else None,
        review_comment=None,
        reviewed_at=None,
    )


@pytest.mark.asyncio
async def test_request_approval_creates_pending_action():
    session = FakeSession()
    service = ApprovalService(create_registry())

    result = await service.request_approval(
        session,
        run_id="run_test_001",
        tool_name="update_customer",
        arguments={"customer_id": "CUST-001"},
        requested_by="user_001",
    )

    assert result.success is True
    assert result.status == "pending"
    assert len(session.pending_actions) == 1
    assert session.pending_actions[0].approval_status == "pending"
    assert session.pending_actions[0].action_type == "update_customer"
    assert len(session.audit_logs) == 1
    assert session.audit_logs[0].action == "approval_requested"
    assert session.commit_count == 1


@pytest.mark.asyncio
async def test_read_tool_does_not_require_approval():
    session = FakeSession()
    service = ApprovalService(
        create_registry(risk=ToolRisk.READ)
    )

    with pytest.raises(ApprovalError, match="READ tools"):
        await service.request_approval(
            session,
            run_id="run_test_001",
            tool_name="update_customer",
            arguments={"customer_id": "CUST-001"},
            requested_by="user_001",
        )

    assert session.pending_actions == []
    assert session.commit_count == 0


@pytest.mark.asyncio
async def test_invalid_arguments_rejected():
    session = FakeSession()
    service = ApprovalService(create_registry())

    with pytest.raises(Exception):
        await service.request_approval(
            session,
            run_id="run_test_001",
            tool_name="update_customer",
            arguments={"invalid_field": "value"},
            requested_by="user_001",
        )

    assert session.pending_actions == []


@pytest.mark.asyncio
async def test_missing_run_id_rejected():
    session = FakeSession()
    service = ApprovalService(create_registry())

    with pytest.raises(ValueError):
        await service.request_approval(
            session,
            run_id="",
            tool_name="update_customer",
            arguments={"customer_id": "CUST-001"},
            requested_by="user_001",
        )


@pytest.mark.asyncio
async def test_missing_action_arguments_rejected():
    session = FakeSession()
    service = ApprovalService(create_registry())

    with pytest.raises(ValueError):
        await service.request_approval(
            session,
            run_id="run_test_001",
            tool_name="update_customer",
            arguments=None,
            requested_by="user_001",
        )


@pytest.mark.asyncio
async def test_approval_review_success():
    action = create_pending_action()
    session = FakeSession(action=action)
    service = ApprovalService(create_registry())

    result = await service.review_action(
        session,
        action_id=action.action_id,
        reviewer_id="reviewer_001",
        decision="approved",
        comment="Verified by reviewer.",
    )

    assert result.success is True
    assert result.status == "approved"
    assert action.approval_status == "approved"
    assert action.reviewed_by == "reviewer_001"
    assert action.review_comment == "Verified by reviewer."
    assert action.reviewed_at is not None

    assert session.commit_count == 1
    assert session.audit_logs[0].action == "approval_reviewed"


@pytest.mark.asyncio
async def test_rejection_review_success():
    action = create_pending_action()
    session = FakeSession(action=action)
    service = ApprovalService(create_registry())

    result = await service.review_action(
        session,
        action_id=action.action_id,
        reviewer_id="reviewer_001",
        decision="rejected",
        comment="Insufficient authorization.",
    )

    assert result.success is True
    assert result.status == "rejected"
    assert action.approval_status == "rejected"
    assert action.reviewed_by == "reviewer_001"


@pytest.mark.asyncio
async def test_invalid_decision_rejected():
    session = FakeSession(action=create_pending_action())
    service = ApprovalService(create_registry())

    with pytest.raises(ValueError, match="decision"):
        await service.review_action(
            session,
            action_id="act_test_001",
            reviewer_id="reviewer_001",
            decision="maybe",
        )

    assert session.commit_count == 0


@pytest.mark.asyncio
async def test_missing_action_rejected():
    session = FakeSession(action=None)
    service = ApprovalService(create_registry())

    with pytest.raises(ActionNotFoundError):
        await service.review_action(
            session,
            action_id="missing_action",
            reviewer_id="reviewer_001",
            decision="approved",
        )


@pytest.mark.asyncio
async def test_duplicate_review_rejected():
    action = create_pending_action(status="approved")
    session = FakeSession(action=action)
    service = ApprovalService(create_registry())

    with pytest.raises(ApprovalConflictError):
        await service.review_action(
            session,
            action_id=action.action_id,
            reviewer_id="reviewer_002",
            decision="rejected",
        )


@pytest.mark.asyncio
async def test_pending_action_cannot_execute():
    action = create_pending_action(status="pending")
    session = FakeSession(action=action)
    service = ApprovalService(create_registry())

    with pytest.raises(ApprovalConflictError, match="approved"):
        await service.execute_approved_action(
            session,
            action_id=action.action_id,
        )


@pytest.mark.asyncio
async def test_rejected_action_cannot_execute():
    action = create_pending_action(status="rejected")
    session = FakeSession(action=action)
    service = ApprovalService(create_registry())

    with pytest.raises(ApprovalConflictError):
        await service.execute_approved_action(
            session,
            action_id=action.action_id,
        )


@pytest.mark.asyncio
async def test_approved_action_executes_successfully():
    action = create_pending_action(status="approved")
    session = FakeSession(action=action)
    service = ApprovalService(create_registry())

    result = await service.execute_approved_action(
        session,
        action_id=action.action_id,
    )

    assert result.success is True
    assert result.status == "completed"
    assert result.execution_result["success"] is True
    assert result.execution_result["data"]["updated"] is True

    assert session.commit_count == 2

    execution_logs = [
        log for log in session.audit_logs
        if log.action == "tool_execution"
    ]

    assert len(execution_logs) == 2
    assert execution_logs[0].status == "started"
    assert execution_logs[1].status == "completed"


@pytest.mark.asyncio
async def test_duplicate_execution_blocked():
    action = create_pending_action(status="approved")
    session = FakeSession(action=action)

    session.audit_logs.append(
        SimpleNamespace(
            action="tool_execution",
            status="started",
            details={"action_id": action.action_id},
        )
    )

    service = ApprovalService(create_registry())

    with pytest.raises(ApprovalConflictError, match="already started"):
        await service.execute_approved_action(
            session,
            action_id=action.action_id,
        )


@pytest.mark.asyncio
async def test_failed_execution_is_audited():
    def failing_handler(customer_id: str):
        raise RuntimeError("Sensitive database details")

    action = create_pending_action(status="approved")
    session = FakeSession(action=action)

    service = ApprovalService(
        create_registry(handler=failing_handler)
    )

    result = await service.execute_approved_action(
        session,
        action_id=action.action_id,
    )

    assert result.success is False
    assert result.status == "failed"

    failed_logs = [
        log for log in session.audit_logs
        if log.action == "tool_execution"
        and log.status == "failed"
    ]

    assert len(failed_logs) == 1