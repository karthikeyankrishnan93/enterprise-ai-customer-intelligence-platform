"""Human-in-the-loop approval service for Rovika Agent tools."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rovika.agent.tool_registry import ToolRegistry, ToolRisk
from rovika.database.models import AuditLog, PendingAction

logger = logging.getLogger(__name__)


class ApprovalError(Exception):
    """Base exception for approval workflow errors."""


class ActionNotFoundError(ApprovalError):
    """Raised when an approval action does not exist."""


class ApprovalConflictError(ApprovalError):
    """Raised when an action is already reviewed or executed."""


@dataclass
class ApprovalResult:
    """Standardized approval workflow result."""

    success: bool
    action_id: str
    status: str
    message: str
    execution_result: dict[str, Any] | None = None


class ApprovalService:
    """Manage approval requests and controlled tool execution."""

    def __init__(self, tool_registry: ToolRegistry) -> None:
        self.tool_registry = tool_registry

    async def request_approval(
        self,
        session: AsyncSession,
        *,
        run_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        requested_by: str,
    ) -> ApprovalResult:
        """Persist a pending approval request for a WRITE/SEND_DELETE tool."""

        if not run_id or not requested_by:
            raise ValueError("run_id and requested_by are required.")

        if not isinstance(arguments, dict):
            raise ValueError("arguments must be a dictionary.")

        tool = self.tool_registry.get(tool_name)

        if tool.risk == ToolRisk.READ:
            raise ApprovalError(
                "READ tools do not require human approval."
            )

        validated = tool.input_model.model_validate(arguments)

        # Store only validated tool arguments.
        safe_arguments = validated.model_dump(mode="json")

        action_id = f"act_{uuid4().hex}"

        pending_action = PendingAction(
            action_id=action_id,
            run_id=run_id,
            action_type=tool_name,
            action_payload={
                "tool_name": tool_name,
                "arguments": safe_arguments,
            },
            approval_status="pending",
            requested_by=requested_by,
        )

        audit_entry = AuditLog(
            audit_id=f"audit_{uuid4().hex}",
            run_id=run_id,
            user_id=requested_by,
            action="approval_requested",
            tool_name=tool_name,
            risk_level=tool.risk.value,
            status="pending",
            details={
                "action_id": action_id,
                "argument_keys": sorted(safe_arguments.keys()),
            },
        )

        try:
            session.add(pending_action)
            session.add(audit_entry)
            await session.commit()
        except Exception:
            await session.rollback()
            logger.exception("Failed to persist approval request.")
            raise

        logger.info(
            "Approval requested: action_id=%s tool=%s risk=%s",
            action_id,
            tool_name,
            tool.risk.value,
        )

        return ApprovalResult(
            success=True,
            action_id=action_id,
            status="pending",
            message="Action submitted for human approval.",
        )

    async def review_action(
        self,
        session: AsyncSession,
        *,
        action_id: str,
        reviewer_id: str,
        decision: str,
        comment: str | None = None,
    ) -> ApprovalResult:
        """Approve or reject a pending action exactly once."""

        if not action_id or not reviewer_id:
            raise ValueError("action_id and reviewer_id are required.")

        decision = decision.strip().lower()

        if decision not in {"approved", "rejected"}:
            raise ValueError(
                "decision must be either 'approved' or 'rejected'."
            )

        try:
            result = await session.execute(
                select(PendingAction)
                .where(PendingAction.action_id == action_id)
                .with_for_update()
            )

            action = result.scalar_one_or_none()

            if action is None:
                raise ActionNotFoundError(
                    f"Approval action not found: {action_id}"
                )

            if action.approval_status != "pending":
                raise ApprovalConflictError(
                    "Action has already been reviewed."
                )

            action.approval_status = decision
            action.reviewed_by = reviewer_id
            action.review_comment = comment
            action.reviewed_at = datetime.now(timezone.utc)

            audit_entry = AuditLog(
                audit_id=f"audit_{uuid4().hex}",
                run_id=action.run_id,
                user_id=reviewer_id,
                action="approval_reviewed",
                tool_name=action.action_type,
                risk_level=self.tool_registry.get_tool_risk(
                    action.action_type
                ).value,
                status=decision,
                details={
                    "action_id": action_id,
                    "review_comment": comment,
                },
            )

            session.add(audit_entry)
            await session.commit()

        except ApprovalError:
            await session.rollback()
            raise
        except Exception:
            await session.rollback()
            logger.exception(
                "Failed to review approval action: %s",
                action_id,
            )
            raise

        logger.info(
            "Approval reviewed: action_id=%s decision=%s",
            action_id,
            decision,
        )

        return ApprovalResult(
            success=True,
            action_id=action_id,
            status=decision,
            message=f"Action {decision} successfully.",
        )

    async def execute_approved_action(
        self,
        session: AsyncSession,
        *,
        action_id: str,
    ) -> ApprovalResult:
        """Execute an approved action with an at-most-once execution guard.

        A committed 'started' audit record prevents automatic duplicate
        execution, including after an interrupted execution.
        """

        if not action_id:
            raise ValueError("action_id is required.")

        try:
            result = await session.execute(
                select(PendingAction)
                .where(PendingAction.action_id == action_id)
                .with_for_update()
            )

            action = result.scalar_one_or_none()

            if action is None:
                raise ActionNotFoundError(
                    f"Approval action not found: {action_id}"
                )

            if action.approval_status != "approved":
                raise ApprovalConflictError(
                    "Only approved actions can be executed."
                )

            # Check whether execution has already been claimed.
            audit_result = await session.execute(
                select(AuditLog).where(
                    AuditLog.run_id == action.run_id,
                    AuditLog.action == "tool_execution",
                )
            )

            previous_executions = audit_result.scalars().all()

            already_claimed = any(
                entry.details.get("action_id") == action_id
                and entry.status in {
                    "started",
                    "completed",
                    "failed",
                }
                for entry in previous_executions
            )

            if already_claimed:
                raise ApprovalConflictError(
                    "Execution was already started or completed. "
                    "Automatic re-execution is blocked."
                )

            tool_name = action.action_payload.get("tool_name")
            arguments = action.action_payload.get("arguments")

            if not isinstance(tool_name, str):
                raise ApprovalError("Stored tool name is invalid.")

            if not isinstance(arguments, dict):
                raise ApprovalError("Stored tool arguments are invalid.")

            registered_tool = self.tool_registry.get(tool_name)

            if registered_tool.risk == ToolRisk.READ:
                raise ApprovalError(
                    "Stored action does not require approval."
                )

            if tool_name != action.action_type:
                raise ApprovalError(
                    "Stored action type does not match its tool."
                )

            # Commit execution claim BEFORE calling the external tool.
            session.add(
                AuditLog(
                    audit_id=f"audit_{uuid4().hex}",
                    run_id=action.run_id,
                    user_id=action.reviewed_by,
                    action="tool_execution",
                    tool_name=tool_name,
                    risk_level=registered_tool.risk.value,
                    status="started",
                    details={"action_id": action_id},
                )
            )

            await session.commit()

        except ApprovalError:
            await session.rollback()
            raise
        except Exception:
            await session.rollback()
            logger.exception(
                "Unable to claim approved action: %s",
                action_id,
            )
            raise

        # Tool execution happens only after the approval and execution
        # claim have been committed.
        execution = await self.tool_registry.execute(
            tool_name,
            arguments,
        )

        execution_status = (
            "completed" if execution.success else "failed"
        )

        try:
            session.add(
                AuditLog(
                    audit_id=f"audit_{uuid4().hex}",
                    run_id=action.run_id,
                    user_id=action.reviewed_by,
                    action="tool_execution",
                    tool_name=tool_name,
                    risk_level=registered_tool.risk.value,
                    status=execution_status,
                    details={
                        "action_id": action_id,
                        "success": execution.success,
                    },
                )
            )

            await session.commit()

        except Exception:
            await session.rollback()
            logger.exception(
                "Execution result audit persistence failed: %s",
                action_id,
            )
            raise

        logger.info(
            "Approved action execution finished: action_id=%s status=%s",
            action_id,
            execution_status,
        )

        return ApprovalResult(
            success=execution.success,
            action_id=action_id,
            status=execution_status,
            message=(
                "Approved action executed successfully."
                if execution.success
                else "Approved action execution failed."
            ),
            execution_result={
                "tool_name": execution.tool_name,
                "success": execution.success,
                "data": execution.data,
                "error": execution.error,
            },
        )