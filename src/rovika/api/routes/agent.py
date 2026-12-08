"""Protected API routes for the Rovika autonomous operations agent."""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rovika.agent.agent_service import ReActAgent
from rovika.agent.approval_service import (
    ActionNotFoundError,
    ApprovalConflictError,
    ApprovalService,
)
from rovika.agent.guardrails import check_input, check_output
from rovika.agent.llm_client import AgentLLMClient, AgentLLMError
from rovika.agent.memory_service import AgentMemoryService
from rovika.agent.tool_registry import ToolRegistry
from rovika.agent.tools import register_read_tools
from rovika.api.dependencies import (
    require_api_key,
    require_reviewer_api_key,
)
from rovika.database.database import get_db
from rovika.database.models import (
    AgentRun,
    Conversation,
    PendingAction,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agent", tags=["Agent"])

_agent_memory_service: AgentMemoryService | None = None
_memory_initialization_attempted = False


def _get_agent_memory_service() -> AgentMemoryService | None:
    """Return the process-level memory service."""

    global _agent_memory_service
    global _memory_initialization_attempted

    if _agent_memory_service is not None:
        return _agent_memory_service

    if _memory_initialization_attempted:
        return None

    _memory_initialization_attempted = True

    try:
        _agent_memory_service = AgentMemoryService()
        logger.info("Agent memory service initialized.")
        return _agent_memory_service

    except Exception:
        logger.exception(
            "Agent memory unavailable. Continuing without memory."
        )
        _agent_memory_service = None
        return None


class AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=5000)
    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected"]
    comment: str | None = Field(default=None, max_length=2000)


def _get_user_id(api_key: str) -> str:
    """Derive a stable non-secret user identifier from the API key."""

    return hashlib.sha256(
        api_key.encode("utf-8")
    ).hexdigest()


def _build_registry(db: AsyncSession) -> ToolRegistry:
    """Build the validated tool registry."""

    return register_read_tools(ToolRegistry(), db)


async def _get_or_create_conversation(
    db: AsyncSession,
    *,
    conversation_id: str | None,
    user_id: str,
    title: str,
) -> str:
    """Validate an existing conversation or create a new one."""

    if conversation_id:
        result = await db.execute(
            select(Conversation).where(
                Conversation.conversation_id == conversation_id,
                Conversation.user_id == user_id,
            )
        )

        conversation = result.scalar_one_or_none()

        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )

        return conversation.conversation_id

    new_conversation_id = f"conv_{uuid.uuid4().hex}"

    conversation = Conversation(
        conversation_id=new_conversation_id,
        user_id=user_id,
        title=title[:500],
    )

    db.add(conversation)
    await db.flush()

    return new_conversation_id


@router.post("/run", status_code=status.HTTP_200_OK)
async def run_agent(
    request: AgentRunRequest,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(require_api_key),
    x_api_key: str | None = Header(
        default=None,
        alias="x-api-key",
    ),
) -> dict:
    """Execute one bounded ReAct agent run."""

    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key.",
        )

    is_safe, sanitized_query = check_input(
        request.query.strip()
    )

    if not is_safe:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitized_query,
        )

    user_id = _get_user_id(x_api_key)
    run_id = f"run_{uuid.uuid4().hex}"

    try:
        conversation_id = await _get_or_create_conversation(
            db,
            conversation_id=request.conversation_id,
            user_id=user_id,
            title=sanitized_query,
        )

        agent_run = AgentRun(
            run_id=run_id,
            conversation_id=conversation_id,
            user_id=user_id,
            status="running",
            input_text=sanitized_query,
            total_steps=0,
            total_tokens=0,
            estimated_cost=0,
        )

        db.add(agent_run)
        await db.commit()

    except HTTPException:
        await db.rollback()
        raise

    except Exception:
        await db.rollback()
        logger.exception("Could not create AgentRun record.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not start the agent run.",
        )

    llm_client: AgentLLMClient | None = None

    try:
        registry = _build_registry(db)
        approval_service = ApprovalService(registry)
        llm_client = AgentLLMClient()

        memory_service = _get_agent_memory_service()

        agent = ReActAgent(
            llm_client=llm_client,
            tool_registry=registry,
            max_steps=15,
            approval_service=approval_service,
            memory_service=memory_service,
        )

        result = await agent.run(
            sanitized_query,
            session=db,
            run_id=run_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )

        output_is_safe, safe_answer = check_output(
            result.answer
        )

        if not output_is_safe:
            result.success = False
            result.answer = safe_answer
            result.status = "output_blocked"

        agent_run.status = result.status
        agent_run.output_text = safe_answer
        agent_run.total_steps = result.total_steps
        agent_run.total_tokens = result.total_tokens

        if result.status != "approval_required":
            agent_run.completed_at = datetime.now(timezone.utc)

        await db.commit()

        return {
            "run_id": run_id,
            "conversation_id": conversation_id,
            **asdict(result),
        }

    except AgentLLMError:
        await db.rollback()
        logger.exception(
            "Agent LLM service unavailable: run_id=%s",
            run_id,
        )

        agent_run.status = "failed"
        agent_run.output_text = "Agent LLM service unavailable."
        agent_run.completed_at = datetime.now(timezone.utc)

        await db.commit()

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent LLM service is temporarily unavailable.",
        )

    except Exception:
        await db.rollback()
        logger.exception(
            "Agent execution failed: run_id=%s",
            run_id,
        )

        agent_run.status = "failed"
        agent_run.output_text = "Agent execution failed."
        agent_run.completed_at = datetime.now(timezone.utc)

        await db.commit()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Agent execution failed. Check application logs.",
        )

    finally:
        if llm_client is not None:
            await llm_client.close()


@router.post("/approve/{action_id}")
async def approve_agent_action(
    action_id: str,
    request: ApprovalRequest,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(require_reviewer_api_key),
) -> dict:
    """Review a pending action and execute only after approval."""

    action_result = await db.execute(
        select(PendingAction).where(
            PendingAction.action_id == action_id
        )
    )

    action = action_result.scalar_one_or_none()

    if action is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval action not found.",
        )

    run_id = action.run_id

    try:
        registry = _build_registry(db)
        approval_service = ApprovalService(registry)

        review = await approval_service.review_action(
            db,
            action_id=action_id,
            reviewer_id="reviewer_service",
            decision=request.decision,
            comment=request.comment,
        )

        if request.decision == "rejected":
            run_result = await db.execute(
                select(AgentRun).where(
                    AgentRun.run_id == run_id
                )
            )

            agent_run = run_result.scalar_one_or_none()

            if agent_run is not None:
                agent_run.status = "rejected"
                agent_run.completed_at = datetime.now(
                    timezone.utc
                )
                await db.commit()

            return {
                "action_id": action_id,
                "status": review.status,
                "message": review.message,
                "executed": False,
            }

        execution = await approval_service.execute_approved_action(
            db,
            action_id=action_id,
        )

        run_result = await db.execute(
            select(AgentRun).where(
                AgentRun.run_id == run_id
            )
        )

        agent_run = run_result.scalar_one_or_none()

        if agent_run is not None:
            agent_run.status = (
                "completed" if execution.success else "failed"
            )
            agent_run.completed_at = datetime.now(timezone.utc)
            await db.commit()

        return {
            "action_id": action_id,
            "status": execution.status,
            "message": execution.message,
            "executed": True,
            "execution_result": execution.execution_result,
        }

    except ActionNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval action not found.",
        )

    except (ApprovalConflictError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )

    except Exception:
        await db.rollback()
        logger.exception(
            "Approval workflow failed: action_id=%s",
            action_id,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Approval workflow failed. Check application logs.",
        )