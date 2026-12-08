"""Protected advanced RAG chat API with PostgreSQL persistence and SSE."""

import hashlib
import json
import logging
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rovika.api.dependencies import require_api_key
from rovika.api.routes.search import get_retrieval_service
from rovika.core.config import get_settings
from rovika.database.database import get_db
from rovika.database.models import Conversation, ConversationMessage
from rovika.rag.advanced_retrieval import AdvancedRAGRetrievalService
from rovika.rag.generation_service import (
    MAX_CONVERSATION_HISTORY_MESSAGES,
    RAGGenerationError,
    RAGGenerationService,
)
from rovika.rag.streaming_generation_service import (
    StreamingRAGGenerationService,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["RAG Chat"],
    dependencies=[Depends(require_api_key)],
)


class ChatRequest(BaseModel):
    """Validate incoming RAG chat requests."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=5000)
    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    limit: int = Field(default=5, ge=1, le=20)
    source_file: str | None = Field(default=None, max_length=255)
    score_threshold: float | None = Field(default=None, ge=-1, le=1)


@lru_cache(maxsize=1)
def get_generation_service() -> RAGGenerationService:
    """Create and cache the standard generation service."""

    return RAGGenerationService()


@lru_cache(maxsize=1)
def get_advanced_retrieval_service() -> AdvancedRAGRetrievalService:
    """Create and cache the advanced retrieval service."""

    return AdvancedRAGRetrievalService(
        retrieval_service=get_retrieval_service()
    )


@lru_cache(maxsize=1)
def get_streaming_generation_service() -> StreamingRAGGenerationService:
    """Create and cache the streaming generation service."""

    return StreamingRAGGenerationService(
        generation_service=get_generation_service()
    )


def get_authenticated_user_id() -> str:
    """Create a stable identity from the configured API key."""

    api_key = get_settings().api_key.get_secret_value()

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured.",
        )

    return hashlib.sha256(
        api_key.encode("utf-8")
    ).hexdigest()


async def _load_or_create_conversation(
    request: ChatRequest,
    db: AsyncSession,
    user_id: str,
) -> tuple[Conversation, str]:
    """Load an owned conversation or create a new one."""

    conversation_id = request.conversation_id or uuid4().hex
    conversation = await db.get(Conversation, conversation_id)

    if request.conversation_id:
        if conversation is None or conversation.user_id != user_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )
    else:
        conversation = Conversation(
            conversation_id=conversation_id,
            user_id=user_id,
            title=request.query.strip()[:500],
        )
        db.add(conversation)
        await db.flush()

    return conversation, conversation_id


async def _load_conversation_history(
    conversation_id: str,
    db: AsyncSession,
) -> list[dict[str, str]]:
    """Load the previous sliding-window conversation history."""

    history_result = await db.scalars(
        select(ConversationMessage)
        .where(
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.role.in_(["user", "assistant"]),
        )
        .order_by(
            ConversationMessage.created_at.desc(),
            ConversationMessage.message_id.desc(),
        )
        .limit(MAX_CONVERSATION_HISTORY_MESSAGES)
    )

    previous_messages = list(reversed(history_result.all()))

    return [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in previous_messages
    ]


def _format_source_references(
    answer: str,
    citations: list[dict[str, Any]],
) -> str:
    """Append readable references to a validated answer."""

    if not citations or answer == "I don't have information on that.":
        return answer

    references = []

    for citation in citations:
        source = citation["source"]
        page = citation.get("page")

        if page is not None:
            reference = f"[Source: {source}, Page {page}]"
        else:
            reference = f"[Source: {source}]"

        if reference not in references:
            references.append(reference)

    if references:
        return answer + "\n\n" + "\n".join(references)

    return answer


async def _retrieve_documents(
    request: ChatRequest,
) -> dict[str, Any]:
    """Run advanced query rewriting, HyDE, hybrid retrieval and reranking."""

    service = get_advanced_retrieval_service()

    return await service.search(
        query=request.query,
        limit=request.limit,
        source_file=request.source_file,
        score_threshold=request.score_threshold,
    )


async def _persist_user_message(
    conversation_id: str,
    query: str,
    db: AsyncSession,
) -> None:
    """Persist the current user message."""

    db.add(
        ConversationMessage(
            message_id=uuid4().hex,
            conversation_id=conversation_id,
            role="user",
            content=query.strip(),
            citations=[],
        )
    )
    await db.commit()


async def _persist_assistant_message(
    conversation: Conversation,
    conversation_id: str,
    answer: str,
    citations: list[dict[str, Any]],
    db: AsyncSession,
) -> None:
    """Persist the final assistant answer and citations."""

    db.add(
        ConversationMessage(
            message_id=uuid4().hex,
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            citations=citations,
        )
    )

    conversation.updated_at = datetime.now(timezone.utc)
    await db.commit()


@router.post("/chat")
async def chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Generate a grounded answer using advanced RAG."""

    user_id = get_authenticated_user_id()
    conversation_id = request.conversation_id or uuid4().hex

    try:
        conversation, conversation_id = await _load_or_create_conversation(
            request, db, user_id
        )

        history = await _load_conversation_history(
            conversation_id, db
        )

        await _persist_user_message(
            conversation_id, request.query, db
        )

        retrieval_result = await _retrieve_documents(request)
        documents = retrieval_result.get("results")

        if not isinstance(documents, list):
            raise ValueError("Advanced retrieval returned invalid results.")

        generated = await get_generation_service().generate_answer(
            query=request.query,
            retrieval_results=documents,
            conversation_history=history,
        )

        citations = generated.get("citations", [])
        answer = _format_source_references(
            generated["answer"], citations
        )

        await _persist_assistant_message(
            conversation,
            conversation_id,
            answer,
            citations,
            db,
        )

        return {
            "conversation_id": conversation_id,
            "query": request.query,
            "rewritten_query": retrieval_result.get("rewritten_query"),
            "retrieval_mode": retrieval_result.get("retrieval_mode"),
            "answer": answer,
            "citations": citations,
            "retrieved_chunks": retrieval_result.get(
                "result_count", len(documents)
            ),
            "candidate_count": retrieval_result.get(
                "candidate_count", len(documents)
            ),
            "history_messages_used": len(history),
        }

    except HTTPException:
        raise

    except Exception as exc:
        await db.rollback()
        logger.exception(
            "RAG chat request failed. Conversation ID: %s",
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The chat service is temporarily unavailable.",
        ) from exc


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Stream provisional answer tokens and validate citations at completion."""

    user_id = get_authenticated_user_id()
    conversation_id = request.conversation_id or uuid4().hex

    try:
        conversation, conversation_id = await _load_or_create_conversation(
            request, db, user_id
        )

        history = await _load_conversation_history(
            conversation_id, db
        )

        await _persist_user_message(
            conversation_id, request.query, db
        )

        retrieval_result = await _retrieve_documents(request)
        documents = retrieval_result.get("results")

        if not isinstance(documents, list):
            raise ValueError(
                "Advanced retrieval returned invalid results."
            )

        response_metadata = {
            "conversation_id": conversation_id,
            "query": request.query,
            "rewritten_query": retrieval_result.get("rewritten_query"),
            "retrieval_mode": retrieval_result.get("retrieval_mode"),
            "retrieved_chunks": retrieval_result.get(
                "result_count", len(documents)
            ),
            "candidate_count": retrieval_result.get(
                "candidate_count", len(documents)
            ),
            "history_messages_used": len(history),
        }

        async def event_stream():
            """Generate and deliver SSE events incrementally."""

            validated = False

            yield (
                "event: metadata\n"
                f"data: {json.dumps(response_metadata)}\n\n"
            )

            try:
                async for event in (
                    get_streaming_generation_service().stream_answer(
                        query=request.query,
                        retrieval_results=documents,
                        conversation_history=history,
                    )
                ):
                    event_type = event.get("type")

                    if event_type == "token":
                        yield (
                            "event: token\n"
                            f"data: {json.dumps({'content': event['content']})}\n\n"
                        )

                    elif event_type == "validated":
                        generated = event["response"]
                        citations = generated.get("citations", [])

                        answer = _format_source_references(
                            generated["answer"],
                            citations,
                        )

                        await _persist_assistant_message(
                            conversation,
                            conversation_id,
                            answer,
                            citations,
                            db,
                        )

                        validated = True

                        yield (
                            "event: citations\n"
                            f"data: {json.dumps({'citations': citations})}\n\n"
                        )

                        yield (
                            "event: done\n"
                            f"data: {json.dumps({'conversation_id': conversation_id, 'validated': True})}\n\n"
                        )

                if not validated:
                    raise RAGGenerationError(
                        "Streaming generation did not produce a validated response."
                    )

            except Exception:
                await db.rollback()

                logger.exception(
                    "Streaming generation or validation failed. "
                    "Conversation ID: %s",
                    conversation_id,
                )

                yield (
                    "event: error\n"
                    f"data: {json.dumps({'message': 'The answer could not be validated. Please discard the partial response and try again.', 'conversation_id': conversation_id})}\n\n"
                )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except HTTPException:
        raise

    except Exception as exc:
        await db.rollback()

        logger.exception(
            "Streaming RAG chat request failed. Conversation ID: %s",
            conversation_id,
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The streaming chat service is temporarily unavailable.",
        ) from exc


@router.get("/chat/{conversation_id}/history")
async def get_chat_history(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Retrieve messages belonging to the authenticated user's conversation."""

    user_id = get_authenticated_user_id()

    try:
        conversation = await db.scalar(
            select(Conversation).where(
                Conversation.conversation_id == conversation_id,
                Conversation.user_id == user_id,
            )
        )

        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )

        result = await db.scalars(
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation_id
            )
            .order_by(
                ConversationMessage.created_at.asc(),
                ConversationMessage.message_id.asc(),
            )
        )

        messages = result.all()

        return {
            "conversation_id": conversation.conversation_id,
            "title": conversation.title,
            "summary": conversation.summary,
            "message_count": len(messages),
            "messages": [
                {
                    "message_id": message.message_id,
                    "role": message.role,
                    "content": message.content,
                    "citations": message.citations,
                    "token_count": message.token_count,
                    "created_at": message.created_at.isoformat(),
                }
                for message in messages
            ],
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Conversation history retrieval failed: %s",
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history is temporarily unavailable.",
        ) from exc