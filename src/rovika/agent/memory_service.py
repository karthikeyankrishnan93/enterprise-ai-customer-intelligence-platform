"""Persistent short-term and long-term memory for the Rovika AI agent."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from qdrant_client import models

from rovika.core.config import get_settings
from rovika.rag.embedding_service import EmbeddingService
from rovika.rag.qdrant_service import QdrantService

logger = logging.getLogger(__name__)

SHORT_TERM_MEMORY_LIMIT = 10
LONG_TERM_MEMORY_LIMIT = 100
MEMORY_EXPIRY_DAYS = 30
DEFAULT_TOP_K = 3


class AgentMemoryError(Exception):
    """Raised when agent memory operations fail."""


class AgentMemoryService:
    """Manage short-term conversation and persistent semantic memory."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
        short_term_limit: int = SHORT_TERM_MEMORY_LIMIT,
        expiry_days: int = MEMORY_EXPIRY_DAYS,
    ) -> None:
        if (
            isinstance(short_term_limit, bool)
            or not isinstance(short_term_limit, int)
            or short_term_limit <= 0
        ):
            raise ValueError("short_term_limit must be a positive integer.")

        if (
            isinstance(expiry_days, bool)
            or not isinstance(expiry_days, int)
            or expiry_days <= 0
        ):
            raise ValueError("expiry_days must be a positive integer.")

        self.embedding_service = embedding_service or EmbeddingService()
        self.qdrant_service = qdrant_service or QdrantService()

        settings = get_settings()

        self.collection_name = (
            f"{settings.qdrant_collection_name}_agent_memory"
        )
        self.vector_size = settings.embedding_dimension
        self.expiry_days = expiry_days
        self.short_term_limit = short_term_limit

        self._short_term: dict[
            str, deque[dict[str, str]]
        ] = defaultdict(
            lambda: deque(maxlen=self.short_term_limit)
        )

        self.ensure_collection()

    def ensure_collection(self) -> None:
        """Create a dedicated memory collection without changing RAG data."""

        try:
            client = self.qdrant_service.client

            if client.collection_exists(self.collection_name):
                collection = client.get_collection(self.collection_name)
                vectors = collection.config.params.vectors

                if not isinstance(vectors, models.VectorParams):
                    raise AgentMemoryError(
                        "Agent memory collection has unsupported vectors."
                    )

                if vectors.size != self.vector_size:
                    raise AgentMemoryError(
                        "Agent memory vector dimension mismatch."
                    )

                if vectors.distance != models.Distance.COSINE:
                    raise AgentMemoryError(
                        "Agent memory collection must use cosine distance."
                    )

                logger.info(
                    "Agent memory collection already exists: %s",
                    self.collection_name,
                )
                return

            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

            logger.info(
                "Created agent memory collection: %s",
                self.collection_name,
            )

        except AgentMemoryError:
            raise

        except Exception as exc:
            logger.exception(
                "Unable to initialize agent memory collection."
            )
            raise AgentMemoryError(
                "Unable to initialize persistent agent memory."
            ) from exc

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        """Add a message to the session's sliding-window memory."""

        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        if role not in {"user", "assistant", "tool"}:
            raise ValueError("Unsupported message role.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")

        self._short_term[session_id.strip()].append(
            {
                "role": role,
                "content": content.strip(),
            }
        )

    def get_recent_messages(
        self,
        session_id: str,
    ) -> list[dict[str, str]]:
        """Return recent messages for a session."""

        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        return list(self._short_term[session_id.strip()])

    def clear_short_term(self, session_id: str) -> None:
        """Clear short-term memory for a session."""

        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        self._short_term.pop(session_id.strip(), None)

    def store_fact(self, user_id: str, fact: str) -> str:
        """Persist a user-specific fact in the Qdrant memory collection."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("fact must be a non-empty string.")

        cleaned_fact = fact.strip()

        try:
            vector = self.embedding_service.embed_text(cleaned_fact)

            now = datetime.now(timezone.utc)
            expires_at = now + timedelta(days=self.expiry_days)

            point_id = str(uuid4())

            point = models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "user_id": user_id.strip(),
                    "fact": cleaned_fact,
                    "created_at": now.timestamp(),
                    "expires_at": expires_at.timestamp(),
                },
            )

            self.qdrant_service.client.upsert(
                collection_name=self.collection_name,
                points=[point],
                wait=True,
            )

            self._enforce_memory_limit(user_id.strip())

            logger.info(
                "Stored agent memory fact for user %s.",
                user_id,
            )

            return point_id

        except Exception as exc:
            logger.exception("Unable to store agent memory fact.")
            raise AgentMemoryError(
                "Unable to store persistent agent memory."
            ) from exc

    def retrieve_facts(
        self,
        user_id: str,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[str]:
        """Retrieve relevant, non-expired facts belonging to a user."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        try:
            now = datetime.now(timezone.utc)
            vector = self.embedding_service.embed_text(query.strip())

            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(
                            value=user_id.strip()
                        ),
                    ),
                    models.FieldCondition(
                        key="expires_at",
                        range=models.Range(gt=now.timestamp()),
                    ),
                ]
            )

            response = self.qdrant_service.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

            facts: list[str] = []

            for point in response.points:
                payload = point.payload or {}
                fact = payload.get("fact")

                if isinstance(fact, str) and fact.strip():
                    facts.append(fact.strip())

            logger.info(
                "Retrieved %d memory facts for user %s.",
                len(facts),
                user_id,
            )

            return facts

        except Exception as exc:
            logger.exception("Unable to retrieve agent memory.")
            raise AgentMemoryError(
                "Unable to retrieve persistent agent memory."
            ) from exc

    def _enforce_memory_limit(self, user_id: str) -> None:
        """Retain the newest configured number of facts per user."""

        client = self.qdrant_service.client

        records, _ = client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id),
                    )
                ]
            ),
            limit=LONG_TERM_MEMORY_LIMIT + 1,
            with_payload=True,
            with_vectors=False,
        )

        if len(records) <= LONG_TERM_MEMORY_LIMIT:
            return

        records.sort(
            key=lambda point: (
                (point.payload or {}).get("created_at", 0)
            )
        )

        excess = records[:-LONG_TERM_MEMORY_LIMIT]

        client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(
                points=[point.id for point in excess]
            ),
            wait=True,
        )

        logger.info(
            "Removed %d old memory facts for user %s.",
            len(excess),
            user_id,
        )

    def clear(self, session_id: str) -> None:
        """Clear short-term memory for a session."""

        self.clear_short_term(session_id)

    def close(self) -> None:
        """Close the Qdrant client connection."""

        self.qdrant_service.close()