"""Qdrant vector database service for the Rovika platform."""

import logging
import math
from typing import Any, Sequence

from qdrant_client import QdrantClient, models

from rovika.core.config import get_settings

logger = logging.getLogger(__name__)


class QdrantService:
    """Manage Qdrant connectivity, collections, and vector search."""

    def __init__(self) -> None:
        """Initialize the Qdrant client using application settings."""

        settings = get_settings()

        api_key = settings.qdrant_api_key.get_secret_value() or None

        self.collection_name = settings.qdrant_collection_name
        self.vector_size = settings.embedding_dimension

        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=api_key,
            timeout=10,
        )

    def health_check(self) -> bool:
        """Check whether Qdrant is reachable."""

        try:
            self.client.get_collections()
            logger.info("Qdrant health check successful.")
            return True

        except Exception:
            logger.exception("Qdrant health check failed.")
            return False

    def ensure_collection(self) -> bool:
        """
        Create the collection if it does not exist.

        Returns:
            True if a new collection was created.
            False if the collection already existed and was valid.
        """

        if self.client.collection_exists(self.collection_name):
            collection = self.client.get_collection(self.collection_name)
            vectors = collection.config.params.vectors

            if not isinstance(vectors, models.VectorParams):
                raise ValueError(
                    "The existing collection uses an unsupported "
                    "named-vector configuration."
                )

            if vectors.size != self.vector_size:
                raise ValueError(
                    f"Collection dimension mismatch: expected "
                    f"{self.vector_size}, found {vectors.size}."
                )

            if vectors.distance != models.Distance.COSINE:
                raise ValueError(
                    "Existing collection distance metric must be COSINE."
                )

            logger.info(
                "Qdrant collection '%s' already exists and is valid.",
                self.collection_name,
            )
            return False

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        logger.info(
            "Created Qdrant collection '%s' with vector size %d.",
            self.collection_name,
            self.vector_size,
        )

        return True

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        source_file: str | None = None,
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search for semantically similar document chunks.

        Args:
            query_vector: Embedding generated from the user question.
            limit: Maximum number of results.
            source_file: Optional source filename filter.
            score_threshold: Optional minimum similarity score.

        Returns:
            Matching chunks with text, metadata, and similarity scores.
        """

        if isinstance(query_vector, (str, bytes)) or not isinstance(
            query_vector, Sequence
        ):
            raise ValueError("Query vector must be a sequence of numbers.")

        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query vector dimension mismatch: expected "
                f"{self.vector_size}, received {len(query_vector)}."
            )

        vector: list[float] = []

        for value in query_vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Query vector must contain only numeric values.")

            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                raise ValueError(
                    "Query vector must contain only finite values."
                )

            vector.append(numeric_value)

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("Search limit must be a positive integer.")

        if source_file is not None:
            if not isinstance(source_file, str) or not source_file.strip():
                raise ValueError("Source filename must be a non-empty string.")

        if score_threshold is not None:
            if (
                isinstance(score_threshold, bool)
                or not isinstance(score_threshold, (int, float))
                or not math.isfinite(float(score_threshold))
            ):
                raise ValueError("Score threshold must be a finite number.")

        query_filter = None

        if source_file is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.source_file",
                        match=models.MatchValue(value=source_file.strip()),
                    )
                ]
            )

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=(
                    float(score_threshold)
                    if score_threshold is not None
                    else None
                ),
                with_payload=True,
            )

            results: list[dict[str, Any]] = []

            for point in response.points:
                payload = point.payload or {}

                text = payload.get("text")
                metadata = payload.get("metadata")
                chunk_id = payload.get("chunk_id")

                if not isinstance(text, str) or not isinstance(metadata, dict):
                    logger.warning(
                        "Skipping Qdrant point %s due to invalid payload.",
                        point.id,
                    )
                    continue

                results.append(
                    {
                        "point_id": str(point.id),
                        "chunk_id": chunk_id,
                        "text": text,
                        "metadata": metadata,
                        "score": float(point.score),
                    }
                )

            logger.info(
                "Qdrant search returned %d results from collection '%s'.",
                len(results),
                self.collection_name,
            )

            return results

        except Exception:
            logger.exception("Qdrant semantic search failed.")
            raise

    def close(self) -> None:
        """Close the Qdrant client connection."""

        self.client.close()
        logger.info("Qdrant client connection closed.")