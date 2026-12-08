"""Hybrid semantic and BM25 retrieval with Reciprocal Rank Fusion."""

import logging
from typing import Any

from rovika.rag.bm25_service import BM25IndexService
from rovika.rag.embedding_service import EmbeddingService
from rovika.rag.qdrant_service import QdrantService

logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60


class RAGRetrievalError(Exception):
    """Raised when document retrieval fails."""


class RAGRetrievalService:
    """Combine Qdrant semantic search and BM25 lexical search."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
        bm25_service: BM25IndexService | None = None,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError("RRF constant must be a positive integer.")

        self.embedding_service = embedding_service or EmbeddingService()
        self.qdrant_service = qdrant_service or QdrantService()
        self.bm25_service = bm25_service or BM25IndexService(
            self.qdrant_service
        )
        self.rrf_k = rrf_k

        embedding_dimension = self.embedding_service.expected_dimension
        qdrant_dimension = self.qdrant_service.vector_size

        if embedding_dimension != qdrant_dimension:
            raise ValueError(
                "Embedding and Qdrant dimensions do not match: "
                f"embedding={embedding_dimension}, "
                f"qdrant={qdrant_dimension}."
            )

        logger.info(
            "Hybrid retrieval initialized. Collection: %s, dimension: %d.",
            self.qdrant_service.collection_name,
            qdrant_dimension,
        )

    @staticmethod
    def _validate_query(query: str) -> str:
        """Validate and normalize the user query."""

        if not isinstance(query, str):
            raise RAGRetrievalError("Query must be a string.")

        cleaned_query = query.strip()

        if not cleaned_query:
            raise RAGRetrievalError("Query cannot be empty.")

        return cleaned_query

    @staticmethod
    def _validate_limit(limit: int) -> None:
        """Validate the maximum number of results."""

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
        ):
            raise RAGRetrievalError(
                "Result limit must be a positive integer."
            )

    @staticmethod
    def _validate_source_file(source_file: str | None) -> None:
        """Validate an optional source-file filter."""

        if source_file is not None and (
            not isinstance(source_file, str) or not source_file.strip()
        ):
            raise RAGRetrievalError(
                "Source file must be a non-empty string or None."
            )

    @staticmethod
    def _document_key(document: dict[str, Any]) -> tuple[str, str]:
        """Create a stable identity for cross-retriever deduplication."""

        chunk_id = document.get("chunk_id")

        if chunk_id:
            return ("chunk_id", str(chunk_id))

        point_id = document.get("point_id")

        if point_id:
            return ("point_id", str(point_id))

        metadata = document.get("metadata") or {}
        source = str(metadata.get("source_file", ""))
        text = str(document.get("text", ""))

        return ("content", f"{source}:{text}")

    def _reciprocal_rank_fusion(
        self,
        semantic_results: list[dict[str, Any]],
        lexical_results: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """Fuse ranked lists using RRF and preserve source scores."""

        fused: dict[tuple[str, str], dict[str, Any]] = {}

        ranked_lists = (
            ("semantic", semantic_results),
            ("bm25", lexical_results),
        )

        for method, documents in ranked_lists:
            for rank, document in enumerate(documents, start=1):
                key = self._document_key(document)

                if key not in fused:
                    fused[key] = {
                        **document,
                        "rrf_score": 0.0,
                        "retrieval_methods": [],
                    }

                item = fused[key]
                item["rrf_score"] += 1.0 / (self.rrf_k + rank)

                if method not in item["retrieval_methods"]:
                    item["retrieval_methods"].append(method)

                if method == "semantic":
                    item["semantic_score"] = float(
                        document.get("score", 0.0)
                    )
                    item["score"] = float(document.get("score", 0.0))

                else:
                    item["bm25_score"] = float(
                        document.get("bm25_score", 0.0)
                    )

                    if "score" not in item:
                        item["score"] = 0.0

        results = list(fused.values())

        results.sort(
            key=lambda item: (
                item["rrf_score"],
                item.get("semantic_score", 0.0),
                item.get("bm25_score", 0.0),
            ),
            reverse=True,
        )

        return results[:limit]

    def search(
        self,
        query: str,
        limit: int = 5,
        source_file: str | None = None,
        score_threshold: float | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve and fuse semantic and lexical search results.

        Semantic score threshold applies only to Qdrant similarity scores.
        BM25 uses its own ranked results because its score scale differs.
        """

        cleaned_query = self._validate_query(query)
        self._validate_limit(limit)
        self._validate_source_file(source_file)

        try:
            query_vector = self.embedding_service.embed_text(cleaned_query)

            semantic_results = self.qdrant_service.search(
                query_vector=query_vector,
                limit=limit,
                source_file=source_file,
                score_threshold=score_threshold,
            )

            if not isinstance(semantic_results, list):
                raise RAGRetrievalError(
                    "Qdrant returned an invalid search response."
                )

            lexical_results: list[dict[str, Any]] = []

            try:
                lexical_results = self.bm25_service.search(
                    query=cleaned_query,
                    limit=limit,
                    source_file=source_file,
                )

                if not isinstance(lexical_results, list):
                    logger.warning(
                        "BM25 returned an invalid response; "
                        "using semantic results only."
                    )
                    lexical_results = []

            except Exception:
                # Keep the existing semantic retrieval available if the
                # lexical index is temporarily unavailable.
                logger.exception(
                    "BM25 search failed; falling back to semantic results."
                )

            results = self._reciprocal_rank_fusion(
                semantic_results=semantic_results,
                lexical_results=lexical_results,
                limit=limit,
            )

            logger.info(
                "Hybrid retrieval completed. Semantic: %d, BM25: %d, "
                "fused: %d.",
                len(semantic_results),
                len(lexical_results),
                len(results),
            )

            return {
                "query": cleaned_query,
                "results": results,
                "result_count": len(results),
                "retrieval_mode": (
                    "hybrid" if lexical_results else "semantic_fallback"
                ),
            }

        except RAGRetrievalError:
            raise

        except Exception as exc:
            logger.exception("Hybrid document retrieval failed.")

            raise RAGRetrievalError(
                "Unable to retrieve relevant documents."
            ) from exc
