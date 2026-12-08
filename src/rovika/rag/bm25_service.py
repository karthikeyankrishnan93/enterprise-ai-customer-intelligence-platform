"""BM25 lexical indexing and retrieval over Qdrant document chunks."""

import logging
import re
import time
from typing import Any

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

DEFAULT_REFRESH_SECONDS = 300
SCROLL_BATCH_SIZE = 256


class BM25IndexError(Exception):
    """Raised when the BM25 index cannot be built or searched."""


class BM25IndexService:
    """Build and search a lexical index from documents stored in Qdrant."""

    def __init__(
        self,
        qdrant_service: Any,
        refresh_seconds: int = DEFAULT_REFRESH_SECONDS,
    ) -> None:
        if (
            isinstance(refresh_seconds, bool)
            or not isinstance(refresh_seconds, int)
            or refresh_seconds <= 0
        ):
            raise ValueError("Refresh interval must be a positive integer.")

        self.qdrant_service = qdrant_service
        self.refresh_seconds = refresh_seconds
        self._documents: list[dict[str, Any]] = []
        self._index: BM25Okapi | None = None
        self._last_refresh = 0.0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Normalize text into lowercase alphanumeric tokens."""

        if not isinstance(text, str):
            return []

        return re.findall(r"[a-z0-9]+", text.lower())

    def refresh(self) -> int:
        """Rebuild the BM25 index from all valid Qdrant payloads."""

        client = getattr(self.qdrant_service, "client", None)

        if client is None:
            raise BM25IndexError(
                "Qdrant client is unavailable for BM25 index construction."
            )

        documents: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        offset = None

        try:
            while True:
                points, next_offset = client.scroll(
                    collection_name=self.qdrant_service.collection_name,
                    limit=SCROLL_BATCH_SIZE,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )

                for point in points:
                    payload = point.payload or {}
                    text = payload.get("text")
                    metadata = payload.get("metadata")
                    chunk_id = payload.get("chunk_id")

                    if not isinstance(text, str) or not text.strip():
                        continue

                    if not isinstance(metadata, dict):
                        continue

                    identity = str(
                        chunk_id if chunk_id else point.id
                    )

                    if identity in seen_ids:
                        continue

                    tokens = self.tokenize(text)

                    if not tokens:
                        continue

                    seen_ids.add(identity)

                    documents.append(
                        {
                            "point_id": str(point.id),
                            "chunk_id": chunk_id,
                            "text": text,
                            "metadata": metadata,
                            "_tokens": tokens,
                        }
                    )

                if next_offset is None:
                    break

                offset = next_offset

            if documents:
                self._index = BM25Okapi(
                    [document["_tokens"] for document in documents]
                )
            else:
                self._index = None

            self._documents = documents
            self._last_refresh = time.monotonic()

            logger.info(
                "BM25 index refreshed with %d document chunks.",
                len(documents),
            )

            return len(documents)

        except Exception as exc:
            logger.exception("Failed to refresh the BM25 index.")
            raise BM25IndexError(
                "Unable to build the BM25 lexical index."
            ) from exc

    def _refresh_if_stale(self) -> None:
        """Build the index initially and refresh it after the cache expires."""

        if (
            self._last_refresh == 0.0
            or time.monotonic() - self._last_refresh >= self.refresh_seconds
        ):
            self.refresh()

    def search(
        self,
        query: str,
        limit: int = 5,
        source_file: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return BM25-ranked chunks, optionally filtered by source filename."""

        if not isinstance(query, str) or not query.strip():
            raise BM25IndexError("Search query must be a non-empty string.")

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise BM25IndexError("Search limit must be a positive integer.")

        if source_file is not None and (
            not isinstance(source_file, str) or not source_file.strip()
        ):
            raise BM25IndexError(
                "Source filename must be a non-empty string or None."
            )

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        self._refresh_if_stale()

        if self._index is None or not self._documents:
            return []

        try:
            scores = self._index.get_scores(query_tokens)
            ranked: list[tuple[float, dict[str, Any]]] = []

            for score, document in zip(scores, self._documents):
                if source_file is not None:
                    actual_source = document["metadata"].get("source_file")

                    if actual_source != source_file.strip():
                        continue

                numeric_score = float(score)

                if numeric_score > 0:
                    ranked.append((numeric_score, document))

            ranked.sort(key=lambda item: item[0], reverse=True)

            results = []

            for score, document in ranked[:limit]:
                results.append(
                    {
                        "point_id": document["point_id"],
                        "chunk_id": document["chunk_id"],
                        "text": document["text"],
                        "metadata": document["metadata"],
                        "bm25_score": score,
                    }
                )

            return results

        except Exception as exc:
            logger.exception("BM25 lexical search failed.")
            raise BM25IndexError(
                "Unable to perform BM25 lexical search."
            ) from exc
