"""Token-aware text chunking for the Rovika RAG knowledge base."""

import hashlib
import logging
from copy import deepcopy
from typing import Any
import tiktoken

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 200
DEFAULT_CHUNK_OVERLAP = 30
DEFAULT_ENCODING = "cl100k_base"

class RAGChunkerError(Exception):
    """Raised when document chunking fails."""

class RAGChunker:
    """Split document units into overlapping token-based chunks."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        encoding_name: str = DEFAULT_ENCODING,
    ) -> None:
        """Initialize the chunker with validated settings."""

        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size <= 0
        ):
            raise ValueError("Chunk size must be a positive integer.")

        if (
            isinstance(chunk_overlap, bool)
            or not isinstance(chunk_overlap, int)
            or chunk_overlap < 0
        ):
            raise ValueError("Chunk overlap must be a non-negative integer.")

        if chunk_overlap >= chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")

        if not isinstance(encoding_name, str) or not encoding_name.strip():
            raise ValueError("Encoding name must be a non-empty string.")

        try:
            self.encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:
            raise ValueError(
                f"Unsupported tokenizer encoding: {encoding_name}"
            ) from exc

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding_name = encoding_name

    def chunk_documents(
        self,
        document_units: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Convert loader output into searchable chunks.

        Each input unit is chunked independently so its original
        page, section, or row metadata remains traceable.
        """

        if not isinstance(document_units, list):
            raise RAGChunkerError("Document units must be provided as a list.")

        all_chunks: list[dict[str, Any]] = []

        for unit_index, unit in enumerate(document_units):
            if not isinstance(unit, dict):
                raise RAGChunkerError(
                    f"Document unit {unit_index} must be a dictionary."
                )

            text = unit.get("text")
            metadata = unit.get("metadata")

            if not isinstance(text, str):
                raise RAGChunkerError(
                    f"Document unit {unit_index} must contain text."
                )

            if not isinstance(metadata, dict):
                raise RAGChunkerError(
                    f"Document unit {unit_index} must contain metadata."
                )

            cleaned_text = text.strip()

            if not cleaned_text:
                continue

            unit_chunks = self._chunk_single_unit(
                text=cleaned_text,
                metadata=metadata,
            )

            all_chunks.extend(unit_chunks)

        logger.info(
            "Created %d chunks from %d document units.",
            len(all_chunks),
            len(document_units),
        )

        return all_chunks

    def _chunk_single_unit(
        self,
        text: str,
        metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Split one document unit and preserve its metadata."""

        token_ids = self.encoding.encode(text)

        if not token_ids:
            return []

        token_step = self.chunk_size - self.chunk_overlap
        chunks: list[dict[str, Any]] = []

        for start in range(0, len(token_ids), token_step):
            end = min(start + self.chunk_size, len(token_ids))

            chunk_tokens = token_ids[start:end]
            chunk_text = self.encoding.decode(chunk_tokens).strip()

            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "token_count": len(chunk_tokens),
                        "start_token": start,
                        "end_token": end,
                    }
                )

            if end >= len(token_ids):
                break

        total_chunks = len(chunks)
        results: list[dict[str, Any]] = []

        for chunk_index, chunk in enumerate(chunks):
            chunk_metadata = deepcopy(metadata)

            chunk_metadata.update(
                {
                    "chunk_index": chunk_index,
                    "chunk_count": total_chunks,
                    "token_count": chunk["token_count"],
                    "start_token": chunk["start_token"],
                    "end_token": chunk["end_token"],
                    "chunking_strategy": "token_overlap",
                    "tokenizer": self.encoding_name,
                }
            )

            chunk_id = self._generate_chunk_id(
                text=chunk["text"],
                metadata=chunk_metadata,
            )

            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk["text"],
                    "metadata": chunk_metadata,
                }
            )

        return results

    @staticmethod
    def _generate_chunk_id(
        text: str,
        metadata: dict[str, Any],
    ) -> str:
        """Generate a deterministic SHA-256 identifier for a chunk."""

        identity_fields = {
            "source_file": metadata.get("source_file"),
            "page_number": metadata.get("page_number"),
            "section": metadata.get("section"),
            "row_number": metadata.get("row_number"),
            "chunk_index": metadata.get("chunk_index"),
            "text": text,
        }

        identity_string = repr(
            sorted(identity_fields.items())
        )

        return hashlib.sha256(
            identity_string.encode("utf-8")
        ).hexdigest()