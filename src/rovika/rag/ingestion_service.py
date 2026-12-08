"""Document ingestion pipeline for the Rovika RAG knowledge base."""

import json
import logging
from typing import Any
from uuid import UUID
from qdrant_client import models
from rovika.rag.chunker import RAGChunker
from rovika.rag.document_loader import RAGDocumentLoader
from rovika.rag.embedding_service import EmbeddingService
from rovika.rag.qdrant_service import QdrantService

logger = logging.getLogger(__name__)

class RAGIngestionError(Exception):
    """Raised when document ingestion fails."""

class RAGIngestionService:
    """Load, chunk, embed, and store documents in Qdrant."""

    def __init__(
        self,
        document_loader: RAGDocumentLoader | None = None,
        chunker: RAGChunker | None = None,
        embedding_service: EmbeddingService | None = None,
        qdrant_service: QdrantService | None = None,
    ) -> None:
        """Initialize ingestion dependencies."""

        self.document_loader = document_loader or RAGDocumentLoader()
        self.chunker = chunker or RAGChunker()
        self.embedding_service = embedding_service or EmbeddingService()
        self.qdrant_service = qdrant_service or QdrantService()

        self.collection_name = self.qdrant_service.collection_name
        self.vector_size = self.qdrant_service.vector_size

        if (
            isinstance(self.vector_size, bool)
            or not isinstance(self.vector_size, int)
            or self.vector_size <= 0
        ):
            raise ValueError("Qdrant vector size must be a positive integer.")

        if self.embedding_service.expected_dimension != self.vector_size:
            raise ValueError(
                "Embedding dimension and Qdrant vector size do not match."
            )

    def ingest_file(self, file_path: str) -> dict[str, Any]:
        """
        Ingest one supported document into Qdrant.

        Re-ingesting the same unchanged chunks updates existing points
        because each chunk receives a deterministic UUID.
        """

        if not isinstance(file_path, str) or not file_path.strip():
            raise RAGIngestionError(
                "A valid document file path must be provided."
            )

        try:
            # 1. Extract text and source metadata.
            document_units = self.document_loader.load_file(file_path)

            if not document_units:
                raise RAGIngestionError(
                    "Document loader returned no readable content."
                )

            # 2. Split document units into overlapping chunks.
            chunks = self.chunker.chunk_documents(document_units)

            if not chunks:
                raise RAGIngestionError(
                    "No searchable chunks were generated from the document."
                )

            # 3. Generate embeddings for all chunks.
            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_service.embed_texts(texts)

            if len(embeddings) != len(chunks):
                raise RAGIngestionError(
                    "Embedding count does not match the chunk count."
                )

            # 4. Validate vectors and build Qdrant points.
            points = []

            for chunk, vector in zip(chunks, embeddings):
                if not isinstance(chunk, dict):
                    raise RAGIngestionError(
                        "Generated chunk must be a dictionary."
                    )

                chunk_id = chunk.get("chunk_id")
                chunk_text = chunk.get("text")
                metadata = chunk.get("metadata")

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    raise RAGIngestionError(
                        "Generated chunk contains an invalid chunk ID."
                    )

                if not isinstance(chunk_text, str) or not chunk_text.strip():
                    raise RAGIngestionError(
                        "Generated chunk contains empty text."
                    )

                if not isinstance(metadata, dict):
                    raise RAGIngestionError(
                        "Generated chunk contains invalid metadata."
                    )

                if len(vector) != self.vector_size:
                    raise RAGIngestionError(
                        "Embedding vector dimension does not match "
                        "the Qdrant collection."
                    )

                # Qdrant accepts UUID point IDs, not arbitrary SHA-256 strings.
                # Retain the original SHA-256 chunk ID in the payload.
                point_id = UUID(hex=chunk_id[:32])

                payload = {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": metadata,
                }

                # Ensure payload values can be serialized as JSON.
                try:
                    json.dumps(payload, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise RAGIngestionError(
                        "Chunk payload contains non-JSON-compatible metadata."
                    ) from exc

                points.append(
                    models.PointStruct(
                        id=str(point_id),
                        vector=vector,
                        payload=payload,
                    )
                )

            # 5. Validate or create the configured collection.
            collection_created = self.qdrant_service.ensure_collection()

            # 6. Upsert points. Repeated ingestion updates matching IDs.
            response = self.qdrant_service.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

            result = {
                "source_file": chunks[0]["metadata"].get("source_file"),
                "units_processed": len(document_units),
                "chunks_created": len(chunks),
                "points_upserted": len(points),
                "collection_name": self.collection_name,
                "collection_created": collection_created,
                "operation_status": getattr(response, "status", "completed"),
            }

            logger.info(
                "Ingested %s: %d units, %d chunks, %d Qdrant points.",
                result["source_file"],
                result["units_processed"],
                result["chunks_created"],
                result["points_upserted"],
            )

            return result

        except RAGIngestionError:
            raise

        except Exception as exc:
            logger.exception(
                "Document ingestion failed for: %s",
                file_path,
            )
            raise RAGIngestionError(
                f"Unable to ingest document: {file_path}"
            ) from exc

    def close(self) -> None:
        """Close the Qdrant client connection."""

        self.qdrant_service.close()
        logger.info("RAG ingestion service closed.")