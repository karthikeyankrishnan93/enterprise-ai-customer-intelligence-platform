"""Unit tests for the RAG document ingestion service."""

from unittest.mock import MagicMock
import pytest
from rovika.rag.ingestion_service import (
    RAGIngestionError,
    RAGIngestionService,
)

class FakeDocumentLoader:
    """Mock document loader."""

    def __init__(self, units=None, error=None):
        self.units = units if units is not None else [
            {
                "text": "Rovika company policy document.",
                "metadata": {
                    "source_file": "policy.txt",
                    "page_number": None,
                    "section": None,
                    "row_number": None,
                },
            }
        ]
        self.error = error

    def load_file(self, file_path):
        if self.error:
            raise self.error
        return self.units

class FakeChunker:
    """Mock document chunker."""

    def __init__(self, chunks=None, error=None):
        self.chunks = chunks if chunks is not None else [
            {
                "chunk_id": "a" * 64,
                "text": "Rovika company policy document.",
                "metadata": {
                    "source_file": "policy.txt",
                    "chunk_index": 0,
                    "chunk_count": 1,
                    "token_count": 5,
                },
            }
        ]
        self.error = error

    def chunk_documents(self, units):
        if self.error:
            raise self.error
        return self.chunks

class FakeEmbeddingService:
    """Mock embedding service."""

    def __init__(self, embeddings=None, error=None, dimension=384):
        self.expected_dimension = dimension
        self.embeddings = embeddings
        self.error = error
        self.received_texts = None

    def embed_texts(self, texts):
        self.received_texts = texts

        if self.error:
            raise self.error

        if self.embeddings is not None:
            return self.embeddings

        return [[0.1] * self.expected_dimension for _ in texts]

class FakeQdrantService:
    """Mock Qdrant service and client."""

    def __init__(
        self,
        collection_name="rovika_knowledge_base",
        vector_size=384,
        collection_created=False,
    ):
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.collection_created = collection_created
        self.ensure_collection_calls = 0
        self.close_calls = 0
        self.client = MagicMock()
        self.client.upsert.return_value = MagicMock(
            status="completed"
        )

    def ensure_collection(self):
        self.ensure_collection_calls += 1
        return self.collection_created

    def close(self):
        self.close_calls += 1

@pytest.fixture
def ingestion_dependencies():
    return {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(),
        "embedding_service": FakeEmbeddingService(),
        "qdrant_service": FakeQdrantService(),
    }

@pytest.fixture
def ingestion_service(ingestion_dependencies):
    return RAGIngestionService(**ingestion_dependencies)

def test_service_initializes_with_dependencies(ingestion_dependencies):
    service = RAGIngestionService(**ingestion_dependencies)

    assert service.collection_name == "rovika_knowledge_base"
    assert service.vector_size == 384

def test_service_rejects_embedding_dimension_mismatch():
    dependencies = {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(),
        "embedding_service": FakeEmbeddingService(dimension=128),
        "qdrant_service": FakeQdrantService(vector_size=384),
    }

    with pytest.raises(ValueError, match="do not match"):
        RAGIngestionService(**dependencies)

@pytest.mark.parametrize("file_path", ["", " ", None, 123])
def test_ingest_file_rejects_invalid_path(
    ingestion_service,
    file_path,
):
    with pytest.raises(RAGIngestionError):
        ingestion_service.ingest_file(file_path)

def test_ingest_file_returns_expected_result(
    ingestion_service,
):
    result = ingestion_service.ingest_file("policy.txt")

    assert result["source_file"] == "policy.txt"
    assert result["units_processed"] == 1
    assert result["chunks_created"] == 1
    assert result["points_upserted"] == 1
    assert result["collection_name"] == "rovika_knowledge_base"
    assert result["operation_status"] == "completed"

def test_ingest_file_generates_embedding_for_each_chunk(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.ingest_file("policy.txt")

    embedding_service = ingestion_dependencies["embedding_service"]

    assert embedding_service.received_texts == [
        "Rovika company policy document."
    ]

def test_ingest_file_validates_collection(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.ingest_file("policy.txt")

    qdrant = ingestion_dependencies["qdrant_service"]

    assert qdrant.ensure_collection_calls == 1

def test_ingest_file_upserts_points(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.ingest_file("policy.txt")

    qdrant = ingestion_dependencies["qdrant_service"]

    qdrant.client.upsert.assert_called_once()

    kwargs = qdrant.client.upsert.call_args.kwargs

    assert kwargs["collection_name"] == "rovika_knowledge_base"
    assert kwargs["wait"] is True
    assert len(kwargs["points"]) == 1

def test_ingest_file_uses_uuid_point_id(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.ingest_file("policy.txt")

    qdrant = ingestion_dependencies["qdrant_service"]
    point = qdrant.client.upsert.call_args.kwargs["points"][0]

    from uuid import UUID

    assert isinstance(UUID(point.id), UUID)

def test_ingest_file_preserves_original_chunk_id(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.ingest_file("policy.txt")

    qdrant = ingestion_dependencies["qdrant_service"]
    point = qdrant.client.upsert.call_args.kwargs["points"][0]

    assert point.payload["chunk_id"] == "a" * 64

def test_ingest_file_preserves_source_metadata(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.ingest_file("policy.txt")

    qdrant = ingestion_dependencies["qdrant_service"]
    point = qdrant.client.upsert.call_args.kwargs["points"][0]

    assert point.payload["metadata"]["source_file"] == "policy.txt"

def test_ingest_file_preserves_chunk_text(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.ingest_file("policy.txt")

    qdrant = ingestion_dependencies["qdrant_service"]
    point = qdrant.client.upsert.call_args.kwargs["points"][0]

    assert point.payload["text"] == "Rovika company policy document."

def test_ingest_file_handles_multiple_chunks():
    chunks = [
        {
            "chunk_id": f"{index:064x}",
            "text": f"Document chunk {index}",
            "metadata": {
                "source_file": "policy.txt",
                "chunk_index": index,
            },
        }
        for index in range(3)
    ]

    dependencies = {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(chunks=chunks),
        "embedding_service": FakeEmbeddingService(),
        "qdrant_service": FakeQdrantService(),
    }

    service = RAGIngestionService(**dependencies)

    result = service.ingest_file("policy.txt")

    assert result["chunks_created"] == 3
    assert result["points_upserted"] == 3

def test_ingest_file_rejects_empty_document_units():
    dependencies = {
        "document_loader": FakeDocumentLoader(units=[]),
        "chunker": FakeChunker(),
        "embedding_service": FakeEmbeddingService(),
        "qdrant_service": FakeQdrantService(),
    }

    service = RAGIngestionService(**dependencies)

    with pytest.raises(RAGIngestionError, match="no readable content"):
        service.ingest_file("empty.txt")

def test_ingest_file_rejects_empty_chunks():
    dependencies = {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(chunks=[]),
        "embedding_service": FakeEmbeddingService(),
        "qdrant_service": FakeQdrantService(),
    }

    service = RAGIngestionService(**dependencies)

    with pytest.raises(RAGIngestionError, match="No searchable chunks"):
        service.ingest_file("policy.txt")

def test_ingest_file_rejects_embedding_count_mismatch():
    dependencies = {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(),
        "embedding_service": FakeEmbeddingService(embeddings=[]),
        "qdrant_service": FakeQdrantService(),
    }

    service = RAGIngestionService(**dependencies)

    with pytest.raises(RAGIngestionError, match="Embedding count"):
        service.ingest_file("policy.txt")

def test_ingest_file_rejects_invalid_vector_dimension():
    dependencies = {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(),
        "embedding_service": FakeEmbeddingService(
            embeddings=[[0.1] * 128]
        ),
        "qdrant_service": FakeQdrantService(vector_size=384),
    }

    service = RAGIngestionService(**dependencies)

    with pytest.raises(RAGIngestionError, match="dimension"):
        service.ingest_file("policy.txt")

def test_ingest_file_rejects_invalid_chunk_id():
    chunks = [
        {
            "chunk_id": "invalid-id",
            "text": "Sample document",
            "metadata": {"source_file": "policy.txt"},
        }
    ]

    dependencies = {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(chunks=chunks),
        "embedding_service": FakeEmbeddingService(),
        "qdrant_service": FakeQdrantService(),
    }

    service = RAGIngestionService(**dependencies)

    with pytest.raises(RAGIngestionError):
        service.ingest_file("policy.txt")

def test_ingest_file_rejects_non_json_metadata():
    chunks = [
        {
            "chunk_id": "a" * 64,
            "text": "Sample document",
            "metadata": {
                "source_file": "policy.txt",
                "invalid_value": object(),
            },
        }
    ]

    dependencies = {
        "document_loader": FakeDocumentLoader(),
        "chunker": FakeChunker(chunks=chunks),
        "embedding_service": FakeEmbeddingService(),
        "qdrant_service": FakeQdrantService(),
    }

    service = RAGIngestionService(**dependencies)

    with pytest.raises(RAGIngestionError, match="JSON-compatible"):
        service.ingest_file("policy.txt")

def test_ingest_file_wraps_loader_errors():
    dependencies = {
        "document_loader": FakeDocumentLoader(
            error=RuntimeError("Loader failure")
        ),
        "chunker": FakeChunker(),
        "embedding_service": FakeEmbeddingService(),
        "qdrant_service": FakeQdrantService(),
    }

    service = RAGIngestionService(**dependencies)

    with pytest.raises(RAGIngestionError, match="Unable to ingest"):
        service.ingest_file("policy.txt")

def test_ingest_file_does_not_upsert_when_validation_fails(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_dependencies["embedding_service"].embeddings = []

    with pytest.raises(RAGIngestionError):
        ingestion_service.ingest_file("policy.txt")

    ingestion_dependencies["qdrant_service"].client.upsert.assert_not_called()

def test_close_closes_qdrant_connection(
    ingestion_service,
    ingestion_dependencies,
):
    ingestion_service.close()

    assert ingestion_dependencies["qdrant_service"].close_calls == 1