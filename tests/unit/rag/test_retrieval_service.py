"""Unit tests for hybrid RAG retrieval service."""

import pytest

from rovika.rag.retrieval_service import (
    RAGRetrievalError,
    RAGRetrievalService,
)


class FakeEmbeddingService:
    """Mock embedding service."""

    expected_dimension = 384

    def __init__(self):
        self.received_text = None

    def embed_text(self, text):
        self.received_text = text
        return [0.1] * self.expected_dimension


class FakeQdrantService:
    """Mock Qdrant semantic search service."""

    vector_size = 384
    collection_name = "test_collection"

    def __init__(self, results=None):
        self.results = results or []
        self.received_arguments = {}

    def search(
        self,
        query_vector,
        limit=5,
        source_file=None,
        score_threshold=None,
    ):
        self.received_arguments = {
            "query_vector": query_vector,
            "limit": limit,
            "source_file": source_file,
            "score_threshold": score_threshold,
        }
        return self.results


class FakeBM25Service:
    """Mock BM25 lexical search service."""

    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.received_arguments = {}

    def search(self, query, limit=5, source_file=None):
        self.received_arguments = {
            "query": query,
            "limit": limit,
            "source_file": source_file,
        }

        if self.error:
            raise self.error

        return self.results


@pytest.fixture
def semantic_results():
    return [
        {
            "point_id": "point-001",
            "chunk_id": "chunk-001",
            "text": "Employee leave policy details.",
            "metadata": {
                "source_file": "leave_policy.pdf",
                "page_number": 1,
            },
            "score": 0.92,
        },
        {
            "point_id": "point-002",
            "chunk_id": "chunk-002",
            "text": "Annual leave eligibility.",
            "metadata": {
                "source_file": "leave_policy.pdf",
                "page_number": 2,
            },
            "score": 0.85,
        },
    ]


@pytest.fixture
def bm25_results():
    return [
        {
            "point_id": "point-001",
            "chunk_id": "chunk-001",
            "text": "Employee leave policy details.",
            "metadata": {
                "source_file": "leave_policy.pdf",
                "page_number": 1,
            },
            "bm25_score": 8.5,
        },
        {
            "point_id": "point-003",
            "chunk_id": "chunk-003",
            "text": "Leave application procedure.",
            "metadata": {
                "source_file": "leave_policy.pdf",
                "page_number": 3,
            },
            "bm25_score": 7.2,
        },
    ]


@pytest.fixture
def retrieval_service(semantic_results, bm25_results):
    embedding_service = FakeEmbeddingService()
    qdrant_service = FakeQdrantService(semantic_results)
    bm25_service = FakeBM25Service(bm25_results)

    service = RAGRetrievalService(
        embedding_service=embedding_service,
        qdrant_service=qdrant_service,
        bm25_service=bm25_service,
    )

    return service, embedding_service, qdrant_service, bm25_service


def test_search_returns_hybrid_results(retrieval_service):
    service, _, _, _ = retrieval_service

    response = service.search("employee leave policy")

    assert response["query"] == "employee leave policy"
    assert response["retrieval_mode"] == "hybrid"
    assert response["result_count"] == 3
    assert len(response["results"]) == 3


def test_search_trims_query(retrieval_service):
    service, embedding, _, bm25 = retrieval_service

    response = service.search("  employee leave policy  ")

    assert response["query"] == "employee leave policy"
    assert embedding.received_text == "employee leave policy"
    assert bm25.received_arguments["query"] == "employee leave policy"


def test_search_passes_arguments_to_qdrant(retrieval_service):
    service, _, qdrant, _ = retrieval_service

    service.search(
        query="leave policy",
        limit=3,
        source_file="leave_policy.pdf",
        score_threshold=0.7,
    )

    assert qdrant.received_arguments["limit"] == 3
    assert (
        qdrant.received_arguments["source_file"]
        == "leave_policy.pdf"
    )
    assert qdrant.received_arguments["score_threshold"] == 0.7


def test_search_passes_arguments_to_bm25(retrieval_service):
    service, _, _, bm25 = retrieval_service

    service.search(
        query="leave policy",
        limit=3,
        source_file="leave_policy.pdf",
    )

    assert bm25.received_arguments["query"] == "leave policy"
    assert bm25.received_arguments["limit"] == 3
    assert (
        bm25.received_arguments["source_file"]
        == "leave_policy.pdf"
    )


def test_hybrid_search_deduplicates_same_chunk(retrieval_service):
    service, _, _, _ = retrieval_service

    response = service.search("leave policy")

    chunk_ids = [
        item["chunk_id"]
        for item in response["results"]
    ]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert "chunk-001" in chunk_ids


def test_rrf_combines_both_retrieval_methods(retrieval_service):
    service, _, _, _ = retrieval_service

    response = service.search("leave policy")

    shared_chunk = next(
        item
        for item in response["results"]
        if item["chunk_id"] == "chunk-001"
    )

    assert "semantic" in shared_chunk["retrieval_methods"]
    assert "bm25" in shared_chunk["retrieval_methods"]
    assert shared_chunk["rrf_score"] > 0
    assert shared_chunk["semantic_score"] == 0.92
    assert shared_chunk["bm25_score"] == 8.5


def test_search_respects_result_limit(retrieval_service):
    service, _, _, _ = retrieval_service

    response = service.search("leave policy", limit=2)

    assert len(response["results"]) == 2
    assert response["result_count"] == 2


def test_search_uses_semantic_fallback_when_bm25_fails(
    semantic_results,
):
    embedding = FakeEmbeddingService()
    qdrant = FakeQdrantService(semantic_results)
    bm25 = FakeBM25Service(
        error=RuntimeError("BM25 index unavailable")
    )

    service = RAGRetrievalService(
        embedding_service=embedding,
        qdrant_service=qdrant,
        bm25_service=bm25,
    )

    response = service.search("leave policy")

    assert response["retrieval_mode"] == "semantic_fallback"
    assert response["result_count"] == 2
    assert response["results"][0]["score"] == 0.92


def test_search_handles_empty_bm25_results(semantic_results):
    service = RAGRetrievalService(
        embedding_service=FakeEmbeddingService(),
        qdrant_service=FakeQdrantService(semantic_results),
        bm25_service=FakeBM25Service([]),
    )

    response = service.search("leave policy")

    assert response["retrieval_mode"] == "semantic_fallback"
    assert response["result_count"] == 2


def test_search_handles_empty_semantic_and_bm25_results():
    service = RAGRetrievalService(
        embedding_service=FakeEmbeddingService(),
        qdrant_service=FakeQdrantService([]),
        bm25_service=FakeBM25Service([]),
    )

    response = service.search("unknown policy")

    assert response["result_count"] == 0
    assert response["results"] == []
    assert response["retrieval_mode"] == "semantic_fallback"


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_search_rejects_invalid_query(retrieval_service, query):
    service, _, _, _ = retrieval_service

    with pytest.raises(RAGRetrievalError):
        service.search(query)


@pytest.mark.parametrize(
    "limit",
    [
        0,
        -1,
        1.5,
        True,
        "5",
    ],
)
def test_search_rejects_invalid_limit(retrieval_service, limit):
    service, _, _, _ = retrieval_service

    with pytest.raises(RAGRetrievalError):
        service.search("leave policy", limit=limit)


@pytest.mark.parametrize(
    "source_file",
    [
        "",
        "   ",
        123,
    ],
)
def test_search_rejects_invalid_source_file(
    retrieval_service,
    source_file,
):
    service, _, _, _ = retrieval_service

    with pytest.raises(RAGRetrievalError):
        service.search(
            "leave policy",
            source_file=source_file,
        )


def test_constructor_rejects_invalid_rrf_constant():
    with pytest.raises(ValueError):
        RAGRetrievalService(
            embedding_service=FakeEmbeddingService(),
            qdrant_service=FakeQdrantService(),
            bm25_service=FakeBM25Service(),
            rrf_k=0,
        )


def test_constructor_rejects_dimension_mismatch():
    class WrongDimensionEmbedding:
        expected_dimension = 128

    with pytest.raises(ValueError):
        RAGRetrievalService(
            embedding_service=WrongDimensionEmbedding(),
            qdrant_service=FakeQdrantService(),
            bm25_service=FakeBM25Service(),
        )


def test_search_wraps_embedding_errors():
    class BrokenEmbedding:
        expected_dimension = 384

        def embed_text(self, text):
            raise RuntimeError("Embedding service unavailable")

    service = RAGRetrievalService(
        embedding_service=BrokenEmbedding(),
        qdrant_service=FakeQdrantService(),
        bm25_service=FakeBM25Service(),
    )

    with pytest.raises(RAGRetrievalError):
        service.search("leave policy")


def test_search_rejects_invalid_qdrant_response():
    service = RAGRetrievalService(
        embedding_service=FakeEmbeddingService(),
        qdrant_service=FakeQdrantService("invalid response"),
        bm25_service=FakeBM25Service(),
    )

    with pytest.raises(RAGRetrievalError):
        service.search("leave policy")