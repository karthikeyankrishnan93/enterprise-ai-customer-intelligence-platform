"""Unit tests for advanced RAG retrieval."""

import json
from unittest.mock import MagicMock

import pytest

from rovika.rag.advanced_retrieval import (
    AdvancedRAGRetrievalService,
    AdvancedRetrievalError,
)


class FakeLLMClient:
    """Mock LLM client without external API calls."""

    async def generate(self, system_prompt, user_prompt, **kwargs):
        if "rewritten_query" in user_prompt:
            return json.dumps(
                {"rewritten_query": "customer onboarding policy"}
            )

        return json.dumps(
            {
                "hypothetical_document": (
                    "The customer onboarding process requires "
                    "identity verification and account approval."
                )
            }
        )


class FakeReranker:
    """Mock Cross-Encoder without downloading a model."""

    def predict(self, pairs):
        return [0.95, 0.60, 0.80][:len(pairs)]


class FakeRetrievalService:
    """Mock existing hybrid retrieval service."""

    def __init__(self):
        self.calls = []

    def search(self, query, limit, source_file=None, score_threshold=None):
        self.calls.append(query)

        return {
            "query": query,
            "retrieval_mode": "hybrid",
            "results": [
                {
                    "chunk_id": "chunk-1",
                    "text": "Customer onboarding policy details.",
                    "metadata": {"source_file": "onboarding.pdf"},
                    "score": 0.90,
                },
                {
                    "chunk_id": "chunk-2",
                    "text": "Identity verification requirements.",
                    "metadata": {"source_file": "identity.pdf"},
                    "score": 0.80,
                },
            ],
        }


@pytest.fixture
def retrieval_service():
    return FakeRetrievalService()


@pytest.fixture
def advanced_service(retrieval_service):
    return AdvancedRAGRetrievalService(
        retrieval_service=retrieval_service,
        llm_client=FakeLLMClient(),
        reranker=FakeReranker(),
        candidate_limit=10,
    )


@pytest.mark.asyncio
async def test_query_rewriting(advanced_service):
    result = await advanced_service.rewrite_query(
        "How do we onboard a customer?"
    )

    assert result == "customer onboarding policy"


@pytest.mark.asyncio
async def test_hyde_generation(advanced_service):
    result = await advanced_service.generate_hypothetical_document(
        "What is customer onboarding?"
    )

    assert "identity verification" in result


@pytest.mark.asyncio
async def test_query_rewriting_fallback():
    llm = MagicMock()
    llm.generate.side_effect = RuntimeError("API unavailable")

    service = AdvancedRAGRetrievalService(
        retrieval_service=FakeRetrievalService(),
        llm_client=llm,
        reranker=FakeReranker(),
    )

    result = await service.rewrite_query("Original question")

    assert result == "Original question"


def test_cross_encoder_reranking(advanced_service):
    documents = [
        {"chunk_id": "a", "text": "Document A"},
        {"chunk_id": "b", "text": "Document B"},
        {"chunk_id": "c", "text": "Document C"},
    ]

    result = advanced_service.rerank_results(
        query="customer policy",
        documents=documents,
        limit=2,
    )

    assert len(result) == 2
    assert result[0]["chunk_id"] == "a"
    assert result[0]["rerank_score"] == 0.95
    assert result[1]["chunk_id"] == "c"


@pytest.mark.asyncio
async def test_advanced_search_returns_reranked_results(
    advanced_service,
    retrieval_service,
):
    result = await advanced_service.search(
        query="How do we onboard a customer?",
        limit=2,
    )

    assert result["query"] == "How do we onboard a customer?"
    assert result["rewritten_query"] == "customer onboarding policy"
    assert result["retrieval_mode"] == (
        "advanced_hybrid_hyde_reranked"
    )
    assert result["result_count"] == 2
    assert result["candidate_count"] == 2
    assert len(retrieval_service.calls) == 2
    assert result["results"][0]["rerank_score"] >= (
        result["results"][1]["rerank_score"]
    )


@pytest.mark.asyncio
async def test_advanced_search_rejects_empty_query(advanced_service):
    with pytest.raises(Exception):
        await advanced_service.search("   ")


@pytest.mark.asyncio
async def test_advanced_search_rejects_invalid_limit(advanced_service):
    with pytest.raises(Exception):
        await advanced_service.search("customer policy", limit=0)


def test_reranker_failure_raises_error():
    broken_reranker = MagicMock()
    broken_reranker.predict.side_effect = RuntimeError(
        "Reranker unavailable"
    )

    service = AdvancedRAGRetrievalService(
        retrieval_service=FakeRetrievalService(),
        llm_client=FakeLLMClient(),
        reranker=broken_reranker,
    )

    with pytest.raises(AdvancedRetrievalError):
        service.rerank_results(
            query="customer policy",
            documents=[{"text": "Some policy"}],
            limit=1,
        )