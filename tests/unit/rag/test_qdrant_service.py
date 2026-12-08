"""Unit tests for the Rovika Qdrant vector database service."""

from unittest.mock import MagicMock
import pytest
from qdrant_client import models
from rovika.rag.qdrant_service import QdrantService

@pytest.fixture
def qdrant_service():
    """Create a Qdrant service with a mocked client."""

    service = QdrantService()
    service.client.close = MagicMock()
    service.client.query_points = MagicMock()

    return service

@pytest.fixture
def valid_vector():
    """Return a valid 384-dimensional query vector."""

    return [0.1] * 384

@pytest.fixture
def sample_point():
    """Create a valid Qdrant search result."""

    return models.ScoredPoint(
        id="123e4567-e89b-12d3-a456-426614174000",
        version=1,
        score=0.95,
        payload={
            "chunk_id": "a" * 64,
            "text": "Rovika employee leave policy.",
            "metadata": {
                "source_file": "hr_policy.txt",
                "page_number": 2,
            },
        },
    )

def test_search_returns_matching_chunks(
    qdrant_service,
    valid_vector,
    sample_point,
):
    """Search should return matching document chunks."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[sample_point]
    )

    results = qdrant_service.search(valid_vector)

    assert len(results) == 1
    assert results[0]["text"] == "Rovika employee leave policy."
    assert results[0]["chunk_id"] == "a" * 64
    assert results[0]["score"] == 0.95
    assert results[0]["metadata"]["source_file"] == "hr_policy.txt"

def test_search_uses_configured_collection(
    qdrant_service,
    valid_vector,
):
    """Search should use the configured collection name."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    qdrant_service.search(valid_vector)

    kwargs = qdrant_service.client.query_points.call_args.kwargs

    assert kwargs["collection_name"] == qdrant_service.collection_name

def test_search_uses_requested_limit(
    qdrant_service,
    valid_vector,
):
    """Search should pass the requested result limit."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    qdrant_service.search(valid_vector, limit=3)

    kwargs = qdrant_service.client.query_points.call_args.kwargs

    assert kwargs["limit"] == 3

def test_search_requests_payload(
    qdrant_service,
    valid_vector,
):
    """Search should request document payloads."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    qdrant_service.search(valid_vector)

    kwargs = qdrant_service.client.query_points.call_args.kwargs

    assert kwargs["with_payload"] is True

def test_search_applies_source_file_filter(
    qdrant_service,
    valid_vector,
):
    """Search should filter by source filename when provided."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    qdrant_service.search(
        valid_vector,
        source_file="hr_policy.txt",
    )

    kwargs = qdrant_service.client.query_points.call_args.kwargs
    query_filter = kwargs["query_filter"]

    assert query_filter is not None
    assert len(query_filter.must) == 1
    assert query_filter.must[0].key == "metadata.source_file"
    assert (
        query_filter.must[0].match.value
        == "hr_policy.txt"
    )

def test_search_without_source_filter(
    qdrant_service,
    valid_vector,
):
    """Search should not apply a source filter by default."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    qdrant_service.search(valid_vector)

    kwargs = qdrant_service.client.query_points.call_args.kwargs

    assert kwargs["query_filter"] is None

def test_search_applies_score_threshold(
    qdrant_service,
    valid_vector,
):
    """Search should pass the configured score threshold."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    qdrant_service.search(
        valid_vector,
        score_threshold=0.7,
    )

    kwargs = qdrant_service.client.query_points.call_args.kwargs

    assert kwargs["score_threshold"] == 0.7

def test_search_without_score_threshold(
    qdrant_service,
    valid_vector,
):
    """Search should allow an unspecified score threshold."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    qdrant_service.search(valid_vector)

    kwargs = qdrant_service.client.query_points.call_args.kwargs

    assert kwargs["score_threshold"] is None

@pytest.mark.parametrize(
    "invalid_vector",
    [
        None,
        "",
        "invalid",
        123,
        [],
    ],
)
def test_search_rejects_invalid_query_vector(
    qdrant_service,
    invalid_vector,
):
    """Search should reject invalid query vector inputs."""

    with pytest.raises(ValueError):
        qdrant_service.search(invalid_vector)

def test_search_rejects_incorrect_vector_dimension(
    qdrant_service,
):
    """Search should reject vectors with the wrong dimension."""

    with pytest.raises(ValueError, match="dimension mismatch"):
        qdrant_service.search([0.1] * 128)

@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_search_rejects_non_finite_vector_values(
    qdrant_service,
    valid_vector,
    invalid_value,
):
    """Search should reject NaN and infinite vector values."""

    vector = valid_vector.copy()
    vector[0] = invalid_value

    with pytest.raises(ValueError, match="finite"):
        qdrant_service.search(vector)

def test_search_rejects_boolean_vector_values(
    qdrant_service,
    valid_vector,
):
    """Boolean values should not be accepted as vector numbers."""

    vector = valid_vector.copy()
    vector[0] = True

    with pytest.raises(ValueError, match="numeric"):
        qdrant_service.search(vector)

@pytest.mark.parametrize(
    "invalid_limit",
    [
        0,
        -1,
        True,
        1.5,
        "5",
        None,
    ],
)
def test_search_rejects_invalid_limit(
    qdrant_service,
    valid_vector,
    invalid_limit,
):
    """Search should reject invalid result limits."""

    with pytest.raises(ValueError, match="limit"):
        qdrant_service.search(
            valid_vector,
            limit=invalid_limit,
        )

@pytest.mark.parametrize(
    "invalid_source",
    [
        "",
        " ",
        123,
        True,
    ],
)
def test_search_rejects_invalid_source_filter(
    qdrant_service,
    valid_vector,
    invalid_source,
):
    """Search should reject invalid source filename filters."""

    with pytest.raises(ValueError, match="Source filename"):
        qdrant_service.search(
            valid_vector,
            source_file=invalid_source,
        )

@pytest.mark.parametrize(
    "invalid_threshold",
    [
        True,
        "0.5",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_search_rejects_invalid_score_threshold(
    qdrant_service,
    valid_vector,
    invalid_threshold,
):
    """Search should reject invalid score thresholds."""

    with pytest.raises(ValueError, match="Score threshold"):
        qdrant_service.search(
            valid_vector,
            score_threshold=invalid_threshold,
        )

def test_search_skips_invalid_payload(
    qdrant_service,
    valid_vector,
):
    """Search should skip points with missing or invalid payload data."""

    invalid_point = models.ScoredPoint(
        id="123e4567-e89b-12d3-a456-426614174000",
        version=1,
        score=0.8,
        payload={
            "text": 123,
            "metadata": {},
        },
    )

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[invalid_point]
    )

    results = qdrant_service.search(valid_vector)

    assert results == []

def test_search_skips_missing_metadata(
    qdrant_service,
    valid_vector,
):
    """Search should skip points without dictionary metadata."""

    invalid_point = models.ScoredPoint(
        id="123e4567-e89b-12d3-a456-426614174000",
        version=1,
        score=0.8,
        payload={
            "text": "Sample document",
            "metadata": None,
        },
    )

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[invalid_point]
    )

    results = qdrant_service.search(valid_vector)

    assert results == []

def test_search_returns_empty_list_when_no_matches(
    qdrant_service,
    valid_vector,
):
    """Search should return an empty list when no chunks match."""

    qdrant_service.client.query_points.return_value = MagicMock(
        points=[]
    )

    results = qdrant_service.search(valid_vector)

    assert results == []

def test_search_propagates_qdrant_errors(
    qdrant_service,
    valid_vector,
):
    """Search should propagate Qdrant connection or query errors."""

    qdrant_service.client.query_points.side_effect = RuntimeError(
        "Qdrant connection failed"
    )

    with pytest.raises(RuntimeError, match="Qdrant connection failed"):
        qdrant_service.search(valid_vector)

def test_close_closes_qdrant_client(qdrant_service):
    """Close should release the Qdrant client connection."""

    qdrant_service.close()

    qdrant_service.client.close.assert_called_once()