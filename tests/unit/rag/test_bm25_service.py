"""Unit tests for BM25 lexical indexing and retrieval."""

from types import SimpleNamespace
import pytest
from rovika.rag.bm25_service import (
    BM25IndexError,
    BM25IndexService,
    SCROLL_BATCH_SIZE,
)

# MOCK OBJECTS

def make_point(
    point_id,
    text,
    source_file="leave_policy.pdf",
    chunk_id=None,
    metadata=None,
):
    """Create a mock Qdrant point."""

    payload = {
        "text": text,
        "metadata": (
            metadata
            if metadata is not None
            else {
                "source_file": source_file,
                "page_number": 1,
            }
        ),
        "chunk_id": chunk_id or f"chunk-{point_id}",
    }

    return SimpleNamespace(
        id=point_id,
        payload=payload,
    )

class FakeQdrantClient:
    """Mock Qdrant client supporting paginated scroll."""

    def __init__(self, pages=None, error=None):
        self.pages = pages or []
        self.error = error
        self.calls = []

    def scroll(
        self,
        collection_name,
        limit,
        offset,
        with_payload,
        with_vectors,
    ):
        self.calls.append(
            {
                "collection_name": collection_name,
                "limit": limit,
                "offset": offset,
                "with_payload": with_payload,
                "with_vectors": with_vectors,
            }
        )

        if self.error:
            raise self.error

        page_index = 0 if offset is None else offset

        if page_index >= len(self.pages):
            return [], None

        points = self.pages[page_index]

        next_offset = (
            page_index + 1
            if page_index + 1 < len(self.pages)
            else None
        )

        return points, next_offset

class FakeQdrantService:
    """Mock Qdrant service."""

    collection_name = "test_collection"

    def __init__(self, pages=None, error=None):
        self.client = FakeQdrantClient(
            pages=pages,
            error=error,
        )

# FIXTURES

@pytest.fixture
def sample_points():
    return [
        make_point(
            "1",
            "Employees receive annual leave according to company policy.",
            chunk_id="leave-001",
        ),
        make_point(
            "2",
            "Sick leave requires approval from the reporting manager.",
            chunk_id="leave-002",
        ),
        make_point(
            "3",
            "Customer complaints must be recorded and resolved.",
            source_file="complaint_policy.pdf",
            chunk_id="complaint-001",
        ),
    ]

@pytest.fixture
def qdrant_service(sample_points):
    return FakeQdrantService(
        pages=[sample_points]
    )

@pytest.fixture
def bm25_service(qdrant_service):
    return BM25IndexService(
        qdrant_service=qdrant_service,
        refresh_seconds=300,
    )

# TOKENIZATION TESTS

def test_tokenize_converts_text_to_lowercase():
    tokens = BM25IndexService.tokenize(
        "Employee LEAVE Policy 2026!"
    )

    assert tokens == [
        "employee",
        "leave",
        "policy",
        "2026",
    ]

def test_tokenize_removes_punctuation():
    tokens = BM25IndexService.tokenize(
        "Leave-policy, attendance!"
    )

    assert tokens == [
        "leave",
        "policy",
        "attendance",
    ]

@pytest.mark.parametrize(
    "value",
    [
        None,
        123,
        [],
        {},
    ],
)
def test_tokenize_returns_empty_list_for_invalid_input(value):
    assert BM25IndexService.tokenize(value) == []

# CONSTRUCTOR TESTS

def test_constructor_accepts_valid_refresh_interval(
    qdrant_service,
):
    service = BM25IndexService(
        qdrant_service,
        refresh_seconds=120,
    )

    assert service.refresh_seconds == 120

@pytest.mark.parametrize(
    "refresh_seconds",
    [
        0,
        -1,
        1.5,
        True,
        "300",
    ],
)
def test_constructor_rejects_invalid_refresh_interval(
    qdrant_service,
    refresh_seconds,
):
    with pytest.raises(ValueError):
        BM25IndexService(
            qdrant_service,
            refresh_seconds=refresh_seconds,
        )

# INDEX REFRESH TESTS

def test_refresh_builds_index_from_qdrant(qdrant_service):
    service = BM25IndexService(qdrant_service)

    count = service.refresh()

    assert count == 3
    assert len(service._documents) == 3
    assert service._index is not None
    assert service._last_refresh > 0

def test_refresh_uses_correct_qdrant_collection(qdrant_service):
    service = BM25IndexService(qdrant_service)

    service.refresh()

    call = qdrant_service.client.calls[0]

    assert call["collection_name"] == "test_collection"
    assert call["limit"] == SCROLL_BATCH_SIZE
    assert call["with_payload"] is True
    assert call["with_vectors"] is False

def test_refresh_supports_pagination():
    first_page = [
        make_point(
            "1",
            "Annual employee leave policy.",
        )
    ]

    second_page = [
        make_point(
            "2",
            "Employee sick leave procedure.",
        )
    ]

    qdrant = FakeQdrantService(
        pages=[
            first_page,
            second_page,
        ]
    )

    service = BM25IndexService(qdrant)

    count = service.refresh()

    assert count == 2
    assert len(qdrant.client.calls) == 2
    assert qdrant.client.calls[1]["offset"] == 1

def test_refresh_removes_duplicate_chunk_ids():
    points = [
        make_point(
            "1",
            "Employee annual leave policy.",
            chunk_id="same-chunk",
        ),
        make_point(
            "2",
            "Different text for duplicate chunk.",
            chunk_id="same-chunk",
        ),
    ]

    service = BM25IndexService(
        FakeQdrantService(
            pages=[points]
        )
    )

    count = service.refresh()

    assert count == 1

def test_refresh_skips_invalid_payloads():
    points = [
        make_point(
            "1",
            "Valid employee leave policy.",
        ),
        SimpleNamespace(
            id="2",
            payload={
                "text": "",
                "metadata": {
                    "source_file": "invalid.pdf"
                },
            },
        ),
        SimpleNamespace(
            id="3",
            payload={
                "text": "Missing metadata document",
                "metadata": None,
            },
        ),
        SimpleNamespace(
            id="4",
            payload={
                "text": 123,
                "metadata": {
                    "source_file": "invalid.pdf"
                },
            },
        ),
        SimpleNamespace(
            id="5",
            payload=None,
        ),
    ]

    service = BM25IndexService(
        FakeQdrantService(
            pages=[points]
        )
    )

    count = service.refresh()

    assert count == 1

def test_refresh_handles_empty_collection():
    service = BM25IndexService(
        FakeQdrantService(
            pages=[[]]
        )
    )

    count = service.refresh()

    assert count == 0
    assert service._index is None
    assert service._documents == []

def test_refresh_raises_error_without_qdrant_client():
    qdrant = SimpleNamespace(
        collection_name="test_collection",
        client=None,
    )

    service = BM25IndexService(qdrant)

    with pytest.raises(BM25IndexError):
        service.refresh()

def test_refresh_wraps_qdrant_scroll_errors():
    qdrant = FakeQdrantService(
        error=RuntimeError(
            "Qdrant connection failed"
        )
    )

    service = BM25IndexService(qdrant)

    with pytest.raises(BM25IndexError):
        service.refresh()

# BM25 SEARCH TESTS

def test_search_returns_relevant_documents(bm25_service):
    results = bm25_service.search(
        query="annual employee leave",
        limit=5,
    )

    assert len(results) > 0
    assert results[0]["chunk_id"] == "leave-001"
    assert "annual leave" in results[0]["text"].lower()
    assert results[0]["bm25_score"] > 0

def test_search_returns_expected_result_fields(bm25_service):
    results = bm25_service.search(
        "employee leave"
    )

    assert results

    result = results[0]

    assert "point_id" in result
    assert "chunk_id" in result
    assert "text" in result
    assert "metadata" in result
    assert "bm25_score" in result

def test_search_filters_by_source_file(bm25_service):
    results = bm25_service.search(
        query="complaints",
        source_file="complaint_policy.pdf",
    )

    assert results
    assert all(
        item["metadata"]["source_file"]
        == "complaint_policy.pdf"
        for item in results
    )

def test_search_respects_result_limit(bm25_service):
    results = bm25_service.search(
        query="employee leave policy",
        limit=1,
    )

    assert len(results) <= 1

def test_search_returns_empty_for_unmatched_query(
    bm25_service,
):
    results = bm25_service.search(
        query="quantum spacecraft technology",
    )

    assert results == []

def test_search_returns_empty_for_punctuation_only_query(
    bm25_service,
):
    results = bm25_service.search("!!! ###")

    assert results == []

# SEARCH INPUT VALIDATION

@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_search_rejects_invalid_query(
    bm25_service,
    query,
):
    with pytest.raises(BM25IndexError):
        bm25_service.search(query)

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
def test_search_rejects_invalid_limit(
    bm25_service,
    limit,
):
    with pytest.raises(BM25IndexError):
        bm25_service.search(
            "employee leave",
            limit=limit,
        )

@pytest.mark.parametrize(
    "source_file",
    [
        "",
        "   ",
        123,
    ],
)
def test_search_rejects_invalid_source_file(
    bm25_service,
    source_file,
):
    with pytest.raises(BM25IndexError):
        bm25_service.search(
            "employee leave",
            source_file=source_file,
        )

# AUTOMATIC REFRESH TESTS

def test_search_refreshes_index_on_first_search(
    bm25_service,
):
    assert bm25_service._last_refresh == 0.0

    results = bm25_service.search(
        "employee leave"
    )

    assert bm25_service._last_refresh > 0
    assert results


def test_search_does_not_refresh_before_expiry(
    bm25_service,
):
    bm25_service.refresh()

    initial_call_count = len(
        bm25_service.qdrant_service.client.calls
    )

    bm25_service.search(
        "employee leave"
    )

    assert (
        len(bm25_service.qdrant_service.client.calls)
        == initial_call_count
    )

def test_search_refreshes_after_expiry(
    bm25_service,
    monkeypatch,
):
    bm25_service.refresh()

    initial_call_count = len(
        bm25_service.qdrant_service.client.calls
    )

    monkeypatch.setattr(
        "rovika.rag.bm25_service.time.monotonic",
        lambda: bm25_service._last_refresh + 301,
    )

    bm25_service.search(
        "employee leave"
    )

    assert (
        len(bm25_service.qdrant_service.client.calls)
        > initial_call_count
    )

# ERROR HANDLING TESTS

def test_search_wraps_bm25_index_errors(
    monkeypatch,
    bm25_service,
):
    bm25_service.refresh()

    def raise_error(_tokens):
        raise RuntimeError(
            "BM25 scoring failed"
        )

    monkeypatch.setattr(
        bm25_service._index,
        "get_scores",
        raise_error,
    )

    with pytest.raises(BM25IndexError):
        bm25_service.search(
            "employee leave"
        )