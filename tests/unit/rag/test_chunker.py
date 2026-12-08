"""Unit tests for the RAG chunking engine."""

import pytest
from rovika.rag.chunker import RAGChunker, RAGChunkerError

@pytest.fixture
def chunker():
    return RAGChunker(chunk_size=50, chunk_overlap=10)

@pytest.fixture
def sample_units():
    return [
        {
            "text": " ".join(
                f"word{i}" for i in range(120)
            ),
            "metadata": {
                "source_file": "policy.pdf",
                "file_extension": ".pdf",
                "page_number": 2,
                "section": None,
                "row_number": None,
                "character_count": 1000,
            },
        }
    ]

def test_chunker_creates_multiple_chunks(chunker, sample_units):
    chunks = chunker.chunk_documents(sample_units)

    assert len(chunks) > 1

def test_chunk_size_is_respected(chunker, sample_units):
    chunks = chunker.chunk_documents(sample_units)

    for chunk in chunks:
        assert chunk["metadata"]["token_count"] <= 50

def test_chunk_overlap_is_preserved(chunker, sample_units):
    chunks = chunker.chunk_documents(sample_units)

    assert len(chunks) >= 2

    first_metadata = chunks[0]["metadata"]
    second_metadata = chunks[1]["metadata"]

    actual_overlap = (
        first_metadata["end_token"]
        - second_metadata["start_token"]
    )

    assert actual_overlap == 10

def test_original_metadata_is_preserved(chunker, sample_units):
    chunks = chunker.chunk_documents(sample_units)

    for chunk in chunks:
        metadata = chunk["metadata"]

        assert metadata["source_file"] == "policy.pdf"
        assert metadata["file_extension"] == ".pdf"
        assert metadata["page_number"] == 2

def test_chunk_metadata_contains_tracking_fields(
    chunker,
    sample_units,
):
    chunks = chunker.chunk_documents(sample_units)

    for index, chunk in enumerate(chunks):
        metadata = chunk["metadata"]

        assert metadata["chunk_index"] == index
        assert metadata["chunk_count"] == len(chunks)
        assert metadata["chunking_strategy"] == "token_overlap"
        assert metadata["tokenizer"] == "cl100k_base"

def test_chunk_ids_are_unique(chunker, sample_units):
    chunks = chunker.chunk_documents(sample_units)

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))

def test_chunk_ids_are_deterministic(chunker, sample_units):
    first_result = chunker.chunk_documents(sample_units)
    second_result = chunker.chunk_documents(sample_units)

    first_ids = [item["chunk_id"] for item in first_result]
    second_ids = [item["chunk_id"] for item in second_result]

    assert first_ids == second_ids

def test_multiple_document_units_are_processed_independently(chunker):
    units = [
        {
            "text": "First document content.",
            "metadata": {"source_file": "first.txt"},
        },
        {
            "text": "Second document content.",
            "metadata": {"source_file": "second.txt"},
        },
    ]

    chunks = chunker.chunk_documents(units)

    sources = {
        chunk["metadata"]["source_file"]
        for chunk in chunks
    }

    assert sources == {"first.txt", "second.txt"}

def test_empty_document_units_are_skipped(chunker):
    units = [
        {
            "text": "   ",
            "metadata": {"source_file": "empty.txt"},
        }
    ]

    assert chunker.chunk_documents(units) == []

def test_empty_input_returns_empty_list(chunker):
    assert chunker.chunk_documents([]) == []

def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        RAGChunker(chunk_size=0)

def test_invalid_chunk_overlap():
    with pytest.raises(ValueError):
        RAGChunker(chunk_size=50, chunk_overlap=50)

def test_negative_chunk_overlap():
    with pytest.raises(ValueError):
        RAGChunker(chunk_size=50, chunk_overlap=-1)

def test_boolean_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        RAGChunker(chunk_size=True)

def test_non_list_input_is_rejected(chunker):
    with pytest.raises(RAGChunkerError):
        chunker.chunk_documents("invalid")

def test_invalid_document_unit_is_rejected(chunker):
    with pytest.raises(RAGChunkerError):
        chunker.chunk_documents(["invalid"])

def test_missing_text_is_rejected(chunker):
    units = [{"metadata": {"source_file": "test.txt"}}]

    with pytest.raises(RAGChunkerError):
        chunker.chunk_documents(units)

def test_missing_metadata_is_rejected(chunker):
    units = [{"text": "Some content"}]

    with pytest.raises(RAGChunkerError):
        chunker.chunk_documents(units)

def test_original_metadata_is_not_modified(chunker, sample_units):
    original_metadata = sample_units[0]["metadata"].copy()

    chunker.chunk_documents(sample_units)

    assert sample_units[0]["metadata"] == original_metadata