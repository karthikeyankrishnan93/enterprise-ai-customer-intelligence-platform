"""Unit tests for the RAG embedding service."""

import numpy as np
import pytest
from rovika.rag.embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
)

class FakeEmbeddingModel:
    """Mock Sentence Transformer model for isolated unit tests."""

    def __init__(
        self,
        dimension=384,
        output=None,
        error=None,
    ):
        self.dimension = dimension
        self.output = output
        self.error = error
        self.last_texts = None
        self.last_kwargs = None

    def get_sentence_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        self.last_texts = texts
        self.last_kwargs = kwargs

        if self.error:
            raise self.error

        if self.output is not None:
            return self.output

        return np.ones(
            (len(texts), self.dimension),
            dtype=np.float32,
        )

@pytest.fixture
def fake_model():
    return FakeEmbeddingModel()

@pytest.fixture
def embedding_service(fake_model):
    return EmbeddingService(model=fake_model)

def test_service_uses_application_embedding_settings():
    service = EmbeddingService()

    assert service.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert service.expected_dimension == 384

def test_service_initializes_with_custom_configuration():
    model = FakeEmbeddingModel(dimension=128)

    service = EmbeddingService(
        model_name="test-model",
        expected_dimension=128,
        batch_size=16,
        device="cpu",
        model=model,
    )

    assert service.model_name == "test-model"
    assert service.expected_dimension == 128
    assert service.batch_size == 16
    assert service.device == "cpu"

def test_service_rejects_empty_model_name():
    with pytest.raises(ValueError):
        EmbeddingService(model_name=" ")

@pytest.mark.parametrize("dimension", [0, -1, True, 1.5])
def test_service_rejects_invalid_dimension(dimension):
    with pytest.raises(ValueError):
        EmbeddingService(expected_dimension=dimension)

@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_service_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        EmbeddingService(batch_size=batch_size)

def test_service_rejects_invalid_device():
    with pytest.raises(ValueError):
        EmbeddingService(device=" ")

def test_service_rejects_model_dimension_mismatch():
    model = FakeEmbeddingModel(dimension=128)

    with pytest.raises(EmbeddingServiceError, match="dimension mismatch"):
        EmbeddingService(
            expected_dimension=384,
            model=model,
        )

def test_service_rejects_invalid_model_dimension():
    model = FakeEmbeddingModel(dimension=0)

    with pytest.raises(EmbeddingServiceError):
        EmbeddingService(model=model)

def test_embed_texts_returns_expected_number_of_vectors(
    embedding_service,
):
    embeddings = embedding_service.embed_texts(
        ["First document", "Second document"]
    )

    assert len(embeddings) == 2

def test_embed_texts_returns_configured_dimension(
    embedding_service,
):
    embeddings = embedding_service.embed_texts(["Sample text"])

    assert len(embeddings[0]) == 384

def test_embed_texts_returns_finite_values(embedding_service):
    embeddings = embedding_service.embed_texts(["Sample text"])

    assert np.isfinite(np.asarray(embeddings)).all()

def test_embed_texts_uses_normalized_embeddings(
    embedding_service,
    fake_model,
):
    embedding_service.embed_texts(["Sample text"])

    assert fake_model.last_kwargs["normalize_embeddings"] is True

def test_embed_texts_uses_configured_batch_size(
    embedding_service,
    fake_model,
):
    embedding_service.embed_texts(["Sample text"])

    assert fake_model.last_kwargs["batch_size"] == 32

def test_embed_texts_strips_surrounding_whitespace(
    embedding_service,
    fake_model,
):
    embedding_service.embed_texts(["  Sample text  "])

    assert fake_model.last_texts == ["Sample text"]

def test_embed_text_returns_single_vector(embedding_service):
    embedding = embedding_service.embed_text("Sample text")

    assert isinstance(embedding, list)
    assert len(embedding) == 384

def test_empty_input_returns_empty_list(embedding_service):
    assert embedding_service.embed_texts([]) == []

@pytest.mark.parametrize("text", ["", "   ", None, 123])
def test_embed_texts_rejects_invalid_text(
    embedding_service,
    text,
):
    with pytest.raises(EmbeddingServiceError):
        embedding_service.embed_texts([text])

def test_embed_texts_rejects_non_list_input(embedding_service):
    with pytest.raises(EmbeddingServiceError):
        embedding_service.embed_texts("Sample text")

def test_embed_texts_rejects_non_finite_embeddings():
    model = FakeEmbeddingModel(
        output=np.full((1, 384), np.nan, dtype=np.float32)
    )
    service = EmbeddingService(model=model)

    with pytest.raises(EmbeddingServiceError, match="non-finite"):
        service.embed_texts(["Sample text"])

def test_embed_texts_rejects_incorrect_embedding_shape():
    model = FakeEmbeddingModel(
        output=np.ones((1, 128), dtype=np.float32)
    )
    service = EmbeddingService(model=model)

    with pytest.raises(EmbeddingServiceError, match="Invalid embedding shape"):
        service.embed_texts(["Sample text"])

def test_embed_texts_handles_model_encoding_error():
    model = FakeEmbeddingModel(
        error=RuntimeError("Mock model failure")
    )
    service = EmbeddingService(model=model)

    with pytest.raises(EmbeddingServiceError, match="Unable to generate"):
        service.embed_texts(["Sample text"])

def test_embed_texts_returns_python_float_values(embedding_service):
    embeddings = embedding_service.embed_texts(["Sample text"])

    assert all(
        isinstance(value, float)
        for value in embeddings[0]
    )