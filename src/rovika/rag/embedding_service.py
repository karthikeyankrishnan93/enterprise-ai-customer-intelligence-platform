"""Embedding generation service for the Rovika RAG knowledge base."""

import logging
from typing import Any
import numpy as np
from rovika.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 32

class EmbeddingServiceError(Exception):
    """Raised when embedding generation or validation fails."""

class EmbeddingService:
    """Generate validated, normalized text embeddings."""

    def __init__(
        self,
        model_name: str | None = None,
        expected_dimension: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        """Initialize the embedding service using application settings."""

        settings = get_settings()

        resolved_model_name = model_name or settings.embedding_model
        resolved_dimension = (
            expected_dimension
            if expected_dimension is not None
            else settings.embedding_dimension
        )

        if (
            not isinstance(resolved_model_name, str)
            or not resolved_model_name.strip()
        ):
            raise ValueError("Embedding model name must be a non-empty string.")

        if (
            isinstance(resolved_dimension, bool)
            or not isinstance(resolved_dimension, int)
            or resolved_dimension <= 0
        ):
            raise ValueError("Embedding dimension must be a positive integer.")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("Batch size must be a positive integer.")

        if device is not None and (
            not isinstance(device, str) or not device.strip()
        ):
            raise ValueError("Device must be a non-empty string or None.")

        self.model_name = resolved_model_name.strip()
        self.expected_dimension = resolved_dimension
        self.batch_size = batch_size
        self.device = device
        self._model = model

        if self._model is not None:
            self._validate_model_dimension(self._model)

    def _load_model(self) -> Any:
        """Load the Sentence Transformer model only when required."""

        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer

            if self.device is None:
                self._model = SentenceTransformer(self.model_name)
            else:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )

            self._validate_model_dimension(self._model)

            logger.info(
                "Loaded embedding model '%s' with dimension %d.",
                self.model_name,
                self.expected_dimension,
            )

            return self._model

        except EmbeddingServiceError:
            raise

        except Exception as exc:
            logger.exception("Unable to load embedding model.")
            raise EmbeddingServiceError(
                f"Unable to load embedding model '{self.model_name}'."
            ) from exc

    def _validate_model_dimension(self, model: Any) -> None:
        """Ensure the loaded model matches the configured vector dimension."""

        try:
            # Prefer the current API and retain compatibility with older versions.
            if callable(getattr(model, "get_embedding_dimension", None)):
                actual_dimension = model.get_embedding_dimension()
            elif callable(
                getattr(model, "get_sentence_embedding_dimension", None)
            ):
                actual_dimension = model.get_sentence_embedding_dimension()
            else:
                raise EmbeddingServiceError(
                    "Embedding model does not provide a dimension method."
                )

        except EmbeddingServiceError:
            raise

        except Exception as exc:
            raise EmbeddingServiceError(
                "Unable to determine the embedding model dimension."
            ) from exc

        if (
            isinstance(actual_dimension, bool)
            or not isinstance(actual_dimension, int)
            or actual_dimension <= 0
        ):
            raise EmbeddingServiceError(
                "Embedding model returned an invalid vector dimension."
            )

        if actual_dimension != self.expected_dimension:
            raise EmbeddingServiceError(
                f"Embedding dimension mismatch: expected "
                f"{self.expected_dimension}, received {actual_dimension}."
            )

    @staticmethod
    def _validate_texts(texts: list[str]) -> list[str]:
        """Validate and normalize input text values."""

        if not isinstance(texts, list):
            raise EmbeddingServiceError("Texts must be provided as a list.")

        cleaned_texts = []

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise EmbeddingServiceError(
                    f"Text at index {index} must be a string."
                )

            cleaned_text = text.strip()

            if not cleaned_text:
                raise EmbeddingServiceError(
                    f"Text at index {index} cannot be empty."
                )

            cleaned_texts.append(cleaned_text)

        return cleaned_texts

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate normalized embeddings for multiple texts.

        Returns one vector per input text. Empty input returns an empty list.
        """

        if not isinstance(texts, list):
            raise EmbeddingServiceError("Texts must be provided as a list.")

        if not texts:
            return []

        cleaned_texts = self._validate_texts(texts)
        model = self._load_model()

        try:
            embeddings = model.encode(
                cleaned_texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            vectors = np.asarray(embeddings, dtype=np.float32)

        except Exception as exc:
            logger.exception("Embedding generation failed.")
            raise EmbeddingServiceError(
                "Unable to generate text embeddings."
            ) from exc

        expected_shape = (
            len(cleaned_texts),
            self.expected_dimension,
        )

        if vectors.shape != expected_shape:
            raise EmbeddingServiceError(
                f"Invalid embedding shape: expected {expected_shape}, "
                f"received {vectors.shape}."
            )

        if not np.isfinite(vectors).all():
            raise EmbeddingServiceError(
                "Generated embeddings contain non-finite values."
            )

        logger.info(
            "Generated %d embeddings with dimension %d.",
            len(cleaned_texts),
            self.expected_dimension,
        )

        return vectors.astype(float).tolist()

    def embed_text(self, text: str) -> list[float]:
        """Generate one normalized embedding for a single text."""

        embeddings = self.embed_texts([text])

        return embeddings[0]