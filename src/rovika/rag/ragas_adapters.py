"""RAGAS 0.4.4 adapters for the Rovika RAG evaluation pipeline."""

import asyncio
import logging
from typing import Any, Type

from pydantic import BaseModel
from ragas.llms import InstructorBaseRagasLLM
from ragas.embeddings import BaseRagasEmbedding

from rovika.document_analysis.llm_client import (
    GroqLLMClient,
    LLMClientError,
)
from rovika.rag.embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
)

logger = logging.getLogger(__name__)

DEFAULT_EVALUATION_MAX_TOKENS = 2000


class RagasAdapterError(Exception):
    """Raised when a RAGAS adapter operation fails."""


class RovikaRagasLLM(InstructorBaseRagasLLM):
    """Adapt the existing Groq client to the RAGAS LLM interface."""

    # RAGAS 0.4.4 checks this attribute before calling agenerate().
    is_async = True

    def __init__(
        self,
        llm_client: GroqLLMClient | None = None,
        max_tokens: int = DEFAULT_EVALUATION_MAX_TOKENS,
    ) -> None:
        """Initialize the adapter with an existing or new Groq client."""

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")

        self.llm_client = llm_client or GroqLLMClient()
        self.max_tokens = max_tokens

    async def agenerate(
        self,
        prompt: str,
        response_model: Type[Any],
    ) -> Any:
        """Generate and validate a structured response asynchronously."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("RAGAS prompt must be a non-empty string.")

        if not isinstance(response_model, type) or not issubclass(
            response_model, BaseModel
        ):
            raise ValueError("response_model must be a Pydantic model class.")

        system_prompt = (
            "You are a precise and objective evaluation assistant. "
            "Follow the supplied evaluation instructions carefully. "
            "Return only valid JSON matching the requested response schema. "
            "Do not invent evidence or evaluation results."
        )

        try:
            raw_response = await self.llm_client.generate(
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=0.0,
                top_p=1.0,
                max_tokens=self.max_tokens,
            )

            if hasattr(response_model, "model_validate_json"):
                validated_response = response_model.model_validate_json(
                    raw_response
                )
            else:
                validated_response = response_model.parse_raw(raw_response)

            return validated_response

        except (LLMClientError, ValueError) as exc:
            logger.exception("RAGAS LLM generation or validation failed.")
            raise RagasAdapterError(
                "Unable to generate a valid RAGAS evaluation response."
            ) from exc

        except Exception as exc:
            logger.exception("Unexpected RAGAS LLM adapter error.")
            raise RagasAdapterError(
                "Unexpected error during RAGAS LLM generation."
            ) from exc

    def generate(
        self,
        prompt: str,
        response_model: Type[Any],
    ) -> Any:
        """Provide the synchronous RAGAS interface."""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.agenerate(prompt, response_model)
            )

        raise RagasAdapterError(
            "generate() cannot run inside an active event loop. "
            "Use agenerate() instead."
        )

    async def close(self) -> None:
        """Close the underlying Groq client."""

        await self.llm_client.close()


class RovikaRagasEmbeddings(BaseRagasEmbedding):
    """Adapt the existing SentenceTransformer service to RAGAS."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        cache: Any | None = None,
    ) -> None:
        """Initialize the adapter using the existing embedding service."""

        super().__init__(cache=cache)

        self.embedding_service = (
            embedding_service or EmbeddingService()
        )

    def embed_text(
        self,
        text: str,
        **kwargs: Any,
    ) -> list[float]:
        """Generate one embedding using the existing service."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding input must be a non-empty string.")

        try:
            vector = self.embedding_service.embed_text(text)

            if not vector:
                raise RagasAdapterError(
                    "Embedding service returned an empty vector."
                )

            return vector

        except EmbeddingServiceError as exc:
            logger.exception("RAGAS embedding generation failed.")
            raise RagasAdapterError(
                "Unable to generate the evaluation embedding."
            ) from exc

    async def aembed_text(
        self,
        text: str,
        **kwargs: Any,
    ) -> list[float]:
        """Generate one embedding without blocking the event loop."""

        return await asyncio.to_thread(
            self.embed_text,
            text,
            **kwargs,
        )

    def embed_query(self, text: str) -> list[float]:
        """Provide the synchronous query interface required by legacy metrics."""

        return self.embed_text(text)

    async def aembed_query(self, text: str) -> list[float]:
        """Provide the asynchronous query interface."""

        return await self.aembed_text(text)

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple documents."""

        if not isinstance(texts, list):
            raise ValueError("texts must be a list.")

        return [
            self.embed_text(text)
            for text in texts
        ]

    async def aembed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate multiple embeddings asynchronously."""

        if not isinstance(texts, list):
            raise ValueError("texts must be a list.")

        return await asyncio.gather(
            *(self.aembed_text(text) for text in texts)
        )