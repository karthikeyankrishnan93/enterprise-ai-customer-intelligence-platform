"""Groq LLM client with token budgeting and streaming support."""

import logging
from collections.abc import AsyncIterator

import tiktoken
from openai import (
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from rovika.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_INPUT_TOKENS = 6000
TOKEN_ENCODING = "cl100k_base"


class LLMClientError(Exception):
    """Raised when the LLM client cannot complete a request."""


class GroqLLMClient:
    """Send token-budgeted asynchronous requests to Groq."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    ) -> None:
        """Initialize the Groq client and token estimator."""

        settings = get_settings()

        configured_api_key = settings.groq_api_key.get_secret_value()
        resolved_api_key = api_key or configured_api_key

        if (
            not isinstance(resolved_api_key, str)
            or not resolved_api_key.strip()
        ):
            raise LLMClientError(
                "GROQ_API_KEY is missing. Configure it in the .env file."
            )

        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout <= 0
        ):
            raise ValueError("Timeout must be positive.")

        if (
            not isinstance(max_retries, int)
            or isinstance(max_retries, bool)
            or max_retries < 0
        ):
            raise ValueError("Max retries must be a non-negative integer.")

        if (
            not isinstance(max_input_tokens, int)
            or isinstance(max_input_tokens, bool)
            or max_input_tokens <= 0
        ):
            raise ValueError("Max input tokens must be a positive integer.")

        resolved_model = model or settings.groq_model or DEFAULT_MODEL
        resolved_base_url = base_url or DEFAULT_BASE_URL

        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError("Model name cannot be empty.")

        if (
            not isinstance(resolved_base_url, str)
            or not resolved_base_url.strip()
        ):
            raise ValueError("Base URL cannot be empty.")

        self.model = resolved_model.strip()
        self.max_input_tokens = max_input_tokens
        self.encoding = tiktoken.get_encoding(TOKEN_ENCODING)

        self.client = AsyncOpenAI(
            api_key=resolved_api_key.strip(),
            base_url=resolved_base_url.strip(),
            timeout=timeout,
            max_retries=max_retries,
        )

    def count_input_tokens(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> int:
        """Estimate tokens in the combined input prompts."""

        if not isinstance(system_prompt, str):
            raise ValueError("System prompt must be a string.")

        if not isinstance(user_prompt, str):
            raise ValueError("User prompt must be a string.")

        combined_prompt = f"{system_prompt}\n{user_prompt}"
        return len(self.encoding.encode(combined_prompt))

    def _validate_generation_inputs(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> None:
        """Validate prompts, generation parameters and token budget."""

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("System prompt must be a non-empty string.")

        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("User prompt must be a non-empty string.")

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not 0 <= temperature <= 2
        ):
            raise ValueError("Temperature must be between 0 and 2.")

        if (
            not isinstance(top_p, (int, float))
            or isinstance(top_p, bool)
            or not 0 < top_p <= 1
        ):
            raise ValueError("Top-p must be greater than 0 and at most 1.")

        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
        ):
            raise ValueError("Max tokens must be a positive integer.")

        estimated_input_tokens = self.count_input_tokens(
            system_prompt,
            user_prompt,
        )

        if estimated_input_tokens > self.max_input_tokens:
            logger.warning(
                "Input token budget exceeded: estimated=%s, limit=%s",
                estimated_input_tokens,
                self.max_input_tokens,
            )
            raise LLMClientError(
                "Estimated input token count exceeds the configured limit."
            )

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 2000,
    ) -> str:
        """Validate token budget and generate a complete Groq response."""

        self._validate_generation_inputs(
            system_prompt,
            user_prompt,
            temperature,
            top_p,
            max_tokens,
        )

        logger.info(
            "Sending Groq request: model=%s, max_output_tokens=%s",
            self.model,
            max_tokens,
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )

            if not response.choices:
                raise LLMClientError("Groq returned no response choices.")

            content = response.choices[0].message.content

            if not isinstance(content, str) or not content.strip():
                raise LLMClientError("Groq returned an empty response.")

            usage = getattr(response, "usage", None)

            if usage is not None:
                logger.info(
                    "Groq usage: prompt_tokens=%s, completion_tokens=%s, "
                    "total_tokens=%s",
                    getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                    getattr(usage, "total_tokens", None),
                )

            logger.info(
                "Groq response generated successfully using model %s",
                self.model,
            )

            return content.strip()

        except RateLimitError as exc:
            logger.warning("Groq API rate limit exceeded.")
            raise LLMClientError(
                "Groq API rate limit exceeded. Try again later."
            ) from exc

        except APITimeoutError as exc:
            logger.error("Groq API request timed out.")
            raise LLMClientError(
                "Groq API request timed out."
            ) from exc

        except APIError as exc:
            logger.exception("Groq API request failed.")
            raise LLMClientError("Groq API request failed.") from exc

    async def generate_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 2000,
    ) -> AsyncIterator[str]:
        """Stream JSON response content incrementally from Groq."""

        self._validate_generation_inputs(
            system_prompt,
            user_prompt,
            temperature,
            top_p,
            max_tokens,
        )

        logger.info(
            "Starting Groq streaming request: model=%s, "
            "max_output_tokens=%s",
            self.model,
            max_tokens,
        )

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                stream=True,
            )

            received_content = False

            async for chunk in stream:
                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content

                if isinstance(content, str) and content:
                    received_content = True
                    yield content

                usage = getattr(chunk, "usage", None)

                if usage is not None:
                    logger.info(
                        "Groq streaming usage: prompt_tokens=%s, "
                        "completion_tokens=%s, total_tokens=%s",
                        getattr(usage, "prompt_tokens", None),
                        getattr(usage, "completion_tokens", None),
                        getattr(usage, "total_tokens", None),
                    )

            if not received_content:
                raise LLMClientError(
                    "Groq returned an empty streaming response."
                )

            logger.info(
                "Groq streaming response completed using model %s.",
                self.model,
            )

        except RateLimitError as exc:
            logger.warning("Groq streaming rate limit exceeded.")
            raise LLMClientError(
                "Groq API rate limit exceeded. Try again later."
            ) from exc

        except APITimeoutError as exc:
            logger.error("Groq streaming request timed out.")
            raise LLMClientError(
                "Groq API streaming request timed out."
            ) from exc

        except APIError as exc:
            logger.exception("Groq streaming API request failed.")
            raise LLMClientError(
                "Groq API streaming request failed."
            ) from exc

    async def close(self) -> None:
        """Close the asynchronous API client."""

        await self.client.close()