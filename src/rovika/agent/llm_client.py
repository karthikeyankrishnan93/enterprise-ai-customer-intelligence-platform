"""Groq-compatible LLM client for the Rovika AI agent."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from rovika.core.config import get_settings

logger = logging.getLogger(__name__)


class AgentLLMError(Exception):
    """Raised when an Agent LLM request fails."""


@dataclass(frozen=True)
class AgentToolCall:
    """Normalized function call returned by the LLM."""

    call_id: str
    name: str
    arguments: str


@dataclass
class AgentLLMResponse:
    """Normalized response from the Agent LLM."""

    content: str | None = None
    tool_calls: list[AgentToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str | None = None


class AgentLLMClient:
    """Asynchronous LLM client supporting function/tool calling."""

    BASE_URL = "https://api.groq.com/openai/v1"
    VALID_TOOL_CHOICES = {"auto", "none", "required"}

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        max_completion_tokens: int = 2048,
    ) -> None:
        settings = get_settings()

        resolved_api_key = (
            api_key
            if api_key is not None
            else settings.groq_api_key.get_secret_value()
        )

        if not resolved_api_key or not resolved_api_key.strip():
            raise ValueError("GROQ_API_KEY is not configured.")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if max_completion_tokens <= 0:
            raise ValueError("max_completion_tokens must be greater than zero.")

        self.model = model or settings.groq_model
        self.max_completion_tokens = max_completion_tokens
        self._closed = False

        self.client = AsyncOpenAI(
            api_key=resolved_api_key,
            base_url=self.BASE_URL,
            timeout=timeout,
            max_retries=max_retries,
        )

    @classmethod
    def _validate_tool_choice(
        cls, tool_choice: str | dict[str, Any]
    ) -> str | dict[str, Any]:
        """Validate string modes and Groq's forced-function tool-choice shape."""

        if isinstance(tool_choice, str):
            if tool_choice not in cls.VALID_TOOL_CHOICES:
                raise ValueError(
                    "tool_choice must be auto, none, required, or a specific function."
                )
            return tool_choice

        if isinstance(tool_choice, dict):
            if (
                tool_choice.get("type") == "function"
                and isinstance(tool_choice.get("function"), dict)
                and isinstance(tool_choice["function"].get("name"), str)
                and tool_choice["function"]["name"].strip()
                and set(tool_choice.keys()) == {"type", "function"}
                and set(tool_choice["function"].keys()) == {"name"}
            ):
                return tool_choice

        raise ValueError(
            "tool_choice must be auto, none, required, or "
            "{'type': 'function', 'function': {'name': '<tool_name>'}}."
        )

    @staticmethod
    def _is_groq_tool_use_failure(exc: APIStatusError) -> bool:
        """Identify Groq's specific forced-tool-call failure."""

        body = exc.body

        if not isinstance(body, dict):
            return False

        error = body.get("error")

        if not isinstance(error, dict):
            return False

        return error.get("code") == "tool_use_failed"

    @staticmethod
    def _can_safely_retry_tool_choice(
        *,
        exc: APIStatusError,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any],
    ) -> bool:
        """
        Allow one auto-mode retry only when exactly one forced tool
        is available. Never broaden the set of executable tools.
        """

        if not AgentLLMClient._is_groq_tool_use_failure(exc):
            return False

        if not isinstance(tool_choice, dict):
            return False

        if not isinstance(tools, list) or len(tools) != 1:
            return False

        forced_name = tool_choice.get("function", {}).get("name")

        tool_definition = tools[0]
        if not isinstance(tool_definition, dict):
            return False

        function_definition = tool_definition.get("function")
        if not isinstance(function_definition, dict):
            return False

        available_name = function_definition.get("name")

        return (
            isinstance(forced_name, str)
            and isinstance(available_name, str)
            and forced_name == available_name
        )

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        max_completion_tokens: int | None = None,
    ) -> AgentLLMResponse:
        """Send a chat completion request and normalize its response."""

        if self._closed:
            raise AgentLLMError("Agent LLM client is already closed.")

        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list.")

        if tools is not None and not isinstance(tools, list):
            raise ValueError("tools must be a list.")

        validated_tool_choice = self._validate_tool_choice(tool_choice)

        if isinstance(validated_tool_choice, dict) and not tools:
            raise ValueError(
                "A specific tool_choice requires at least one tool schema."
            )

        token_limit = (
            max_completion_tokens
            if max_completion_tokens is not None
            else self.max_completion_tokens
        )

        if token_limit <= 0:
            raise ValueError("max_completion_tokens must be greater than zero.")

        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": token_limit,
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = validated_tool_choice

        try:
            try:
                response = await self.client.chat.completions.create(
                    **request
                )

            except APIStatusError as exc:
                if not self._can_safely_retry_tool_choice(
                    exc=exc,
                    tools=tools,
                    tool_choice=validated_tool_choice,
                ):
                    raise

                logger.warning(
                    "Groq forced tool call failed. "
                    "Retrying once with auto mode for the same single tool."
                )

                retry_request = {
                    **request,
                    "tool_choice": "auto",
                }

                # Exactly the same single tool schema is retained.
                # No additional tool can be selected during this retry.
                response = await self.client.chat.completions.create(
                    **retry_request
                )

            if not response.choices:
                raise AgentLLMError(
                    "LLM returned an empty choices collection."
                )

            choice = response.choices[0]
            message = choice.message

            normalized_tool_calls = [
                AgentToolCall(
                    call_id=tool_call.id,
                    name=tool_call.function.name,
                    arguments=tool_call.function.arguments,
                )
                for tool_call in (message.tool_calls or [])
            ]

            usage = response.usage

            result = AgentLLMResponse(
                content=message.content,
                tool_calls=normalized_tool_calls,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
                finish_reason=choice.finish_reason,
            )

            logger.info(
                "Agent LLM request completed: model=%s tokens=%s",
                self.model,
                result.total_tokens,
            )

            return result

        except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
            logger.warning(
                "Agent LLM temporary API failure: %s",
                type(exc).__name__,
            )
            raise AgentLLMError(
                "Agent LLM service is temporarily unavailable."
            ) from exc

        except APIStatusError as exc:
            logger.error(
                "Agent LLM API status failure: status=%s",
                exc.status_code,
            )
            raise AgentLLMError(
                "Agent LLM request was rejected by the provider."
            ) from exc

        except AgentLLMError:
            raise

        except Exception as exc:
            logger.exception("Unexpected Agent LLM failure.")
            raise AgentLLMError(
                "Unexpected error during Agent LLM request."
            ) from exc

    async def close(self) -> None:
        """Close the underlying asynchronous HTTP client."""

        if not self._closed:
            await self.client.close()
            self._closed = True
            logger.info("Agent LLM client closed.")

    async def __aenter__(self) -> "AgentLLMClient":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()