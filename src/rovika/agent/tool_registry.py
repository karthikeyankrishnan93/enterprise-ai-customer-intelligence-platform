"""Validated tool registry for the Rovika AI agent."""

from __future__ import annotations

import inspect
import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

ToolHandler = Callable[..., Any]


class ToolRisk(str, Enum):
    """Risk classification for agent tools."""

    READ = "READ"
    WRITE = "WRITE"
    SEND_DELETE = "SEND_DELETE"


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata and execution handler for a registered tool."""

    name: str
    description: str
    input_model: type[BaseModel]
    handler: ToolHandler
    risk: ToolRisk

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert the tool definition into OpenAI function-tool format."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }


@dataclass
class ToolExecutionResult:
    """Standardized result returned by tool execution."""

    tool_name: str
    success: bool
    data: Any = None
    error: str | None = None


class ToolRegistry:
    """Register, validate, discover, and execute agent tools."""

    _NAME_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{1,63}$")

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        input_model: type[BaseModel],
        handler: ToolHandler,
        risk: ToolRisk,
    ) -> None:
        """Register a tool after validating its definition."""

        if not self._NAME_PATTERN.fullmatch(name):
            raise ValueError(f"Invalid tool name: {name!r}")

        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")

        if not description.strip():
            raise ValueError("Tool description cannot be empty.")

        if not isinstance(input_model, type) or not issubclass(
            input_model, BaseModel
        ):
            raise TypeError("input_model must be a Pydantic BaseModel class.")

        if not callable(handler):
            raise TypeError("Tool handler must be callable.")

        if not isinstance(risk, ToolRisk):
            raise TypeError("risk must be a ToolRisk value.")

        self._tools[name] = ToolDefinition(
            name=name,
            description=description.strip(),
            input_model=input_model,
            handler=handler,
            risk=risk,
        )

        logger.info(
            "Agent tool registered: name=%s risk=%s",
            name,
            risk.value,
        )

    def get(self, name: str) -> ToolDefinition:
        """Return a registered tool or raise a clear error."""

        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Unknown agent tool: {name}") from exc

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tools."""

        return list(self._tools.values())

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """Return registered tools in OpenAI-compatible format."""

        return [
            tool.to_openai_schema()
            for tool in self._tools.values()
        ]

    def get_tool_risk(self, name: str) -> ToolRisk:
        """Return the risk classification for a tool."""

        return self.get(name).risk

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | str,
    ) -> ToolExecutionResult:
        """Validate arguments and execute a registered tool."""

        try:
            tool = self.get(name)

            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    return ToolExecutionResult(
                        tool_name=name,
                        success=False,
                        error="Tool arguments must contain valid JSON.",
                    )

            if not isinstance(arguments, dict):
                return ToolExecutionResult(
                    tool_name=name,
                    success=False,
                    error="Tool arguments must be a JSON object.",
                )

            validated_input = tool.input_model.model_validate(arguments)

            result = tool.handler(**validated_input.model_dump())

            if inspect.isawaitable(result):
                result = await result

            # Ensure the result can safely be serialized for an LLM response.
            safe_result = json.loads(
                json.dumps(result, default=str, allow_nan=False)
            )

            logger.info("Agent tool executed successfully: %s", name)

            return ToolExecutionResult(
                tool_name=name,
                success=True,
                data=safe_result,
            )

        except KeyError:
            logger.warning("Agent requested an unknown tool: %s", name)
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                error=f"Unknown tool: {name}",
            )

        except ValidationError as exc:
            logger.warning(
                "Agent tool input validation failed: tool=%s",
                name,
            )
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                error=f"Invalid tool arguments: {exc.errors()}",
            )

        except Exception:
            logger.exception("Agent tool execution failed: %s", name)
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                error="Tool execution failed. Check the application logs.",
            )