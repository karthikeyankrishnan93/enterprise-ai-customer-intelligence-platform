"""Unit tests for the Rovika Agent LLM client."""

from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from rovika.agent.llm_client import (
    AgentLLMClient,
    AgentLLMError,
)


class FakeAsyncOpenAI:
    """Mock OpenAI-compatible asynchronous client."""

    def __init__(self, **kwargs):
        self.config = kwargs
        self.closed = False
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.response = None
        self.error = None
        self.responses = []
        self.errors = []
        self.last_request = None
        self.requests = []

    async def create(self, **kwargs):
        self.last_request = kwargs
        self.requests.append(kwargs)

        if self.errors:
            raise self.errors.pop(0)

        if self.error:
            raise self.error

        if self.responses:
            return self.responses.pop(0)

        return self.response

    async def close(self):
        self.closed = True


def make_response(
    *,
    content="Hello from Rovika Agent.",
    tool_calls=None,
    prompt_tokens=100,
    completion_tokens=50,
    total_tokens=150,
    finish_reason="stop",
    choices_present=True,
):
    message = SimpleNamespace(
        content=content,
        tool_calls=tool_calls or [],
    )

    choice = SimpleNamespace(
        message=message,
        finish_reason=finish_reason,
    )

    return SimpleNamespace(
        choices=[choice] if choices_present else [],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


def make_tool_call_response():
    tool_call = SimpleNamespace(
        id="call_123",
        function=SimpleNamespace(
            name="search_knowledge",
            arguments='{"query": "customer policy"}',
        ),
    )

    return make_response(
        content=None,
        tool_calls=[tool_call],
        finish_reason="tool_calls",
    )


def make_api_status_error(
    *,
    status_code=400,
    error_code="tool_use_failed",
):
    response = httpx.Response(
        status_code,
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
    )

    body = {
        "error": {
            "message": "Tool choice is required, but model did not call a tool",
            "type": "invalid_request_error",
            "code": error_code,
        }
    }

    return APIStatusError(
        "Groq provider error",
        response=response,
        body=body,
    )


@pytest.fixture
def mock_client(monkeypatch):
    fake_instances = []

    def fake_constructor(**kwargs):
        instance = FakeAsyncOpenAI(**kwargs)
        fake_instances.append(instance)
        return instance

    monkeypatch.setattr(
        "rovika.agent.llm_client.AsyncOpenAI",
        fake_constructor,
    )

    client = AgentLLMClient(api_key="test-api-key")

    return client, fake_instances[0]


def test_client_initialization(mock_client):
    client, fake = mock_client

    assert client.model
    assert client.max_completion_tokens == 2048
    assert fake.config["api_key"] == "test-api-key"
    assert fake.config["base_url"] == AgentLLMClient.BASE_URL


def test_custom_client_configuration(monkeypatch):
    captured = {}

    def fake_constructor(**kwargs):
        captured.update(kwargs)
        return FakeAsyncOpenAI(**kwargs)

    monkeypatch.setattr(
        "rovika.agent.llm_client.AsyncOpenAI",
        fake_constructor,
    )

    client = AgentLLMClient(
        api_key="test-key",
        model="test-model",
        timeout=30,
        max_retries=4,
        max_completion_tokens=1024,
    )

    assert client.model == "test-model"
    assert client.max_completion_tokens == 1024
    assert captured["timeout"] == 30
    assert captured["max_retries"] == 4


def test_missing_api_key_rejected(monkeypatch):
    monkeypatch.setattr(
        "rovika.agent.llm_client.get_settings",
        lambda: SimpleNamespace(
            groq_api_key=SimpleNamespace(
                get_secret_value=lambda: ""
            ),
            groq_model="test-model",
        ),
    )

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        AgentLLMClient()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": -1},
        {"max_retries": -1},
        {"max_completion_tokens": 0},
        {"max_completion_tokens": -1},
    ],
)
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        AgentLLMClient(
            api_key="test-key",
            **kwargs,
        )


@pytest.mark.asyncio
async def test_successful_completion(mock_client):
    client, fake = mock_client
    fake.response = make_response()

    result = await client.complete(
        messages=[
            {"role": "user", "content": "Hello"}
        ]
    )

    assert result.content == "Hello from Rovika Agent."
    assert result.tool_calls == []
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 50
    assert result.total_tokens == 150
    assert result.finish_reason == "stop"


@pytest.mark.asyncio
async def test_tool_call_response_parsing(mock_client):
    client, fake = mock_client
    fake.response = make_tool_call_response()

    result = await client.complete(
        messages=[
            {"role": "user", "content": "Search customer policy"}
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge",
                    "description": "Search knowledge.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                    },
                },
            }
        ],
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].call_id == "call_123"
    assert result.tool_calls[0].name == "search_knowledge"
    assert result.tool_calls[0].arguments == (
        '{"query": "customer policy"}'
    )
    assert result.finish_reason == "tool_calls"

    assert "tools" in fake.last_request
    assert fake.last_request["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_custom_tool_choice(mock_client):
    client, fake = mock_client
    fake.response = make_response()

    await client.complete(
        messages=[{"role": "user", "content": "Hello"}],
        tools=[{"type": "function"}],
        tool_choice="required",
    )

    assert fake.last_request["tool_choice"] == "required"


@pytest.mark.asyncio
async def test_groq_tool_use_failure_retries_once_with_auto(mock_client):
    client, fake = mock_client

    forced_choice = {
        "type": "function",
        "function": {"name": "search_knowledge"},
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge",
                "description": "Search knowledge.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    ]

    fake.errors = [make_api_status_error()]
    fake.responses = [make_tool_call_response()]

    result = await client.complete(
        messages=[
            {"role": "user", "content": "Search customer policy"}
        ],
        tools=tools,
        tool_choice=forced_choice,
    )

    assert len(fake.requests) == 2

    assert fake.requests[0]["tool_choice"] == forced_choice
    assert fake.requests[1]["tool_choice"] == "auto"

    # Retry must preserve the same single tool schema.
    assert fake.requests[0]["tools"] == tools
    assert fake.requests[1]["tools"] == tools

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "search_knowledge"


@pytest.mark.asyncio
async def test_groq_tool_use_failure_does_not_retry_multiple_tools(
    mock_client,
):
    client, fake = mock_client

    tools = [
        {
            "type": "function",
            "function": {"name": "search_knowledge"},
        },
        {
            "type": "function",
            "function": {"name": "update_crm"},
        },
    ]

    fake.error = make_api_status_error()

    with pytest.raises(
        AgentLLMError,
        match="rejected by the provider",
    ):
        await client.complete(
            messages=[
                {"role": "user", "content": "Search customer policy"}
            ],
            tools=tools,
            tool_choice={
                "type": "function",
                "function": {"name": "search_knowledge"},
            },
        )

    # No retry because more than one tool was available.
    assert len(fake.requests) == 1


@pytest.mark.asyncio
async def test_other_api_status_error_does_not_retry(mock_client):
    client, fake = mock_client

    fake.error = make_api_status_error(
        error_code="invalid_api_key"
    )

    with pytest.raises(
        AgentLLMError,
        match="rejected by the provider",
    ):
        await client.complete(
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "search_knowledge"},
                }
            ],
            tool_choice={
                "type": "function",
                "function": {"name": "search_knowledge"},
            },
        )

    assert len(fake.requests) == 1


@pytest.mark.asyncio
async def test_custom_completion_token_limit(mock_client):
    client, fake = mock_client
    fake.response = make_response()

    await client.complete(
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=512,
    )

    assert fake.last_request["max_completion_tokens"] == 512


@pytest.mark.asyncio
async def test_empty_messages_rejected(mock_client):
    client, fake = mock_client

    with pytest.raises(ValueError, match="non-empty"):
        await client.complete(messages=[])


@pytest.mark.asyncio
async def test_invalid_tools_rejected(mock_client):
    client, fake = mock_client

    with pytest.raises(ValueError, match="tools"):
        await client.complete(
            messages=[{"role": "user", "content": "Hello"}],
            tools="invalid",
        )


@pytest.mark.asyncio
async def test_invalid_tool_choice_rejected(mock_client):
    client, fake = mock_client

    with pytest.raises(ValueError, match="tool_choice"):
        await client.complete(
            messages=[{"role": "user", "content": "Hello"}],
            tool_choice="invalid",
        )


@pytest.mark.asyncio
async def test_empty_choices_handled(mock_client):
    client, fake = mock_client
    fake.response = make_response(choices_present=False)

    with pytest.raises(
        AgentLLMError,
        match="empty choices",
    ):
        await client.complete(
            messages=[{"role": "user", "content": "Hello"}]
        )


@pytest.mark.asyncio
async def test_api_exception_handled(mock_client):
    client, fake = mock_client
    fake.error = RuntimeError("Simulated provider failure")

    with pytest.raises(
        AgentLLMError,
        match="Unexpected error",
    ):
        await client.complete(
            messages=[{"role": "user", "content": "Hello"}]
        )


@pytest.mark.asyncio
async def test_closed_client_rejects_requests(mock_client):
    client, fake = mock_client

    await client.close()

    assert fake.closed is True

    with pytest.raises(
        AgentLLMError,
        match="already closed",
    ):
        await client.complete(
            messages=[{"role": "user", "content": "Hello"}]
        )


@pytest.mark.asyncio
async def test_close_is_idempotent(mock_client):
    client, fake = mock_client

    await client.close()
    await client.close()

    assert fake.closed is True


@pytest.mark.asyncio
async def test_async_context_manager(mock_client):
    client, fake = mock_client

    async with client as active_client:
        assert active_client is client

    assert fake.closed is True