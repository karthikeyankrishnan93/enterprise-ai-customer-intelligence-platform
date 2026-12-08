"""Tests for the Groq LLM client."""

from types import SimpleNamespace

import pytest

import rovika.document_analysis.llm_client as module
from rovika.core.config import get_settings
from rovika.document_analysis.llm_client import (
    DEFAULT_MODEL,
    LLMClientError,
    GroqLLMClient,
)


class FakeAsyncClient:
    """Mock asynchronous API client."""

    def __init__(self, response=None):
        self.response = response
        self.closed = False
        self.call_arguments = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    async def create(self, **kwargs):
        """Return a mock API response."""
        self.call_arguments = kwargs
        return self.response

    async def close(self):
        """Mark the mock client as closed."""
        self.closed = True


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """Prevent cached application settings leaking between tests."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def fake_response():
    """Create a successful mock response."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"result": "success"}')
            )
        ]
    )


@pytest.fixture
def client_factory(monkeypatch, fake_response):
    """Replace the external API client with a mock."""

    created_clients = []

    def factory(**kwargs):
        client = FakeAsyncClient(response=fake_response)
        created_clients.append((client, kwargs))
        return client

    monkeypatch.setattr(module, "AsyncOpenAI", factory)

    return created_clients


def test_client_initialization(client_factory):
    """Initialize the client with valid configuration."""
    client = GroqLLMClient(api_key="test-key")

    assert client.model == DEFAULT_MODEL
    assert len(client_factory) == 1

    _, config = client_factory[0]

    assert config["api_key"] == "test-key"
    assert config["base_url"] == module.DEFAULT_BASE_URL
    assert config["timeout"] == 60.0
    assert config["max_retries"] == 2


def test_client_uses_environment_configuration(
    monkeypatch,
    client_factory,
):
    """Read API key and model from environment variables."""
    monkeypatch.setenv("GROQ_API_KEY", "environment-key")
    monkeypatch.setenv("GROQ_MODEL", "environment-model")
    get_settings.cache_clear()

    client = GroqLLMClient()

    assert client.model == "environment-model"
    assert client_factory[0][1]["api_key"] == "environment-key"


def test_client_rejects_missing_api_key(monkeypatch):
    """Reject initialization without an API key."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    get_settings.cache_clear()

    with pytest.raises(LLMClientError, match="GROQ_API_KEY"):
        GroqLLMClient()


def test_client_rejects_invalid_timeout():
    """Reject a non-positive timeout."""
    with pytest.raises(ValueError, match="Timeout"):
        GroqLLMClient(api_key="test-key", timeout=0)


@pytest.mark.parametrize("retries", [-1, 1.5, True])
def test_client_rejects_invalid_retries(retries):
    """Reject invalid retry configuration."""
    with pytest.raises(ValueError, match="Max retries"):
        GroqLLMClient(
            api_key="test-key",
            max_retries=retries,
        )


@pytest.mark.asyncio
async def test_generate_returns_response(client_factory):
    """Return the generated response content."""
    client = GroqLLMClient(api_key="test-key")

    result = await client.generate(
        system_prompt="You are an assistant.",
        user_prompt="Analyze this document.",
    )

    assert result == '{"result": "success"}'


@pytest.mark.asyncio
async def test_generate_sends_expected_parameters(client_factory):
    """Send the configured generation parameters."""
    client = GroqLLMClient(api_key="test-key")

    await client.generate(
        system_prompt="System instructions",
        user_prompt="User instructions",
        temperature=0.5,
        top_p=0.8,
        max_tokens=500,
    )

    api_client = client_factory[0][0]
    arguments = api_client.call_arguments

    assert arguments["model"] == DEFAULT_MODEL
    assert arguments["temperature"] == 0.5
    assert arguments["top_p"] == 0.8
    assert arguments["max_tokens"] == 500
    assert arguments["response_format"] == {"type": "json_object"}
    assert len(arguments["messages"]) == 2


@pytest.mark.asyncio
async def test_generate_rejects_empty_system_prompt(client_factory):
    """Reject an empty system prompt."""
    client = GroqLLMClient(api_key="test-key")

    with pytest.raises(ValueError, match="System prompt"):
        await client.generate("", "Valid user prompt")


@pytest.mark.asyncio
async def test_generate_rejects_empty_user_prompt(client_factory):
    """Reject an empty user prompt."""
    client = GroqLLMClient(api_key="test-key")

    with pytest.raises(ValueError, match="User prompt"):
        await client.generate("Valid system prompt", "   ")


@pytest.mark.parametrize("temperature", [-0.1, 2.1, "0.5", True])
@pytest.mark.asyncio
async def test_generate_rejects_invalid_temperature(
    client_factory,
    temperature,
):
    """Reject invalid temperature values."""
    client = GroqLLMClient(api_key="test-key")

    with pytest.raises(ValueError, match="Temperature"):
        await client.generate(
            "System prompt",
            "User prompt",
            temperature=temperature,
        )


@pytest.mark.parametrize("top_p", [0, 1.1, "0.9", True])
@pytest.mark.asyncio
async def test_generate_rejects_invalid_top_p(client_factory, top_p):
    """Reject invalid top-p values."""
    client = GroqLLMClient(api_key="test-key")

    with pytest.raises(ValueError, match="Top-p"):
        await client.generate(
            "System prompt",
            "User prompt",
            top_p=top_p,
        )


@pytest.mark.parametrize("max_tokens", [0, -1, 1.5, True])
@pytest.mark.asyncio
async def test_generate_rejects_invalid_max_tokens(
    client_factory,
    max_tokens,
):
    """Reject invalid token limits."""
    client = GroqLLMClient(api_key="test-key")

    with pytest.raises(ValueError, match="Max tokens"):
        await client.generate(
            "System prompt",
            "User prompt",
            max_tokens=max_tokens,
        )


@pytest.mark.asyncio
async def test_generate_rejects_empty_choices(client_factory):
    """Reject responses without choices."""
    client = GroqLLMClient(api_key="test-key")
    client.client.response = SimpleNamespace(choices=[])

    with pytest.raises(LLMClientError, match="no response choices"):
        await client.generate("System prompt", "User prompt")


@pytest.mark.asyncio
async def test_generate_rejects_empty_response_content(client_factory):
    """Reject empty response content."""
    client = GroqLLMClient(api_key="test-key")
    client.client.response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="   ")
            )
        ]
    )

    with pytest.raises(LLMClientError, match="empty response"):
        await client.generate("System prompt", "User prompt")


@pytest.mark.asyncio
async def test_close_closes_api_client(client_factory):
    """Close the asynchronous API client."""
    client = GroqLLMClient(api_key="test-key")

    await client.close()

    assert client_factory[0][0].closed is True


def test_count_input_tokens_returns_positive_count(client_factory):
    """Count tokens in system and user prompts."""
    client = GroqLLMClient(api_key="test-key")

    token_count = client.count_input_tokens(
        "You are a helpful assistant.",
        "Analyze this document.",
    )

    assert isinstance(token_count, int)
    assert token_count > 0


@pytest.mark.asyncio
async def test_generate_rejects_input_exceeding_token_budget(
    client_factory,
):
    """Reject oversized input before making an API request."""
    client = GroqLLMClient(
        api_key="test-key",
        max_input_tokens=1,
    )

    with pytest.raises(LLMClientError, match="exceeds"):
        await client.generate(
            "System prompt",
            "User prompt",
        )

    assert client_factory[0][0].call_arguments is None


@pytest.mark.asyncio
async def test_generate_accepts_input_within_token_budget(
    client_factory,
):
    """Allow input within the configured token budget."""
    client = GroqLLMClient(
        api_key="test-key",
        max_input_tokens=6000,
    )

    result = await client.generate(
        "System prompt",
        "User prompt",
    )

    assert result == '{"result": "success"}'
    assert client_factory[0][0].call_arguments is not None


@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, 1.5, True],
)
def test_client_rejects_invalid_max_input_tokens(invalid_limit):
    """Reject invalid input token budget values."""
    with pytest.raises(ValueError):
        GroqLLMClient(
            api_key="test-key",
            max_input_tokens=invalid_limit,
        )