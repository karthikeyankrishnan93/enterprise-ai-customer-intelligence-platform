"""Unit tests for the Rovika agent tool registry."""

import pytest
from pydantic import BaseModel, Field
from rovika.agent.tool_registry import ToolRegistry, ToolRisk

class SearchInput(BaseModel):
    query: str = Field(min_length=2, max_length=100)
    limit: int = Field(default=5, ge=1, le=20)

def sample_search_tool(query: str, limit: int = 5) -> dict:
    return {
        "query": query,
        "limit": limit,
        "results": ["result-1", "result-2"],
    }

async def async_search_tool(query: str, limit: int = 5) -> dict:
    return {
        "query": query,
        "limit": limit,
        "execution": "async",
    }

def create_registry(handler=sample_search_tool) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="search_knowledge",
        description="Search the knowledge base.",
        input_model=SearchInput,
        handler=handler,
        risk=ToolRisk.READ,
    )
    return registry

def test_register_tool_success():
    registry = create_registry()

    tools = registry.list_tools()

    assert len(tools) == 1
    assert tools[0].name == "search_knowledge"
    assert tools[0].risk == ToolRisk.READ

def test_duplicate_tool_registration_rejected():
    registry = create_registry()

    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            name="search_knowledge",
            description="Duplicate tool.",
            input_model=SearchInput,
            handler=sample_search_tool,
            risk=ToolRisk.READ,
        )

@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        "a",
        "search tool",
        "search-tool",
        "1search",
        "search.tool",
        "x" * 65,
    ],
)
def test_invalid_tool_names_rejected(invalid_name):
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="Invalid tool name"):
        registry.register(
            name=invalid_name,
            description="Invalid name test.",
            input_model=SearchInput,
            handler=sample_search_tool,
            risk=ToolRisk.READ,
        )

def test_empty_description_rejected():
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="description"):
        registry.register(
            name="search_tool",
            description="   ",
            input_model=SearchInput,
            handler=sample_search_tool,
            risk=ToolRisk.READ,
        )

def test_invalid_input_model_rejected():
    registry = ToolRegistry()

    with pytest.raises(TypeError, match="Pydantic"):
        registry.register(
            name="search_tool",
            description="Invalid model test.",
            input_model=dict,
            handler=sample_search_tool,
            risk=ToolRisk.READ,
        )

def test_non_callable_handler_rejected():
    registry = ToolRegistry()

    with pytest.raises(TypeError, match="callable"):
        registry.register(
            name="search_tool",
            description="Invalid handler test.",
            input_model=SearchInput,
            handler=None,
            risk=ToolRisk.READ,
        )

def test_invalid_risk_rejected():
    registry = ToolRegistry()

    with pytest.raises(TypeError, match="ToolRisk"):
        registry.register(
            name="search_tool",
            description="Invalid risk test.",
            input_model=SearchInput,
            handler=sample_search_tool,
            risk="READ",
        )

def test_get_unknown_tool_raises_error():
    registry = ToolRegistry()

    with pytest.raises(KeyError, match="Unknown agent tool"):
        registry.get("missing_tool")

def test_get_tool_risk():
    registry = create_registry()

    assert registry.get_tool_risk("search_knowledge") == ToolRisk.READ

def test_openai_tool_schema():
    registry = create_registry()

    tools = registry.get_openai_tools()

    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "search_knowledge"
    assert "parameters" in tools[0]["function"]
    assert "query" in tools[0]["function"]["parameters"]["properties"]

@pytest.mark.asyncio
async def test_execute_sync_tool_success():
    registry = create_registry()

    result = await registry.execute(
        "search_knowledge",
        {"query": "customer revenue", "limit": 3},
    )

    assert result.success is True
    assert result.tool_name == "search_knowledge"
    assert result.data["query"] == "customer revenue"
    assert result.data["limit"] == 3
    assert result.error is None

@pytest.mark.asyncio
async def test_execute_tool_with_json_string():
    registry = create_registry()

    result = await registry.execute(
        "search_knowledge",
        '{"query": "sales report", "limit": 4}',
    )

    assert result.success is True
    assert result.data["query"] == "sales report"

@pytest.mark.asyncio
async def test_execute_async_tool_success():
    registry = create_registry(handler=async_search_tool)

    result = await registry.execute(
        "search_knowledge",
        {"query": "customer data"},
    )

    assert result.success is True
    assert result.data["execution"] == "async"

@pytest.mark.asyncio
async def test_execute_invalid_json():
    registry = create_registry()

    result = await registry.execute(
        "search_knowledge",
        "{invalid json}",
    )

    assert result.success is False
    assert "valid JSON" in result.error

@pytest.mark.asyncio
async def test_execute_non_object_arguments():
    registry = create_registry()

    result = await registry.execute(
        "search_knowledge",
        ["customer revenue"],
    )

    assert result.success is False
    assert "JSON object" in result.error

@pytest.mark.asyncio
async def test_execute_invalid_input_rejected():
    registry = create_registry()

    result = await registry.execute(
        "search_knowledge",
        {"query": "x", "limit": 5},
    )

    assert result.success is False
    assert "Invalid tool arguments" in result.error

@pytest.mark.asyncio
async def test_execute_unknown_tool():
    registry = ToolRegistry()

    result = await registry.execute(
        "missing_tool",
        {"query": "customer data"},
    )

    assert result.success is False
    assert "Unknown tool" in result.error

@pytest.mark.asyncio
async def test_execute_handler_exception_handled():
    def failing_handler(query: str, limit: int = 5):
        raise RuntimeError("Internal database failure")

    registry = create_registry(handler=failing_handler)

    result = await registry.execute(
        "search_knowledge",
        {"query": "customer data"},
    )

    assert result.success is False
    assert result.error == (
        "Tool execution failed. Check the application logs."
    )

@pytest.mark.asyncio
async def test_execute_non_serializable_result_handled():
    def invalid_result_handler(query: str, limit: int = 5):
        return {"invalid": float("nan")}

    registry = create_registry(handler=invalid_result_handler)

    result = await registry.execute(
        "search_knowledge",
        {"query": "customer data"},
    )

    assert result.success is False
    assert "Tool execution failed" in result.error