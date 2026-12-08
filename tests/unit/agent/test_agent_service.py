"""Unit tests for the Rovika ReAct Agent."""

from collections import deque

import pytest
from pydantic import BaseModel

from rovika.agent.agent_service import (
    AgentExecutionError,
    ReActAgent,
)
from rovika.agent.llm_client import (
    AgentLLMResponse,
    AgentToolCall,
)
from rovika.agent.tool_registry import ToolRegistry, ToolRisk


class LookupInput(BaseModel):
    query: str


def lookup_handler(query: str) -> dict:
    return {"result": f"Found information about {query}"}


class FakeLLMClient:
    """Mock LLM client returning predefined responses."""

    def __init__(self, responses):
        self.responses = deque(responses)
        self.requests = []

    async def complete(self, **kwargs):
        self.requests.append(kwargs)

        if not self.responses:
            raise RuntimeError("No mock LLM response available.")

        return self.responses.popleft()


def make_response(
    content=None,
    tool_calls=None,
    total_tokens=10,
):
    return AgentLLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        prompt_tokens=5,
        completion_tokens=5,
        total_tokens=total_tokens,
        finish_reason="tool_calls" if tool_calls else "stop",
    )


def make_tool_call(
    name="lookup_information",
    arguments='{"query": "revenue"}',
    call_id="call_123",
):
    return AgentToolCall(
        call_id=call_id,
        name=name,
        arguments=arguments,
    )


def create_registry(handler=lookup_handler):
    registry = ToolRegistry()

    registry.register(
        name="lookup_information",
        description="Look up business information.",
        input_model=LookupInput,
        handler=handler,
        risk=ToolRisk.READ,
    )

    return registry


def create_agent(
    responses,
    *,
    max_steps=15,
    handler=lookup_handler,
):
    llm = FakeLLMClient(responses)

    agent = ReActAgent(
        llm_client=llm,
        tool_registry=create_registry(handler),
        max_steps=max_steps,
    )

    return agent, llm


def test_agent_initialization():
    agent, _ = create_agent(
        [make_response(content="Hello")]
    )

    assert agent.max_steps == 15
    assert agent.system_prompt


@pytest.mark.parametrize("max_steps", [0, -1])
def test_invalid_max_steps_rejected(max_steps):
    with pytest.raises(ValueError, match="max_steps"):
        ReActAgent(
            llm_client=FakeLLMClient([]),
            tool_registry=ToolRegistry(),
            max_steps=max_steps,
        )


def test_empty_system_prompt_rejected():
    with pytest.raises(ValueError, match="system_prompt"):
        ReActAgent(
            llm_client=FakeLLMClient([]),
            tool_registry=ToolRegistry(),
            system_prompt=" ",
        )


@pytest.mark.asyncio
async def test_empty_query_rejected():
    agent, _ = create_agent([])

    with pytest.raises(ValueError, match="non-empty"):
        await agent.run("   ")


@pytest.mark.asyncio
async def test_final_answer_without_tool_call():
    agent, llm = create_agent(
        [make_response(content="Total revenue is 50000.")]
    )

    result = await agent.run("What is the revenue?")

    assert result.success is True
    assert result.answer == "Total revenue is 50000."
    assert result.total_steps == 0
    assert result.total_tokens == 10
    assert result.status == "completed"
    assert result.tool_calls == []
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_single_tool_call_then_final_answer():
    agent, llm = create_agent(
        [
            make_response(
                tool_calls=[make_tool_call()]
            ),
            make_response(
                content="I found the revenue information."
            ),
        ]
    )

    result = await agent.run("Find revenue information.")

    assert result.success is True
    assert result.answer == "I found the revenue information."
    assert result.total_steps == 1
    assert result.total_tokens == 20
    assert result.status == "completed"

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["tool_name"] == "lookup_information"
    assert result.tool_calls[0]["success"] is True

    # Verify that the tool observation is returned to the LLM.
    second_request_messages = llm.requests[1]["messages"]

    tool_messages = [
        message
        for message in second_request_messages
        if message["role"] == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_123"
    assert "Found information about revenue" in tool_messages[0]["content"]


@pytest.mark.asyncio
async def test_multiple_tool_calls():
    agent, _ = create_agent(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        arguments='{"query": "revenue"}',
                        call_id="call_1",
                    ),
                    make_tool_call(
                        arguments='{"query": "customers"}',
                        call_id="call_2",
                    ),
                ]
            ),
            make_response(content="Both lookups completed."),
        ]
    )

    result = await agent.run("Find revenue and customer information.")

    assert result.success is True
    assert result.total_steps == 2
    assert len(result.tool_calls) == 2
    assert all(item["success"] for item in result.tool_calls)


@pytest.mark.asyncio
async def test_tool_execution_failure_is_returned_to_llm():
    def failing_handler(query: str):
        raise RuntimeError("Database connection details")

    agent, llm = create_agent(
        [
            make_response(
                tool_calls=[make_tool_call()]
            ),
            make_response(content="I could not retrieve the information."),
        ],
        handler=failing_handler,
    )

    result = await agent.run("Find customer information.")

    assert result.success is True
    assert result.total_steps == 1
    assert result.tool_calls[0]["success"] is False

    observation = llm.requests[1]["messages"][-1]

    assert observation["role"] == "tool"
    assert "Tool execution failed" in observation["content"]
    assert "Database connection details" not in observation["content"]


@pytest.mark.asyncio
async def test_invalid_tool_arguments_are_handled():
    agent, llm = create_agent(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        arguments='{"unexpected": "value"}'
                    )
                ]
            ),
            make_response(content="The lookup input was invalid."),
        ]
    )

    result = await agent.run("Find revenue.")

    assert result.success is True
    assert result.tool_calls[0]["success"] is False

    observation = llm.requests[1]["messages"][-1]
    assert "Invalid tool arguments" in observation["content"]


@pytest.mark.asyncio
async def test_maximum_step_limit_enforced():
    agent, llm = create_agent(
        [
            make_response(
                tool_calls=[make_tool_call()]
            )
        ],
        max_steps=1,
    )

    result = await agent.run("Find revenue.")

    assert result.success is False
    assert result.status == "max_steps_reached"
    assert result.total_steps == 1
    assert len(result.tool_calls) == 1
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_empty_final_answer_rejected():
    agent, _ = create_agent(
        [make_response(content="   ")]
    )

    with pytest.raises(
        AgentExecutionError,
        match="empty final response",
    ):
        await agent.run("Find revenue.")


@pytest.mark.asyncio
async def test_token_usage_accumulated_across_steps():
    agent, _ = create_agent(
        [
            make_response(
                tool_calls=[make_tool_call()],
                total_tokens=100,
            ),
            make_response(
                content="Final answer.",
                total_tokens=50,
            ),
        ]
    )

    result = await agent.run("Find revenue.")

    assert result.total_tokens == 150


@pytest.mark.asyncio
async def test_system_and_user_messages_are_sent():
    agent, llm = create_agent(
        [make_response(content="Completed.")]
    )

    await agent.run("Check customer revenue.")

    messages = llm.requests[0]["messages"]

    assert messages[0]["role"] == "system"
    assert "Rovika Technologies" in messages[0]["content"]

    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "Check customer revenue."


@pytest.mark.asyncio
async def test_registered_tools_are_passed_to_llm():
    agent, llm = create_agent(
        [make_response(content="Completed.")]
    )

    await agent.run("Check revenue.")

    tools = llm.requests[0]["tools"]

    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "lookup_information"