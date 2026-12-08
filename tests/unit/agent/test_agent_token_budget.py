from collections import deque

import pytest

from rovika.agent.agent_service import ReActAgent
from rovika.agent.llm_client import AgentLLMResponse
from rovika.agent.tool_registry import ToolRegistry


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = deque(responses)
        self.requests = []

    async def complete(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.popleft()


def make_response(content="Test answer.", total_tokens=20):
    return AgentLLMResponse(
        content=content,
        tool_calls=[],
        prompt_tokens=total_tokens // 2,
        completion_tokens=total_tokens - total_tokens // 2,
        total_tokens=total_tokens,
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_agent_stops_when_token_budget_is_exceeded():
    llm = FakeLLMClient([
        make_response(total_tokens=60)
    ])

    agent = ReActAgent(
        llm_client=llm,
        tool_registry=ToolRegistry(),
        max_total_tokens=50,
    )

    result = await agent.run("Test token budget.")

    assert result.success is False
    assert result.status == "token_budget_exceeded"
    assert result.total_tokens == 60
    assert len(llm.requests) == 1
    assert llm.requests[0]["max_completion_tokens"] == 50


@pytest.mark.asyncio
async def test_agent_completes_within_token_budget():
    llm = FakeLLMClient([
        make_response(
            content="Budget test completed.",
            total_tokens=20,
        )
    ])

    agent = ReActAgent(
        llm_client=llm,
        tool_registry=ToolRegistry(),
        max_total_tokens=100,
    )

    result = await agent.run("Test normal completion.")

    assert result.success is True
    assert result.status == "completed"
    assert result.answer == "Budget test completed."
    assert result.total_tokens == 20
    assert len(llm.requests) == 1
    assert llm.requests[0]["max_completion_tokens"] == 100
