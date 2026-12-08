"""Security tests for ReAct Agent Human-in-the-Loop integration."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from rovika.agent.agent_service import ReActAgent
from rovika.agent.llm_client import AgentLLMResponse, AgentToolCall
from rovika.agent.tool_registry import ToolRegistry, ToolRisk


class ActionInput(BaseModel):
    customer_id: int


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = iter(responses)

    async def complete(self, **kwargs):
        return next(self.responses)


class FakeApprovalService:
    def __init__(self):
        self.requests = []

    async def request_approval(
        self,
        session,
        *,
        run_id,
        tool_name,
        arguments,
        requested_by,
    ):
        self.requests.append(
            {
                "session": session,
                "run_id": run_id,
                "tool_name": tool_name,
                "arguments": arguments,
                "requested_by": requested_by,
            }
        )

        return SimpleNamespace(
            success=True,
            action_id="act_test_123",
            status="pending",
            message="Action submitted for human approval.",
        )


def make_response(tool_calls):
    return AgentLLMResponse(
        content=None,
        tool_calls=tool_calls,
        prompt_tokens=5,
        completion_tokens=5,
        total_tokens=10,
        finish_reason="tool_calls",
    )


def make_call(name):
    return AgentToolCall(
        call_id="call_test",
        name=name,
        arguments='{"customer_id": 101}',
    )


def create_agent(risk, handler, approval_service=None):
    registry = ToolRegistry()

    registry.register(
        name="update_customer",
        description="Update a customer record.",
        input_model=ActionInput,
        handler=handler,
        risk=risk,
    )

    llm = FakeLLMClient(
        [make_response([make_call("update_customer")])]
    )

    agent = ReActAgent(
        llm_client=llm,
        tool_registry=registry,
        approval_service=approval_service,
    )

    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "risk",
    [ToolRisk.WRITE, ToolRisk.SEND_DELETE],
)
async def test_risky_tool_blocked_without_approval_context(risk):
    executed = []

    def handler(customer_id):
        executed.append(customer_id)
        return {"updated": True}

    agent = create_agent(risk, handler)

    result = await agent.run(
        "Update customer record."
    )

    assert result.success is False
    assert result.status == "approval_context_missing"
    assert executed == []
    assert result.pending_action_ids == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "risk",
    [ToolRisk.WRITE, ToolRisk.SEND_DELETE],
)
async def test_risky_tool_submitted_for_approval_not_executed(risk):
    executed = []

    def handler(customer_id):
        executed.append(customer_id)
        return {"updated": True}

    approval_service = FakeApprovalService()
    agent = create_agent(
        risk,
        handler,
        approval_service,
    )

    fake_session = object()

    result = await agent.run(
        "Update customer record.",
        session=fake_session,
        run_id="run_test_123",
        user_id="user_test_123",
    )

    assert result.success is True
    assert result.status == "approval_required"
    assert result.pending_action_ids == ["act_test_123"]
    assert executed == []

    assert len(approval_service.requests) == 1

    request = approval_service.requests[0]

    assert request["session"] is fake_session
    assert request["run_id"] == "run_test_123"
    assert request["tool_name"] == "update_customer"
    assert request["arguments"] == {"customer_id": 101}
    assert request["requested_by"] == "user_test_123"


@pytest.mark.asyncio
async def test_risky_tool_does_not_execute_when_approval_service_missing():
    executed = []

    def handler(customer_id):
        executed.append(customer_id)
        return {"updated": True}

    agent = create_agent(
        ToolRisk.WRITE,
        handler,
    )

    result = await agent.run(
        "Update customer record.",
        session=object(),
        run_id="run_test_123",
        user_id="user_test_123",
    )

    assert result.status == "approval_context_missing"
    assert executed == []


@pytest.mark.asyncio
async def test_agent_stops_after_first_approval_request():
    executed = []

    def handler(customer_id):
        executed.append(customer_id)
        return {"updated": True}

    approval_service = FakeApprovalService()
    agent = create_agent(
        ToolRisk.WRITE,
        handler,
        approval_service,
    )

    # The Agent must stop after the first risky action.
    # It must not continue to execute further tool calls.
    result = await agent.run(
        "Update customer record.",
        session=object(),
        run_id="run_test_123",
        user_id="user_test_123",
    )

    assert result.status == "approval_required"
    assert len(approval_service.requests) == 1
    assert executed == []