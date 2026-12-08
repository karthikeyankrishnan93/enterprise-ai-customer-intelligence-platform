from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rovika.agent import memory_service
from rovika.agent.memory_service import (
    AgentMemoryError,
    AgentMemoryService,
)


@pytest.fixture
def memory(monkeypatch):
    settings = SimpleNamespace(
        qdrant_collection_name="rovika_knowledge_base",
        embedding_dimension=384,
    )
    monkeypatch.setattr(memory_service, "get_settings", lambda: settings)
    monkeypatch.setattr(
        AgentMemoryService,
        "ensure_collection",
        lambda self: None,
    )

    embedding = MagicMock()
    embedding.embed_text.return_value = [0.1] * 384

    qdrant = MagicMock()
    qdrant.client = MagicMock()
    qdrant.client.scroll.return_value = ([], None)

    return AgentMemoryService(
        embedding_service=embedding,
        qdrant_service=qdrant,
    )


def test_short_term_memory_stores_messages(memory):
    memory.add_message("session-1", "user", "Show sales")
    memory.add_message("session-1", "assistant", "Here are sales")

    messages = memory.get_recent_messages("session-1")

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["content"] == "Here are sales"


def test_short_term_memory_sliding_window(memory):
    memory = AgentMemoryService(
        embedding_service=memory.embedding_service,
        qdrant_service=memory.qdrant_service,
        short_term_limit=3,
    )

    for index in range(5):
        memory.add_message("session-1", "user", f"Message {index}")

    messages = memory.get_recent_messages("session-1")

    assert len(messages) == 3
    assert messages[0]["content"] == "Message 2"
    assert messages[-1]["content"] == "Message 4"


def test_memory_is_isolated_between_sessions(memory):
    memory.add_message("session-1", "user", "Sales question")
    memory.add_message("session-2", "user", "Customer question")

    assert len(memory.get_recent_messages("session-1")) == 1
    assert memory.get_recent_messages("session-1")[0]["content"] == (
        "Sales question"
    )


def test_clear_short_term_memory(memory):
    memory.add_message("session-1", "user", "Hello")

    memory.clear("session-1")

    assert memory.get_recent_messages("session-1") == []


def test_add_message_rejects_invalid_role(memory):
    with pytest.raises(ValueError):
        memory.add_message("session-1", "system", "Invalid role")


def test_add_message_rejects_empty_content(memory):
    with pytest.raises(ValueError):
        memory.add_message("session-1", "user", "  ")


def test_store_fact_persists_to_qdrant(memory):
    point_id = memory.store_fact(
        "user-1",
        "Customer prefers monthly sales reports",
    )

    assert isinstance(point_id, str)
    memory.qdrant_service.client.upsert.assert_called_once()

    call_kwargs = memory.qdrant_service.client.upsert.call_args.kwargs
    assert call_kwargs["collection_name"] == (
        "rovika_knowledge_base_agent_memory"
    )

    payload = call_kwargs["points"][0].payload
    assert payload["user_id"] == "user-1"
    assert payload["fact"] == "Customer prefers monthly sales reports"
    assert "expires_at" in payload


def test_retrieve_facts_returns_matching_facts(memory):
    memory.qdrant_service.client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                payload={"fact": "Customer prefers monthly reports"}
            ),
            SimpleNamespace(
                payload={"fact": "Revenue increased last quarter"}
            ),
        ]
    )

    facts = memory.retrieve_facts(
        "user-1",
        "What reports does the customer prefer?",
    )

    assert len(facts) == 2
    assert "Customer prefers monthly reports" in facts

    kwargs = memory.qdrant_service.client.query_points.call_args.kwargs
    assert kwargs["collection_name"] == (
        "rovika_knowledge_base_agent_memory"
    )
    assert kwargs["limit"] == 3


def test_store_fact_rejects_empty_fact(memory):
    with pytest.raises(ValueError):
        memory.store_fact("user-1", " ")


def test_retrieve_facts_rejects_invalid_top_k(memory):
    with pytest.raises(ValueError):
        memory.retrieve_facts("user-1", "sales", top_k=0)


def test_store_fact_wraps_qdrant_errors(memory):
    memory.qdrant_service.client.upsert.side_effect = RuntimeError(
        "Qdrant unavailable"
    )

    with pytest.raises(AgentMemoryError):
        memory.store_fact("user-1", "Customer prefers monthly reports")