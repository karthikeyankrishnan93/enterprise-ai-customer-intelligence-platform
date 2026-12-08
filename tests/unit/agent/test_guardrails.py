import pytest

from rovika.agent.guardrails import check_output


def test_approval_action_uuid_is_not_mistaken_for_card_number():
    output = (
        "This action requires human approval. Approval request ID: "
        "act_e6ce7b9b99784d8480313961060ce981. "
        "The action has not been executed."
    )
    safe, result = check_output(output)
    assert safe is True
    assert result == output


@pytest.mark.parametrize("sensitive_value", [
    "9876543210",
    "user@example.com",
    "4111111111111111",
])
def test_real_pii_is_still_blocked(sensitive_value):
    safe, message = check_output(f"Sensitive value: {sensitive_value}")
    assert safe is False
    assert "sensitive information" in message
