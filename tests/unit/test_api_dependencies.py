"""Unit tests for API authentication dependencies."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import SecretStr

from rovika.api import dependencies


def test_reviewer_authentication_accepts_valid_key(monkeypatch):
    monkeypatch.setattr(
        dependencies,
        "get_settings",
        lambda: SimpleNamespace(
            reviewer_api_key=SecretStr("test-reviewer-key")
        ),
    )

    dependencies.require_reviewer_api_key("test-reviewer-key")


def test_reviewer_authentication_rejects_invalid_key(monkeypatch):
    monkeypatch.setattr(
        dependencies,
        "get_settings",
        lambda: SimpleNamespace(
            reviewer_api_key=SecretStr("test-reviewer-key")
        ),
    )

    with pytest.raises(HTTPException) as exc_info:
        dependencies.require_reviewer_api_key("wrong-key")

    assert exc_info.value.status_code == 401


def test_reviewer_authentication_rejects_missing_key(monkeypatch):
    monkeypatch.setattr(
        dependencies,
        "get_settings",
        lambda: SimpleNamespace(
            reviewer_api_key=SecretStr("test-reviewer-key")
        ),
    )

    with pytest.raises(HTTPException) as exc_info:
        dependencies.require_reviewer_api_key(None)

    assert exc_info.value.status_code == 401


def test_reviewer_authentication_rejects_unconfigured_key(monkeypatch):
    monkeypatch.setattr(
        dependencies,
        "get_settings",
        lambda: SimpleNamespace(
            reviewer_api_key=SecretStr("")
        ),
    )

    with pytest.raises(HTTPException) as exc_info:
        dependencies.require_reviewer_api_key("test-reviewer-key")

    assert exc_info.value.status_code == 503