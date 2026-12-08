"""Integration tests for the document analysis API."""

import pytest
from fastapi.testclient import TestClient

from rovika.api.main import app
from rovika.api.routes import documents
from rovika.core.config import get_settings
from rovika.document_analysis.analyzer import DocumentAnalysisError
from rovika.document_analysis.schemas import DocumentAnalysis


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def headers():
    key = get_settings().api_key.get_secret_value()
    return {"x-api-key": key}


@pytest.fixture
def document_payload():
    return {
        "document_text": (
            "Resume of Arun Kumar. Data Analyst with four years "
            "of experience using Python, SQL and Power BI."
        ),
        "target_job_title": "Senior Data Analyst",
        "job_description": "Python, SQL and data analytics experience required.",
        "temperature": 0.2,
        "top_p": 0.9,
    }


def test_document_analysis_success(
    client,
    headers,
    document_payload,
    monkeypatch,
):
    class FakeAnalyzer:
        async def analyze(self, request):
            return DocumentAnalysis(
                document_type="resume",
                candidate_attributes={
                    "full_name": "Arun Kumar",
                    "skills": ["Python", "SQL", "Power BI"],
                    "years_of_experience": 4,
                },
                target_job_title="Senior Data Analyst",
                suitability_score=78,
                strengths=["Relevant technical skills"],
                gaps=["Limited senior-level experience"],
                reasoning="The candidate has relevant technical experience.",
            )

        async def close(self):
            pass

    monkeypatch.setattr(
        documents,
        "DocumentAnalyzer",
        FakeAnalyzer,
    )

    response = client.post(
        "/analyze/document",
        json=document_payload,
        headers=headers,
    )

    assert response.status_code == 200
    result = response.json()
    assert result["document_type"] == "resume"
    assert result["suitability_score"] == 78
    assert result["candidate_attributes"]["full_name"] == "Arun Kumar"


def test_document_analysis_handles_llm_failure(
    client,
    headers,
    document_payload,
    monkeypatch,
):
    class FakeAnalyzer:
        async def analyze(self, request):
            raise DocumentAnalysisError("Simulated LLM failure")

        async def close(self):
            pass

    monkeypatch.setattr(
        documents,
        "DocumentAnalyzer",
        FakeAnalyzer,
    )

    response = client.post(
        "/analyze/document",
        json=document_payload,
        headers=headers,
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Document analysis could not be completed."
    )
