"""Tests for document analyzer."""

import asyncio
import json
import pytest
from rovika.document_analysis.analyzer import (
    DocumentAnalyzer,
    DocumentAnalysisError,
)
from rovika.document_analysis.llm_client import LLMClientError
from rovika.document_analysis.schemas import DocumentAnalysisRequest

class MockLLMClient:
    """Mock LLM client for testing."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.last_request = None

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 2000,
    ) -> str:
        """Return a mock response."""

        self.last_request = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        return self.response

    async def close(self) -> None:
        """Close mock client."""
        pass

class FailingLLMClient:
    """Mock an LLM client that raises an error."""

    async def generate(self, **kwargs) -> str:
        """Raise a simulated API error."""

        raise LLMClientError("Simulated API failure")

    async def close(self) -> None:
        """Close mock client."""
        pass

class MockDocumentLoader:
    """Mock document loader for testing."""

    def __init__(self, document_text: str) -> None:
        self.document_text = document_text
        self.loaded_file_path = None

    def load_file(self, file_path: str) -> dict:
        """Return mock document content."""

        self.loaded_file_path = file_path

        return {
            "text": self.document_text,
            "file_name": "sample_resume.txt",
            "page_count": 1,
        }

class FailingDocumentLoader:
    """Mock a document loader that raises an error."""

    def load_file(self, file_path: str) -> dict:
        """Raise a simulated file loading error."""

        raise OSError("Simulated file loading failure")

def get_valid_response() -> str:
    """Return valid document analysis JSON."""

    response = {
        "document_type": "resume",
        "extracted_attributes": {
            "candidate_name": "Arun Kumar",
            "experience": 3,
        },
        "candidate_attributes": {
            "full_name": "Arun Kumar",
            "email": "arun@example.com",
            "years_of_experience": 3,
            "skills": ["Python", "SQL", "FastAPI"],
            "education": ["B.Sc Computer Science"],
            "certifications": [],
        },
        "target_job_title": "Python Developer",
        "suitability_score": 85,
        "strengths": [
            "Three years of Python experience",
            "Knowledge of SQL and FastAPI",
        ],
        "gaps": [
            "No certifications mentioned",
        ],
        "reasoning": (
            "The candidate has relevant Python development experience "
            "and technical skills for the target role."
        ),
    }

    return json.dumps(response)

def create_request() -> DocumentAnalysisRequest:
    """Create a valid analysis request."""

    return DocumentAnalysisRequest(
        document_text=(
            "Arun Kumar is a Python developer with 3 years of experience. "
            "He has skills in Python, SQL and FastAPI."
        ),
        target_job_title="Python Developer",
    )

def test_analyzer_returns_valid_result() -> None:
    """Test successful document analysis."""

    mock_client = MockLLMClient(get_valid_response())
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    result = asyncio.run(analyzer.analyze(create_request()))

    assert result.document_type == "resume"
    assert result.candidate_attributes.full_name == "Arun Kumar"
    assert result.suitability_score == 85
    assert "Python" in result.candidate_attributes.skills
    assert result.target_job_title == "Python Developer"

def test_analyzer_builds_llm_request() -> None:
    """Test prompt and generation settings."""

    mock_client = MockLLMClient(get_valid_response())
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    request = DocumentAnalysisRequest(
        document_text=(
            "Arun Kumar is a Python developer with 3 years of experience."
        ),
        target_job_title="Python Developer",
        temperature=0.3,
        top_p=0.8,
    )

    asyncio.run(analyzer.analyze(request))

    assert mock_client.last_request is not None
    assert "Python Developer" in mock_client.last_request["user_prompt"]
    assert mock_client.last_request["temperature"] == 0.3
    assert mock_client.last_request["top_p"] == 0.8
    assert "Few-shot examples" in mock_client.last_request["user_prompt"]

def test_analyzer_rejects_invalid_json() -> None:
    """Test invalid JSON response handling."""

    mock_client = MockLLMClient("This is not valid JSON")
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    with pytest.raises(DocumentAnalysisError):
        asyncio.run(analyzer.analyze(create_request()))

def test_analyzer_rejects_invalid_schema() -> None:
    """Test invalid response schema handling."""

    invalid_response = json.dumps(
        {
            "document_type": "resume",
            "suitability_score": 150,
            "reasoning": "This candidate has relevant experience.",
        }
    )

    mock_client = MockLLMClient(invalid_response)
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    with pytest.raises(DocumentAnalysisError):
        asyncio.run(analyzer.analyze(create_request()))

def test_analyzer_rejects_empty_response() -> None:
    """Test empty LLM response handling."""

    mock_client = MockLLMClient("")
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    with pytest.raises(DocumentAnalysisError):
        asyncio.run(analyzer.analyze(create_request()))

def test_analyzer_uses_target_job_title_fallback() -> None:
    """Use the requested job title when the response omits it."""

    response = json.loads(get_valid_response())
    response["target_job_title"] = None

    mock_client = MockLLMClient(json.dumps(response))
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    result = asyncio.run(analyzer.analyze(create_request()))

    assert result.target_job_title == "Python Developer"

def test_analyzer_passes_job_description() -> None:
    """Include the job description in the LLM prompt."""

    mock_client = MockLLMClient(get_valid_response())
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    request = DocumentAnalysisRequest(
        document_text=(
            "Arun Kumar is a Python developer with 3 years of experience."
        ),
        target_job_title="Python Developer",
        job_description="Requires Python, SQL and API development.",
    )

    asyncio.run(analyzer.analyze(request))

    assert mock_client.last_request is not None
    assert (
        "Requires Python, SQL and API development."
        in mock_client.last_request["user_prompt"]
    )

def test_analyzer_rejects_wrong_request_type() -> None:
    """Reject inputs that are not analysis request objects."""

    analyzer = DocumentAnalyzer(
        llm_client=MockLLMClient(get_valid_response())
    )

    with pytest.raises(TypeError, match="DocumentAnalysisRequest"):
        asyncio.run(analyzer.analyze("invalid request"))

def test_analyzer_handles_llm_client_error() -> None:
    """Convert LLM client failures into analysis errors."""

    analyzer = DocumentAnalyzer(llm_client=FailingLLMClient())

    with pytest.raises(DocumentAnalysisError, match="Unable to analyze"):
        asyncio.run(analyzer.analyze(create_request()))

def test_analyzer_rejects_non_object_json() -> None:
    """Reject valid JSON that is not an object."""

    mock_client = MockLLMClient(
        json.dumps(["invalid", "response"])
    )
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    with pytest.raises(DocumentAnalysisError, match="JSON object"):
        asyncio.run(analyzer.analyze(create_request()))

def test_analyzer_handles_evaluation_document() -> None:
    """Accept an employee evaluation document response."""

    response = {
        "document_type": "evaluation",
        "extracted_attributes": {
            "employee_name": "Arun Kumar",
            "rating": "Exceeds Expectations",
        },
        "candidate_attributes": None,
        "target_job_title": None,
        "suitability_score": 80,
        "strengths": ["Strong technical performance"],
        "gaps": ["Needs leadership experience"],
        "reasoning": (
            "The evaluation document reports strong technical "
            "performance and identifies a leadership development gap."
        ),
    }

    mock_client = MockLLMClient(json.dumps(response))
    analyzer = DocumentAnalyzer(llm_client=mock_client)

    result = asyncio.run(analyzer.analyze(create_request()))

    assert result.document_type == "evaluation"
    assert result.suitability_score == 80
    assert result.candidate_attributes is None

def test_analyzer_analyzes_file_successfully() -> None:
    """Test successful file loading and analysis."""

    document_text = (
        "Arun Kumar is a Python developer with 3 years of experience. "
        "He has skills in Python, SQL and FastAPI."
    )

    mock_client = MockLLMClient(get_valid_response())
    mock_loader = MockDocumentLoader(document_text)

    analyzer = DocumentAnalyzer(
        llm_client=mock_client,
        document_loader=mock_loader,
    )

    result = asyncio.run(
        analyzer.analyze_file("data/sample_resume.txt")
    )

    assert result.document_type == "resume"
    assert result.candidate_attributes.full_name == "Arun Kumar"
    assert result.suitability_score == 85
    assert mock_loader.loaded_file_path == "data/sample_resume.txt"

def test_analyzer_file_passes_analysis_parameters() -> None:
    """Test file analysis parameter forwarding."""

    document_text = (
        "Arun Kumar is a Python developer with 3 years of experience. "
        "He has skills in Python, SQL and FastAPI."
    )

    mock_client = MockLLMClient(get_valid_response())
    mock_loader = MockDocumentLoader(document_text)

    analyzer = DocumentAnalyzer(
        llm_client=mock_client,
        document_loader=mock_loader,
    )

    asyncio.run(
        analyzer.analyze_file(
            file_path="data/sample_resume.pdf",
            target_job_title="Python Developer",
            job_description="Requires Python and SQL experience.",
            temperature=0.4,
            top_p=0.85,
        )
    )

    assert mock_client.last_request is not None
    assert mock_client.last_request["temperature"] == 0.4
    assert mock_client.last_request["top_p"] == 0.85
    assert "Python Developer" in mock_client.last_request["user_prompt"]
    assert (
        "Requires Python and SQL experience."
        in mock_client.last_request["user_prompt"]
    )

def test_analyzer_handles_file_loading_error() -> None:
    """Convert document loading failures into analysis errors."""

    analyzer = DocumentAnalyzer(
        llm_client=MockLLMClient(get_valid_response()),
        document_loader=FailingDocumentLoader(),
    )

    with pytest.raises(
        DocumentAnalysisError,
        match="Unable to process",
    ):
        asyncio.run(
            analyzer.analyze_file("data/missing_resume.pdf")
        )

def test_analyzer_rejects_invalid_file_analysis_parameters() -> None:
    """Reject invalid parameters supplied for file analysis."""

    document_text = (
        "Arun Kumar is a Python developer with 3 years of experience. "
        "He has skills in Python, SQL and FastAPI."
    )

    analyzer = DocumentAnalyzer(
        llm_client=MockLLMClient(get_valid_response()),
        document_loader=MockDocumentLoader(document_text),
    )

    with pytest.raises(DocumentAnalysisError):
        asyncio.run(
            analyzer.analyze_file(
                file_path="data/sample_resume.txt",
                temperature=3.0,
            )
        )