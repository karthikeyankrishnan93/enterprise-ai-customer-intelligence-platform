"""Unit tests for the RAG generation service."""

import json
import pytest
from rovika.rag.generation_service import (
    FALLBACK_ANSWER,
    RAGGenerationError,
    RAGGenerationService,
)

class FakeLLMClient:
    """Mock Groq LLM client for isolated unit tests."""

    def __init__(self, response=None):
        self.response = response or json.dumps(
            {
                "answer": (
                    "Employees must protect customer information "
                    "and maintain data confidentiality."
                ),
                "citations": [
                    {
                        "source": "company_policy.txt",
                        "page": None,
                    }
                ],
            }
        )
        self.received_arguments = None
        self.should_fail = False

    async def generate(
        self,
        system_prompt,
        user_prompt,
        temperature=0.2,
        top_p=0.9,
        max_tokens=2000,
    ):
        self.received_arguments = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        if self.should_fail:
            raise RuntimeError("Simulated LLM failure")

        return self.response

@pytest.fixture
def retrieval_results():
    """Provide representative retrieved document chunks."""

    return [
        {
            "text": (
                "Employees must protect customer information "
                "and maintain data confidentiality."
            ),
            "metadata": {
                "source_file": "company_policy.txt",
                "page_number": None,
            },
            "score": 0.91,
        },
        {
            "text": (
                "Customer records must only be accessed "
                "for authorized business purposes."
            ),
            "metadata": {
                "source_file": "company_policy.txt",
                "page_number": None,
            },
            "score": 0.87,
        },
    ]

@pytest.fixture
def service():
    """Create the generation service with a fake LLM client."""

    llm_client = FakeLLMClient()

    generation_service = RAGGenerationService(
        llm_client=llm_client,
    )

    return generation_service, llm_client

async def test_service_initialization(service):
    """Service should initialize with expected configuration."""

    generation_service, _ = service

    assert generation_service.max_context_chunks == 5
    assert generation_service.max_output_tokens == 1000

async def test_successful_grounded_answer(service, retrieval_results):
    """A valid answer with a known citation should be returned."""

    generation_service, _ = service

    result = await generation_service.generate_answer(
        "How should employees protect customer information?",
        retrieval_results,
    )

    assert "data confidentiality" in result["answer"]
    assert result["query"] == (
        "How should employees protect customer information?"
    )
    assert result["citations"] == [
        {
            "source": "company_policy.txt",
            "page": None,
        }
    ]

async def test_llm_receives_question_and_document_context(
    service,
    retrieval_results,
):
    """The LLM prompt should contain the question and retrieved text."""

    generation_service, llm_client = service

    await generation_service.generate_answer(
        "How should customer records be accessed?",
        retrieval_results,
    )

    prompt = llm_client.received_arguments["user_prompt"]

    assert "How should customer records be accessed?" in prompt
    assert "authorized business purposes" in prompt
    assert "company_policy.txt" in prompt

async def test_generation_uses_zero_temperature(
    service,
    retrieval_results,
):
    """Grounded policy generation should use deterministic settings."""

    generation_service, llm_client = service

    await generation_service.generate_answer(
        "Explain the policy.",
        retrieval_results,
    )

    assert llm_client.received_arguments["temperature"] == 0.0

async def test_empty_retrieval_returns_fallback(service):
    """No retrieved documents should return fallback without LLM."""

    generation_service, llm_client = service

    result = await generation_service.generate_answer(
        "What is the annual employee bonus?",
        [],
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []
    assert llm_client.received_arguments is None

@pytest.mark.parametrize(
    "query",
    [
        "",
        " ",
        None,
        123,
    ],
)
async def test_invalid_query_is_rejected(
    service,
    retrieval_results,
    query,
):
    """Invalid questions should be rejected."""

    generation_service, _ = service

    with pytest.raises(
        RAGGenerationError,
        match="Query must be a non-empty string",
    ):
        await generation_service.generate_answer(
            query,
            retrieval_results,
        )

@pytest.mark.parametrize(
    "retrieval_results",
    [
        None,
        "invalid",
        {},
    ],
)
async def test_invalid_retrieval_input_is_rejected(
    service,
    retrieval_results,
):
    """Retrieval results must be supplied as a list."""

    generation_service, _ = service

    with pytest.raises(
        RAGGenerationError,
        match="Retrieval results must be provided as a list",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

@pytest.mark.parametrize(
    "invalid_result, expected_message",
    [
        (None, "must be a dictionary"),
        ("invalid", "must be a dictionary"),
        ({}, "has invalid text"),
    ],
)
async def test_invalid_document_chunk_is_rejected(
    service,
    invalid_result,
    expected_message,
):
    """Each retrieved chunk must have a valid structure."""

    generation_service, _ = service

    with pytest.raises(
        RAGGenerationError,
        match=expected_message,
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            [invalid_result],
        )

@pytest.mark.parametrize(
    "invalid_text",
    [
        None,
        "",
        " ",
        123,
    ],
)
async def test_invalid_document_text_is_rejected(
    service,
    invalid_text,
):
    """Document text must be a non-empty string."""

    generation_service, _ = service

    documents = [
        {
            "text": invalid_text,
            "metadata": {
                "source_file": "company_policy.txt",
                "page_number": None,
            },
        }
    ]

    with pytest.raises(
        RAGGenerationError,
        match="has invalid text",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            documents,
        )

@pytest.mark.parametrize(
    "metadata",
    [
        None,
        "invalid",
        [],
    ],
)
async def test_invalid_document_metadata_is_rejected(
    service,
    metadata,
):
    """Document metadata must be a dictionary."""

    generation_service, _ = service

    documents = [
        {
            "text": "Company policy text.",
            "metadata": metadata,
        }
    ]

    with pytest.raises(
        RAGGenerationError,
        match="has invalid metadata",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            documents,
        )

@pytest.mark.parametrize(
    "source_file",
    [
        None,
        "",
        " ",
        123,
    ],
)
async def test_missing_or_invalid_source_is_rejected(
    service,
    source_file,
):
    """A retrieved document must contain a valid source filename."""

    generation_service, _ = service

    documents = [
        {
            "text": "Company policy text.",
            "metadata": {
                "source_file": source_file,
                "page_number": None,
            },
        }
    ]

    with pytest.raises(
        RAGGenerationError,
        match="no valid source filename",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            documents,
        )

@pytest.mark.parametrize(
    "page_number",
    [
        0,
        -1,
        1.5,
        True,
        "1",
    ],
)
async def test_invalid_page_number_is_rejected(
    service,
    page_number,
):
    """Page numbers must be positive integers or None."""

    generation_service, _ = service

    documents = [
        {
            "text": "Company policy text.",
            "metadata": {
                "source_file": "company_policy.pdf",
                "page_number": page_number,
            },
        }
    ]

    with pytest.raises(
        RAGGenerationError,
        match="invalid page number",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            documents,
        )

async def test_invalid_json_response_is_rejected(retrieval_results):
    """Malformed LLM JSON must not be accepted."""

    llm_client = FakeLLMClient(response="not valid json")

    generation_service = RAGGenerationService(
        llm_client=llm_client
    )

    with pytest.raises(
        RAGGenerationError,
        match="invalid JSON response",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

async def test_non_object_json_response_is_rejected(retrieval_results):
    """LLM response must be a JSON object."""

    llm_client = FakeLLMClient(response=json.dumps(["invalid"]))

    generation_service = RAGGenerationService(
        llm_client=llm_client
    )

    with pytest.raises(
        RAGGenerationError,
        match="must be a JSON object",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

@pytest.mark.parametrize(
    "response",
    [
        {},
        {"answer": "", "citations": []},
        {"answer": 123, "citations": []},
    ],
)
async def test_invalid_answer_field_is_rejected(
    retrieval_results,
    response,
):
    """Answer field must be a non-empty string."""

    generation_service = RAGGenerationService(
        llm_client=FakeLLMClient(response=json.dumps(response))
    )

    with pytest.raises(
        RAGGenerationError,
        match="invalid answer",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

async def test_invalid_citations_field_is_rejected(retrieval_results):
    """Citations must be a list."""

    response = {
        "answer": "Employees must protect customer information.",
        "citations": "company_policy.txt",
    }

    generation_service = RAGGenerationService(
        llm_client=FakeLLMClient(response=json.dumps(response))
    )

    with pytest.raises(
        RAGGenerationError,
        match="invalid citations",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

async def test_fabricated_citation_is_rejected(retrieval_results):
    """The LLM must not cite an unknown document."""

    response = {
        "answer": "Employees must protect customer information.",
        "citations": [
            {
                "source": "fake_policy.txt",
                "page": None,
            }
        ],
    }

    generation_service = RAGGenerationService(
        llm_client=FakeLLMClient(response=json.dumps(response))
    )

    with pytest.raises(
        RAGGenerationError,
        match="not present in the retrieved documents",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

async def test_fabricated_page_number_is_rejected(retrieval_results):
    """Citations must use the page number in retrieved metadata."""

    response = {
        "answer": "Employees must protect customer information.",
        "citations": [
            {
                "source": "company_policy.txt",
                "page": 5,
            }
        ],
    }

    generation_service = RAGGenerationService(
        llm_client=FakeLLMClient(response=json.dumps(response))
    )

    with pytest.raises(
        RAGGenerationError,
        match="not present in the retrieved documents",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

async def test_answer_without_citations_is_rejected(retrieval_results):
    """A non-fallback answer must contain a valid citation."""

    response = {
        "answer": "Employees must protect customer information.",
        "citations": [],
    }

    generation_service = RAGGenerationService(
        llm_client=FakeLLMClient(response=json.dumps(response))
    )

    with pytest.raises(
        RAGGenerationError,
        match="must contain at least one citation",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

async def test_fallback_response_has_no_citations(retrieval_results):
    """Fallback answer must return an empty citation list."""

    response = {
        "answer": FALLBACK_ANSWER,
        "citations": [],
    }

    generation_service = RAGGenerationService(
        llm_client=FakeLLMClient(response=json.dumps(response))
    )

    result = await generation_service.generate_answer(
        "What is the employee annual bonus?",
        retrieval_results,
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["citations"] == []

async def test_fallback_with_citations_is_rejected(retrieval_results):
    """Fallback answer must not contain citations."""

    response = {
        "answer": FALLBACK_ANSWER,
        "citations": [
            {
                "source": "company_policy.txt",
                "page": None,
            }
        ],
    }

    generation_service = RAGGenerationService(
        llm_client=FakeLLMClient(response=json.dumps(response))
    )

    with pytest.raises(
        RAGGenerationError,
        match="Fallback answers must not contain citations",
    ):
        await generation_service.generate_answer(
            "What is the employee annual bonus?",
            retrieval_results,
        )

async def test_llm_failure_is_handled(retrieval_results):
    """LLM failures should be wrapped in a generation error."""

    llm_client = FakeLLMClient()
    llm_client.should_fail = True

    generation_service = RAGGenerationService(
        llm_client=llm_client
    )

    with pytest.raises(
        RAGGenerationError,
        match="Unexpected error during answer generation",
    ):
        await generation_service.generate_answer(
            "Explain company policy",
            retrieval_results,
        )

async def test_maximum_context_chunks_is_respected(retrieval_results):
    """Only the configured number of chunks should enter the prompt."""

    llm_client = FakeLLMClient()

    generation_service = RAGGenerationService(
        llm_client=llm_client,
        max_context_chunks=1,
    )

    await generation_service.generate_answer(
        "Explain company policy",
        retrieval_results,
    )

    prompt = llm_client.received_arguments["user_prompt"]

    assert "DOCUMENT 1" in prompt
    assert "DOCUMENT 2" not in prompt

@pytest.mark.parametrize(
    "max_context_chunks",
    [
        0,
        -1,
        1.5,
        True,
    ],
)
async def test_invalid_max_context_chunks_is_rejected(
    max_context_chunks,
):
    """Maximum context chunks must be a positive integer."""

    with pytest.raises(
        ValueError,
        match="Maximum context chunks must be a positive integer",
    ):
        RAGGenerationService(
            llm_client=FakeLLMClient(),
            max_context_chunks=max_context_chunks,
        )

@pytest.mark.parametrize(
    "max_output_tokens",
    [
        0,
        -1,
        1.5,
        True,
    ],
)
async def test_invalid_max_output_tokens_is_rejected(
    max_output_tokens,
):
    """Maximum output tokens must be a positive integer."""

    with pytest.raises(
        ValueError,
        match="Maximum output tokens must be a positive integer",
    ):
        RAGGenerationService(
            llm_client=FakeLLMClient(),
            max_output_tokens=max_output_tokens,
        )