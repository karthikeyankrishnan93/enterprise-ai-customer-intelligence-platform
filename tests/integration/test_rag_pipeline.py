"""Live integration tests for the Rovika RAG pipeline."""

import os
import pytest
from dotenv import load_dotenv

from rovika.rag.generation_service import (
    FALLBACK_ANSWER,
    RAGGenerationService,
)
from rovika.rag.retrieval_service import RAGRetrievalService

# Load environment variables from the project .env file.
load_dotenv()

RUN_INTEGRATION_TESTS = (
    os.getenv("RUN_RAG_INTEGRATION_TESTS", "").strip().lower()
    == "true"
)

pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION_TESTS,
    reason="Set RUN_RAG_INTEGRATION_TESTS=true to run live RAG tests.",
)

@pytest.mark.asyncio
async def test_complete_rag_pipeline():
    """
    Verify the complete live RAG workflow.

    Flow:
        User query
        -> Embedding generation
        -> Qdrant semantic retrieval
        -> Groq answer generation
        -> Citation validation
    """

    query = "How should employees protect customer information?"

    retrieval_service = RAGRetrievalService()
    generation_service = RAGGenerationService()

    try:
        # Step 1: Retrieve relevant document chunks from Qdrant.
        retrieval_response = retrieval_service.search(
            query=query,
            limit=3,
        )

        assert isinstance(retrieval_response, dict)
        assert retrieval_response["query"] == query
        assert retrieval_response["result_count"] > 0

        retrieved_documents = retrieval_response["results"]

        # Verify that the expected smoke-test document was retrieved.
        source_files = {
            document["metadata"]["source_file"]
            for document in retrieved_documents
        }

        assert "smoke_test.txt" in source_files

        # Step 2: Generate an answer using the retrieved documents.
        answer_response = await generation_service.generate_answer(
            query=query,
            retrieval_results=retrieved_documents,
        )

        # Step 3: Validate the generated response.
        assert isinstance(answer_response, dict)
        assert answer_response["query"] == query

        answer = answer_response["answer"]
        citations = answer_response["citations"]

        assert isinstance(answer, str)
        assert answer.strip()

        # The expected policy question should be answerable
        # from the retrieved smoke-test document.
        assert answer != FALLBACK_ANSWER

        # Verify that citations refer to retrieved documents.
        assert isinstance(citations, list)
        assert len(citations) > 0

        retrieved_source_names = {
            document["metadata"]["source_file"]
            for document in retrieved_documents
        }

        for citation in citations:
            assert citation["source"] in retrieved_source_names

        print("\n========== LIVE RAG PIPELINE RESULT ==========")
        print("Question:", query)
        print("Retrieved chunks:", len(retrieved_documents))
        print("Retrieved sources:", sorted(source_files))
        print("Generated answer:", answer)
        print("Citations:", citations)
        print("==============================================")

    finally:
        # Close external connections even if an assertion fails.
        await generation_service.llm_client.close()
        retrieval_service.qdrant_service.close()