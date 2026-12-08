"""Document analysis orchestration."""

import json
import logging
from typing import Any
from pydantic import ValidationError
from rovika.core.config import get_settings
from rovika.document_analysis.document_loader import DocumentLoader
from rovika.document_analysis.llm_client import (
    GroqLLMClient,
    LLMClientError,
)
from rovika.document_analysis.prompts import (
    SYSTEM_PROMPT,
    build_analysis_prompt,
    get_few_shot_examples,
)
from rovika.document_analysis.schemas import (
    DocumentAnalysis,
    DocumentAnalysisRequest,
)

logger = logging.getLogger(__name__)

class DocumentAnalysisError(Exception):
    """Document analysis error."""

class DocumentAnalyzer:
    """Analyze resumes and evaluation documents."""

    def __init__(
        self,
        llm_client: GroqLLMClient | None = None,
        document_loader: DocumentLoader | None = None,
    ) -> None:
        """Initialize document analyzer."""

        if llm_client is not None:
            self.llm_client = llm_client
        else:
            settings = get_settings()
            self.llm_client = GroqLLMClient(
                api_key=settings.groq_api_key.get_secret_value(),
                model=settings.groq_model,
            )

        self.document_loader = document_loader or DocumentLoader()

    async def analyze(
        self,
        request: DocumentAnalysisRequest,
    ) -> DocumentAnalysis:
        """Analyze a document and validate the result."""

        if not isinstance(request, DocumentAnalysisRequest):
            raise TypeError(
                "request must be a DocumentAnalysisRequest instance."
            )

        try:
            user_prompt = build_analysis_prompt(
                document_text=request.document_text,
                target_job_title=request.target_job_title,
                job_description=request.job_description,
            )

            examples = get_few_shot_examples()

            if examples:
                user_prompt += (
                    "\n\nFew-shot examples:\n"
                    + json.dumps(examples, ensure_ascii=False)
                )

            raw_response = await self.llm_client.generate(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=request.temperature,
                top_p=request.top_p,
            )

            result = self._parse_response(raw_response)

            if (
                request.target_job_title
                and result.target_job_title is None
            ):
                result.target_job_title = request.target_job_title

            logger.info(
                "Document analysis completed: document_type=%s",
                result.document_type,
            )

            return result

        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("Invalid document analysis request or response.")
            raise DocumentAnalysisError(
                "Document analysis validation failed."
            ) from exc

        except LLMClientError as exc:
            logger.error("Document analysis LLM request failed.")
            raise DocumentAnalysisError(
                "Unable to analyze document using the language model."
            ) from exc

        except DocumentAnalysisError:
            raise

        except Exception as exc:
            logger.exception("Unexpected document analysis error.")
            raise DocumentAnalysisError(
                "An unexpected error occurred during document analysis."
            ) from exc

    async def analyze_file(
        self,
        file_path: str,
        target_job_title: str | None = None,
        job_description: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> DocumentAnalysis:
        """Load and analyze a PDF or TXT document."""

        try:
            loaded_document = self.document_loader.load_file(file_path)

            request = DocumentAnalysisRequest(
                document_text=loaded_document["text"],
                target_job_title=target_job_title,
                job_description=job_description,
                temperature=temperature,
                top_p=top_p,
            )

            return await self.analyze(request)

        except Exception as exc:
            if isinstance(exc, DocumentAnalysisError):
                raise

            logger.exception("File analysis failed.")
            raise DocumentAnalysisError(
                "Unable to process the supplied document."
            ) from exc

    @staticmethod
    def _parse_response(raw_response: str) -> DocumentAnalysis:
        """Parse and validate the LLM JSON response."""

        if not isinstance(raw_response, str) or not raw_response.strip():
            raise DocumentAnalysisError(
                "Language model returned an empty response."
            )

        try:
            response_data: Any = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise DocumentAnalysisError(
                "Language model returned invalid JSON."
            ) from exc

        if not isinstance(response_data, dict):
            raise DocumentAnalysisError(
                "Language model response must be a JSON object."
            )

        try:
            return DocumentAnalysis.model_validate(response_data)
        except ValidationError as exc:
            raise DocumentAnalysisError(
                "Language model response does not match the required schema."
            ) from exc

    async def close(self) -> None:
        """Close the LLM client."""

        await self.llm_client.close()