"""Live integration test for document analysis using Groq."""

import asyncio
import logging
from src.rovika.core.config import get_settings
from src.rovika.document_analysis.analyzer import (
    DocumentAnalyzer,
    DocumentAnalysisError,
)
from src.rovika.document_analysis.schemas import DocumentAnalysisRequest

logging.basicConfig(level=logging.INFO)

SAMPLE_RESUME = """
Name: Arun Kumar
Email: arun.kumar@example.com
Location: Coimbatore, India

Professional Summary:
Python Developer with 3 years of experience building REST APIs,
data processing applications, and machine learning solutions.

Technical Skills:
Python, SQL, FastAPI, Pandas, NumPy, Scikit-learn,
Git, PostgreSQL, REST API development.

Work Experience:
Python Developer at ABC Technologies.
Worked on API development, database integration,
data cleaning, and machine learning projects.

Education:
Bachelor of Computer Applications.
"""


async def main() -> None:
    """Run a real end-to-end document analysis request."""

    settings = get_settings()

    if not settings.groq_api_key.get_secret_value():
        raise RuntimeError("GROQ_API_KEY is not configured.")

    analyzer = DocumentAnalyzer()

    request = DocumentAnalysisRequest(
        document_text=SAMPLE_RESUME,
        target_job_title="Junior Python Developer",
        job_description=(
            "Looking for a Python Developer with Python, SQL, "
            "REST API and backend development experience."
        ),
        temperature=0.2,
        top_p=0.9,
    )

    try:
        print("Starting live document analysis...")
        print("Model:", settings.groq_model)

        result = await analyzer.analyze(request)

        print("\nDOCUMENT ANALYSIS SUCCESSFUL")
        print("Document type:", result.document_type)
        print("Candidate:", result.candidate_attributes)
        print("Target job:", result.target_job_title)
        print("Suitability score:", result.suitability_score)
        print("Strengths:", result.strengths)
        print("Gaps:", result.gaps)
        print("Reasoning:", result.reasoning)

        print("\nPydantic validation: PASSED")

    except DocumentAnalysisError as exc:
        print("Document analysis failed:", str(exc))
        raise

    finally:
        await analyzer.close()

if __name__ == "__main__":
    asyncio.run(main())