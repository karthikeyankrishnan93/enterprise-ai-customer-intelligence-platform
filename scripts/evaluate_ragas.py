"""Evaluate the Rovika RAG pipeline using RAGAS 0.4.4."""

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from ragas import EvaluationDataset, SingleTurnSample
from ragas.evaluation import aevaluate

# Use Metric-compatible objects available in the installed RAGAS version.
from ragas.metrics._faithfulness import faithfulness
from ragas.metrics._answer_relevance import answer_relevancy
from ragas.metrics._context_precision import context_precision
from ragas.metrics._context_recall import context_recall

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from rovika.rag.generation_service import RAGGenerationService
from rovika.rag.retrieval_service import RAGRetrievalService
from rovika.rag.ragas_adapters import (
    RovikaRagasEmbeddings,
    RovikaRagasLLM,
)

logger = logging.getLogger(__name__)

GOLDEN_DATASET_PATH = PROJECT_ROOT / "data" / "golden_questions.jsonl"
REPORT_DIRECTORY = PROJECT_ROOT / "reports" / "ragas"
TOP_K = 5


def configure_logging() -> None:
    """Configure console and file logging."""

    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                REPORT_DIRECTORY / "ragas_evaluation.log",
                encoding="utf-8",
            ),
        ],
    )


def load_golden_dataset() -> list[dict[str, Any]]:
    """Load and validate the golden questions JSONL file."""

    if not GOLDEN_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {GOLDEN_DATASET_PATH}"
        )

    records = []

    with GOLDEN_DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from exc

            required_fields = (
                "question",
                "ground_truth",
                "source_file",
            )

            for field in required_fields:
                if field not in record:
                    raise ValueError(
                        f"Missing '{field}' on line {line_number}."
                    )

            source_file = record["source_file"].lower()

            if source_file.endswith(".pdf"):
                if "page_number" not in record:
                    raise ValueError(
                        f"Missing 'page_number' for PDF on line {line_number}."
                    )
                if not isinstance(record["page_number"], int) or record["page_number"] < 1:
                    raise ValueError(
                        f"Invalid 'page_number' on line {line_number}."
                    )

            elif source_file.endswith(".docx"):
                if not isinstance(record.get("source_section"), str) or not record["source_section"].strip():
                    raise ValueError(
                        f"Missing or invalid 'source_section' for DOCX on line {line_number}."
                    )

            else:
                raise ValueError(
                    f"Unsupported source file type on line {line_number}: {source_file}"
                )

            for field in ("question", "ground_truth", "source_file"):
                if (
                    not isinstance(record[field], str)
                    or not record[field].strip()
                ):
                    raise ValueError(
                        f"Invalid '{field}' on line {line_number}."
                    )

            records.append(record)

    if not records:
        raise ValueError("Golden dataset is empty.")

    logger.info("Loaded %d golden questions.", len(records))
    return records


async def build_evaluation_samples(
    records: list[dict[str, Any]],
    retrieval_service: RAGRetrievalService,
    generation_service: RAGGenerationService,
) -> list[SingleTurnSample]:
    """Run actual retrieval and answer generation."""

    samples = []

    for index, record in enumerate(records, start=1):
        question = record["question"]

        logger.info(
            "Processing question %d/%d: %s",
            index,
            len(records),
            question,
        )

        retrieval_output = retrieval_service.search(
            query=question,
            limit=TOP_K,
        )

        retrieved_documents = retrieval_output["results"]

        if not isinstance(retrieved_documents, list):
            raise ValueError(
                f"Invalid retrieval results for question {index}."
            )

        generation_output = await generation_service.generate_answer(
            query=question,
            retrieval_results=retrieved_documents,
        )

        contexts = [
            document["text"]
            for document in retrieved_documents
        ]

        samples.append(
            SingleTurnSample(
                user_input=question,
                retrieved_contexts=contexts,
                response=generation_output["answer"],
                reference=record["ground_truth"],
            )
        )

        expected_source = record["source_file"]

        retrieved_sources = {
            document.get("metadata", {}).get("source_file")
            for document in retrieved_documents
        }

        logger.info(
            "Question %d completed | Chunks: %d | "
            "Expected source found: %s | Citations: %d",
            index,
            len(retrieved_documents),
            expected_source in retrieved_sources,
            len(generation_output["citations"]),
        )

    return samples


def save_evaluation_report(result: Any) -> None:
    """Save detailed metric results to CSV and text."""

    dataframe = result.to_pandas()

    csv_path = REPORT_DIRECTORY / "ragas_evaluation.csv"
    dataframe.to_csv(csv_path, index=False, encoding="utf-8")

    summary_path = REPORT_DIRECTORY / "ragas_summary.txt"

    with summary_path.open("w", encoding="utf-8") as file:
        file.write("ROVIKA TECHNOLOGIES - RAGAS EVALUATION\n")
        file.write("=" * 50 + "\n\n")
        file.write(f"Evaluation questions: {len(dataframe)}\n\n")
        file.write(dataframe.to_string(index=False))
        file.write("\n")

    logger.info("CSV report saved: %s", csv_path)
    logger.info("Summary report saved: %s", summary_path)

    print("\n========== RAGAS EVALUATION RESULTS ==========")
    print(dataframe.to_string(index=False))
    print("\nCSV report:", csv_path)
    print("Summary report:", summary_path)


def configure_legacy_metrics(
    metrics: list[Any],
    ragas_llm: RovikaRagasLLM,
    ragas_embeddings: RovikaRagasEmbeddings,
) -> None:
    """Explicitly configure LLM and embeddings for legacy RAGAS metrics."""

    for metric in metrics:
        if hasattr(metric, "llm"):
            metric.llm = ragas_llm

    # answer_relevancy uses embeddings to calculate semantic similarity.
    answer_relevancy.embeddings = ragas_embeddings

    logger.info(
        "Legacy RAGAS metrics configured with Rovika LLM and embeddings."
    )


async def run_evaluation() -> None:
    """Run retrieval, generation and RAGAS in one event loop."""

    retrieval_service = None
    generation_service = None
    ragas_llm = None

    try:
        records = load_golden_dataset()

        retrieval_service = RAGRetrievalService()
        generation_service = RAGGenerationService()

        ragas_llm = RovikaRagasLLM()

        ragas_embeddings = RovikaRagasEmbeddings(
            embedding_service=retrieval_service.embedding_service
        )

        samples = await build_evaluation_samples(
            records=records,
            retrieval_service=retrieval_service,
            generation_service=generation_service,
        )

        dataset = EvaluationDataset(
            samples=samples,
            name="rovika_rag_golden_pilot",
        )

        metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]

        configure_legacy_metrics(
            metrics=metrics,
            ragas_llm=ragas_llm,
            ragas_embeddings=ragas_embeddings,
        )

        logger.info("Starting RAGAS evaluation.")

        result = await aevaluate(
            dataset=dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            show_progress=True,
            raise_exceptions=True,
        )

        save_evaluation_report(result)

        logger.info("RAGAS evaluation completed successfully.")

    finally:
        # Close asynchronous clients on the same event loop
        # in which they were used.
        if generation_service is not None:
            try:
                await generation_service.llm_client.close()
            except Exception:
                logger.exception("Failed to close generation LLM client.")

        if ragas_llm is not None:
            try:
                await ragas_llm.close()
            except Exception:
                logger.exception("Failed to close RAGAS LLM client.")

        if retrieval_service is not None:
            retrieval_service.qdrant_service.close()


def main() -> None:
    """Application entry point."""

    configure_logging()
    asyncio.run(run_evaluation())


if __name__ == "__main__":
    main()