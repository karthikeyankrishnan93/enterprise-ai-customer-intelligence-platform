"""Explore pretrained GloVe embeddings on support ticket vocabulary."""

import json
import logging
import re
from collections import Counter
from pathlib import Path
import gensim.downloader as api
from gensim.models import KeyedVectors

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "nlp"
    / "processed"
    / "support_tickets_train.jsonl"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "nlp" / "embeddings"
REPORT_PATH = REPORT_DIR / "glove_exploration_report.json"

GLOVE_MODEL_NAME = "glove-wiki-gigaword-50"

TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)?")

SAMPLE_WORDS = [
    "account",
    "payment",
    "customer",
    "refund",
    "service",
]

logger = logging.getLogger(__name__)

class GloVeExplorer:
    """Analyze pretrained GloVe coverage and word similarities."""

    def __init__(
        self,
        dataset_path=TRAIN_DATA_PATH,
        report_path=REPORT_PATH,
        model_name=GLOVE_MODEL_NAME,
    ):
        self.dataset_path = Path(dataset_path)
        self.report_path = Path(report_path)
        self.model_name = model_name

        self.word_counts = Counter()
        self.glove_model = None

    @staticmethod
    def tokenize(text):
        """Normalize ticket text into lowercase tokens."""
        if not isinstance(text, str) or not text.strip():
            return []

        return TOKEN_PATTERN.findall(text.lower())

    def load_training_vocabulary(self):
        """Build vocabulary using only the training split."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Training dataset not found: {self.dataset_path}"
            )

        ticket_count = 0

        with self.dataset_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}."
                    ) from exc

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Record at line {line_number} must be an object."
                    )

                ticket_text = record.get("ticket_text")

                if not isinstance(ticket_text, str) or not ticket_text.strip():
                    raise ValueError(
                        f"Invalid ticket_text at line {line_number}."
                    )

                self.word_counts.update(self.tokenize(ticket_text))
                ticket_count += 1

        if not self.word_counts:
            raise ValueError("No valid training vocabulary was found.")

        logger.info(
            "Loaded %s training tickets and %s unique tokens.",
            ticket_count,
            len(self.word_counts),
        )

        return ticket_count

    def load_glove_model(self):
        """Load the pretrained GloVe model through Gensim."""
        logger.info("Loading pretrained GloVe model: %s", self.model_name)

        self.glove_model = api.load(self.model_name)

        logger.info(
            "GloVe loaded. Vocabulary: %s, dimensions: %s",
            len(self.glove_model),
            self.glove_model.vector_size,
        )

        return self.glove_model

    def calculate_coverage(self):
        """Calculate vocabulary coverage by unique words and frequency."""
        if self.glove_model is None:
            raise RuntimeError("Load the GloVe model before coverage analysis.")

        training_vocabulary = set(self.word_counts.keys())

        covered_words = training_vocabulary.intersection(
            self.glove_model.key_to_index
        )

        missing_words = training_vocabulary - covered_words

        total_token_count = sum(self.word_counts.values())

        covered_token_count = sum(
            self.word_counts[word] for word in covered_words
        )

        vocabulary_coverage = (
            len(covered_words) / len(training_vocabulary) * 100
        )

        token_coverage = (
            covered_token_count / total_token_count * 100
        )

        return {
            "unique_training_words": len(training_vocabulary),
            "covered_unique_words": len(covered_words),
            "missing_unique_words": len(missing_words),
            "vocabulary_coverage_percent": round(
                vocabulary_coverage, 2
            ),
            "total_training_tokens": total_token_count,
            "covered_training_tokens": covered_token_count,
            "token_coverage_percent": round(token_coverage, 2),
            "missing_words_sample": sorted(missing_words)[:50],
        }

    def analyze_similar_words(self):
        """Find nearest GloVe words for selected ticket vocabulary."""
        if self.glove_model is None:
            raise RuntimeError("Load the GloVe model before similarity analysis.")

        results = {}

        for word in SAMPLE_WORDS:
            if word not in self.glove_model.key_to_index:
                results[word] = {
                    "status": "Not present in GloVe vocabulary",
                    "similar_words": [],
                }
                continue

            similar_words = self.glove_model.most_similar(
                word,
                topn=5,
            )

            results[word] = {
                "status": "Available",
                "similar_words": [
                    {
                        "word": similar_word,
                        "similarity": round(float(score), 4),
                    }
                    for similar_word, score in similar_words
                ],
            }

        return results

    def save_report(self, ticket_count, coverage, similarities):
        """Save GloVe exploration results as a JSON report."""
        self.report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = {
            "model": "GloVe",
            "pretrained_model": self.model_name,
            "training_dataset": str(self.dataset_path),
            "training_records": ticket_count,
            "vector_dimensions": self.glove_model.vector_size,
            "pretrained_vocabulary_size": len(self.glove_model),
            "coverage": coverage,
            "similar_word_analysis": similarities,
            "evaluation_note": (
                "Coverage and similarity are exploratory measurements. "
                "They are not ticket classification performance metrics."
            ),
        }

        with self.report_path.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        logger.info("Saved GloVe report: %s", self.report_path)

        return report

    def run(self):
        """Execute the complete GloVe exploration workflow."""
        ticket_count = self.load_training_vocabulary()
        self.load_glove_model()

        coverage = self.calculate_coverage()
        similarities = self.analyze_similar_words()

        return self.save_report(
            ticket_count,
            coverage,
            similarities,
        )

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    explorer = GloVeExplorer()
    report = explorer.run()

    coverage = report["coverage"]

    logger.info("GloVe exploration completed successfully.")
    logger.info(
        "Vocabulary coverage: %.2f%%",
        coverage["vocabulary_coverage_percent"],
    )
    logger.info(
        "Token coverage: %.2f%%",
        coverage["token_coverage_percent"],
    )
    logger.info(
        "Covered words: %s / %s",
        coverage["covered_unique_words"],
        coverage["unique_training_words"],
    )

if __name__ == "__main__":
    main()