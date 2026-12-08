"""Train and evaluate Word2Vec embeddings for support ticket text."""

import json
import logging
import re
from collections import Counter
from pathlib import Path
from gensim.models import Word2Vec, KeyedVectors

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "nlp"
    / "processed"
    / "support_tickets_train.jsonl"
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "nlp"
REPORT_DIR = PROJECT_ROOT / "reports" / "nlp" / "embeddings"

MODEL_PATH = ARTIFACT_DIR / "word2vec_model.model"
VECTORS_PATH = ARTIFACT_DIR / "word2vec_vectors.kv"
REPORT_PATH = REPORT_DIR / "word2vec_training_report.json"

RANDOM_STATE = 42

MODEL_CONFIG = {
    "vector_size": 100,
    "window": 5,
    "min_count": 2,
    "workers": 1,
    "sg": 1,
    "negative": 5,
    "sample": 0.001,
    "epochs": 20,
}

TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)?")

logger = logging.getLogger(__name__)

class Word2VecTrainer:
    """Train Skip-gram Word2Vec embeddings on training ticket data."""

    def __init__(
        self,
        dataset_path=TRAIN_DATA_PATH,
        artifact_dir=ARTIFACT_DIR,
        report_dir=REPORT_DIR,
    ):
        self.dataset_path = Path(dataset_path)
        self.artifact_dir = Path(artifact_dir)
        self.report_dir = Path(report_dir)

        self.model = None
        self.sentences = []

    @staticmethod
    def tokenize(text):
        """Convert ticket text into normalized word tokens."""
        if not isinstance(text, str) or not text.strip():
            return []

        return TOKEN_PATTERN.findall(text.lower())

    def load_training_data(self):
        """Load ticket text from the training JSONL file."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Training dataset not found: {self.dataset_path}"
            )

        sentences = []
        record_count = 0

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
                        f"Missing or invalid ticket_text at line {line_number}."
                    )

                tokens = self.tokenize(ticket_text)

                if tokens:
                    sentences.append(tokens)
                    record_count += 1

        if not sentences:
            raise ValueError("No valid ticket sentences found.")

        self.sentences = sentences

        logger.info(
            "Loaded %s training tickets with %s tokenized sentences.",
            record_count,
            len(sentences),
        )

        return sentences

    def train(self):
        """Train the Skip-gram Word2Vec model."""
        if not self.sentences:
            raise RuntimeError(
                "Training sentences are unavailable. Load data first."
            )

        logger.info("Starting Word2Vec Skip-gram training.")

        self.model = Word2Vec(
            sentences=self.sentences,
            **MODEL_CONFIG,
        )

        logger.info(
            "Word2Vec training completed. Vocabulary size: %s",
            len(self.model.wv),
        )

        return self.model

    def save_model(self):
        """Save the complete model and its word vectors."""
        if self.model is None:
            raise RuntimeError("Train the Word2Vec model before saving.")

        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.model.save(str(MODEL_PATH))
        self.model.wv.save(str(VECTORS_PATH))

        logger.info("Saved Word2Vec model: %s", MODEL_PATH)
        logger.info("Saved word vectors: %s", VECTORS_PATH)

    def build_report(self):
        """Generate training statistics and similar-word examples."""
        if self.model is None:
            raise RuntimeError("Train the Word2Vec model before reporting.")

        token_counts = Counter(
            token
            for sentence in self.sentences
            for token in sentence
        )

        vocabulary = set(self.model.wv.index_to_key)

        sample_words = [
            "account",
            "payment",
            "customer",
            "refund",
            "service",
        ]

        similarity_results = {}

        for word in sample_words:
            if word not in vocabulary:
                similarity_results[word] = {
                    "status": "Not present in vocabulary",
                    "similar_words": [],
                }
                continue

            similar_words = self.model.wv.most_similar(
                word,
                topn=min(5, len(vocabulary) - 1),
            )

            similarity_results[word] = {
                "status": "Available",
                "similar_words": [
                    {
                        "word": similar_word,
                        "similarity": round(float(score), 4),
                    }
                    for similar_word, score in similar_words
                ],
            }

        report = {
            "model": "Word2Vec",
            "architecture": "Skip-gram",
            "training_dataset": str(self.dataset_path),
            "training_records": len(self.sentences),
            "total_tokens": sum(token_counts.values()),
            "unique_tokens_before_min_count": len(token_counts),
            "vocabulary_size": len(vocabulary),
            "configuration": MODEL_CONFIG,
            "sample_similar_words": similarity_results,
            "artifacts": {
                "model": str(MODEL_PATH),
                "vectors": str(VECTORS_PATH),
            },
            "evaluation_note": (
                "Word similarity results are exploratory. "
                "They are not classification accuracy metrics."
            ),
        }

        self.report_dir.mkdir(parents=True, exist_ok=True)

        with REPORT_PATH.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        logger.info("Saved Word2Vec report: %s", REPORT_PATH)

        return report

    def run(self):
        """Execute the complete Word2Vec training workflow."""
        self.load_training_data()
        self.train()
        self.save_model()

        report = self.build_report()

        return report

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    trainer = Word2VecTrainer()
    report = trainer.run()

    logger.info("Word2Vec training completed successfully.")
    logger.info("Training records: %s", report["training_records"])
    logger.info("Vocabulary size: %s", report["vocabulary_size"])

    for word, result in report["sample_similar_words"].items():
        logger.info("%s: %s", word, result)

if __name__ == "__main__":
    main()