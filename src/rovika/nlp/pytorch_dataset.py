import json
import logging
import re
from collections import Counter
from pathlib import Path
import torch
from gensim.models import Word2Vec
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = PROJECT_ROOT / "data/nlp/processed/support_tickets_train.jsonl"
VALIDATION_PATH = PROJECT_ROOT / "data/nlp/processed/support_tickets_validation.jsonl"
TEST_PATH = PROJECT_ROOT / "data/nlp/processed/support_tickets_test.jsonl"

WORD2VEC_MODEL_PATH = PROJECT_ROOT / "artifacts/nlp/word2vec_model.model"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts/nlp"

TEXT_COLUMN = "ticket_text"

LABEL_COLUMNS = ["category", "priority", "sentiment", "intent"]

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_INDEX = 0
UNK_INDEX = 1

MAX_SEQUENCE_LENGTH = 100
MIN_WORD_FREQUENCY = 1
RANDOM_STATE = 42

TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)?")

def tokenize(text: str) -> list[str]:
    """Tokenize ticket text consistently with Word2Vec."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    return TOKEN_PATTERN.findall(text.lower())

class TicketVocabulary:
    """Build and manage a deterministic ticket vocabulary."""

    def __init__(self, token_to_index: dict[str, int] | None = None):
        self.token_to_index = token_to_index or {
            PAD_TOKEN: PAD_INDEX,
            UNK_TOKEN: UNK_INDEX,
        }

    @classmethod
    def build(
        cls,
        texts: list[str],
        min_frequency: int = MIN_WORD_FREQUENCY,
    ):
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1.")

        token_counts = Counter()

        for text in texts:
            token_counts.update(tokenize(text))

        vocabulary_tokens = sorted(
            token
            for token, count in token_counts.items()
            if count >= min_frequency
        )

        token_to_index = {
            PAD_TOKEN: PAD_INDEX,
            UNK_TOKEN: UNK_INDEX,
        }

        for token in vocabulary_tokens:
            if token not in token_to_index:
                token_to_index[token] = len(token_to_index)

        return cls(token_to_index)

    def encode(
        self,
        text: str,
        max_length: int = MAX_SEQUENCE_LENGTH,
    ) -> list[int]:
        if max_length < 1:
            raise ValueError("max_length must be at least 1.")

        tokens = tokenize(text)

        token_ids = [
            self.token_to_index.get(token, UNK_INDEX)
            for token in tokens[:max_length]
        ]

        padding_length = max_length - len(token_ids)
        token_ids.extend([PAD_INDEX] * padding_length)

        return token_ids

    def __len__(self) -> int:
        return len(self.token_to_index)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                self.token_to_index,
                file,
                indent=4,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, path: Path):
        with path.open("r", encoding="utf-8") as file:
            token_to_index = json.load(file)

        if token_to_index.get(PAD_TOKEN) != PAD_INDEX:
            raise ValueError("Invalid PAD token mapping.")

        if token_to_index.get(UNK_TOKEN) != UNK_INDEX:
            raise ValueError("Invalid UNK token mapping.")

        return cls(token_to_index)

class TicketDataset(Dataset):
    """PyTorch dataset for multi-task support ticket classification."""

    def __init__(
        self,
        records: list[dict],
        vocabulary: TicketVocabulary,
        label_mappings: dict[str, dict[str, int]],
        max_length: int = MAX_SEQUENCE_LENGTH,
    ):
        self.records = records
        self.vocabulary = vocabulary
        self.label_mappings = label_mappings
        self.max_length = max_length

        if max_length < 1:
            raise ValueError("max_length must be at least 1.")

        for column in LABEL_COLUMNS:
            if column not in label_mappings:
                raise ValueError(
                    f"Missing label mapping for '{column}'."
                )

        self.encoded_records = []

        for index, record in enumerate(records):
            if TEXT_COLUMN not in record:
                raise ValueError(
                    f"Record {index} is missing '{TEXT_COLUMN}'."
                )

            if not isinstance(record[TEXT_COLUMN], str):
                raise ValueError(
                    f"Record {index} has invalid ticket text."
                )

            input_ids = vocabulary.encode(
                record[TEXT_COLUMN],
                max_length=max_length,
            )

            labels = {}

            for column in LABEL_COLUMNS:
                if column not in record:
                    raise ValueError(
                        f"Record {index} is missing '{column}'."
                    )

                label = record[column]

                if label not in label_mappings[column]:
                    raise ValueError(
                        f"Unknown label '{label}' in '{column}'."
                    )

                labels[column] = label_mappings[column][label]

            self.encoded_records.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.encoded_records)

    def __getitem__(self, index: int) -> dict:
        record = self.encoded_records[index]

        return {
            "input_ids": torch.tensor(
                record["input_ids"],
                dtype=torch.long,
            ),
            "labels": {
                column: torch.tensor(
                    record["labels"][column],
                    dtype=torch.long,
                )
                for column in LABEL_COLUMNS
            },
        }

def load_jsonl(path: Path) -> list[dict]:
    """Load records from a JSON Lines file."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number} in {path}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            records.append(record)

    logger.info("Loaded %s records from %s", len(records), path.name)

    return records

def build_label_mappings(
    train_records: list[dict],
) -> dict[str, dict[str, int]]:
    """Build label mappings using training records only."""

    mappings = {}

    for column in LABEL_COLUMNS:
        labels = sorted(
            {
                record[column]
                for record in train_records
                if column in record
            }
        )

        if not labels:
            raise ValueError(
                f"No training labels found for '{column}'."
            )

        mappings[column] = {
            label: index
            for index, label in enumerate(labels)
        }

    return mappings

def build_embedding_matrix(
    vocabulary: TicketVocabulary,
    word2vec_model: Word2Vec,
) -> torch.Tensor:
    """Create an embedding matrix using trained Word2Vec vectors."""

    vector_size = word2vec_model.wv.vector_size

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    embedding_matrix = torch.empty(
        len(vocabulary),
        vector_size,
        dtype=torch.float32,
    )

    torch.nn.init.normal_(
        embedding_matrix,
        mean=0.0,
        std=0.1,
        generator=generator,
    )

    embedding_matrix[PAD_INDEX] = torch.zeros(vector_size)

    matched_tokens = 0

    for token, index in vocabulary.token_to_index.items():
        if token in (PAD_TOKEN, UNK_TOKEN):
            continue

        if token in word2vec_model.wv:
            embedding_matrix[index] = torch.tensor(
                word2vec_model.wv[token],
                dtype=torch.float32,
            )
            matched_tokens += 1

    logger.info(
        "Word2Vec matched %s vocabulary tokens out of %s.",
        matched_tokens,
        len(vocabulary) - 2,
    )

    return embedding_matrix

def prepare_datasets():
    """Prepare train, validation and test datasets."""

    train_records = load_jsonl(TRAIN_PATH)
    validation_records = load_jsonl(VALIDATION_PATH)
    test_records = load_jsonl(TEST_PATH)

    vocabulary = TicketVocabulary.build(
        [record[TEXT_COLUMN] for record in train_records],
        min_frequency=MIN_WORD_FREQUENCY,
    )

    label_mappings = build_label_mappings(train_records)

    train_dataset = TicketDataset(
        train_records,
        vocabulary,
        label_mappings,
    )

    validation_dataset = TicketDataset(
        validation_records,
        vocabulary,
        label_mappings,
    )

    test_dataset = TicketDataset(
        test_records,
        vocabulary,
        label_mappings,
    )

    if not WORD2VEC_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Word2Vec model not found: {WORD2VEC_MODEL_PATH}"
        )

    word2vec_model = Word2Vec.load(str(WORD2VEC_MODEL_PATH))

    embedding_matrix = build_embedding_matrix(
        vocabulary,
        word2vec_model,
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    vocabulary.save(ARTIFACT_DIR / "ticket_vocabulary.json")

    torch.save(
        embedding_matrix,
        ARTIFACT_DIR / "pytorch_embedding_matrix.pt",
    )

    logger.info(
        "Prepared datasets: train=%s, validation=%s, test=%s",
        len(train_dataset),
        len(validation_dataset),
        len(test_dataset),
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        vocabulary,
        label_mappings,
        embedding_matrix,
    )