"""Unit tests for the Word2Vec training module."""

import json
import pytest
from gensim.models import Word2Vec
from rovika.nlp import word_embeddings

@pytest.fixture
def sample_dataset(tmp_path):
    """Create a small temporary ticket dataset."""
    dataset_path = tmp_path / "support_tickets_train.jsonl"

    records = [
        {"ticket_text": "payment failed customer needs refund"},
        {"ticket_text": "payment failed customer needs refund"},
        {"ticket_text": "account service customer needs support"},
        {"ticket_text": "account service customer needs support"},
    ]

    with dataset_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    return dataset_path

@pytest.fixture
def trainer_paths(tmp_path, monkeypatch):
    """Configure temporary paths for model and report artifacts."""
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"

    monkeypatch.setattr(
        word_embeddings,
        "MODEL_PATH",
        artifact_dir / "word2vec_model.model",
    )
    monkeypatch.setattr(
        word_embeddings,
        "VECTORS_PATH",
        artifact_dir / "word2vec_vectors.kv",
    )
    monkeypatch.setattr(
        word_embeddings,
        "REPORT_PATH",
        report_dir / "word2vec_training_report.json",
    )

    return artifact_dir, report_dir

def test_tokenize_normalizes_text():
    """Verify lowercase tokenization and punctuation handling."""
    tokens = word_embeddings.Word2VecTrainer.tokenize(
        "Payment FAILED! Account 123."
    )

    assert tokens == ["payment", "failed", "account", "123"]

def test_tokenize_empty_input():
    """Verify empty and invalid inputs return empty token lists."""
    assert word_embeddings.Word2VecTrainer.tokenize("") == []
    assert word_embeddings.Word2VecTrainer.tokenize("   ") == []
    assert word_embeddings.Word2VecTrainer.tokenize(None) == []

def test_load_training_data(sample_dataset):
    """Verify training records are loaded and tokenized."""
    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=sample_dataset
    )

    sentences = trainer.load_training_data()

    assert len(sentences) == 4
    assert all(isinstance(sentence, list) for sentence in sentences)
    assert "payment" in sentences[0]

def test_load_training_data_missing_file(tmp_path):
    """Verify a missing training dataset raises an error."""
    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=tmp_path / "missing.jsonl"
    )

    with pytest.raises(FileNotFoundError):
        trainer.load_training_data()

def test_load_training_data_invalid_json(tmp_path):
    """Verify invalid JSON is reported with its line number."""
    dataset_path = tmp_path / "invalid.jsonl"
    dataset_path.write_text("{invalid json}\n", encoding="utf-8")

    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=dataset_path
    )

    with pytest.raises(ValueError, match="Invalid JSON at line 1"):
        trainer.load_training_data()

def test_load_training_data_invalid_record(tmp_path):
    """Verify records without valid ticket text are rejected."""
    dataset_path = tmp_path / "invalid_record.jsonl"
    dataset_path.write_text(
        json.dumps({"ticket_id": "T001"}) + "\n",
        encoding="utf-8",
    )

    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=dataset_path
    )

    with pytest.raises(ValueError, match="invalid ticket_text"):
        trainer.load_training_data()

def test_train_requires_loaded_sentences():
    """Verify training cannot start without loaded data."""
    trainer = word_embeddings.Word2VecTrainer()

    with pytest.raises(RuntimeError, match="Training sentences"):
        trainer.train()

def test_train_creates_word2vec_model(sample_dataset):
    """Verify Skip-gram training produces valid word embeddings."""
    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=sample_dataset
    )

    trainer.load_training_data()
    model = trainer.train()

    assert isinstance(model, Word2Vec)
    assert model.sg == 1
    assert model.vector_size == 100
    assert len(model.wv) > 0
    assert model.wv["payment"].shape == (100,)

def test_save_model_creates_artifacts(
    sample_dataset,
    trainer_paths,
):
    """Verify model and vector files are saved."""
    artifact_dir, _ = trainer_paths

    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=sample_dataset,
        artifact_dir=artifact_dir,
    )

    trainer.load_training_data()
    trainer.train()
    trainer.save_model()

    assert word_embeddings.MODEL_PATH.exists()
    assert word_embeddings.VECTORS_PATH.exists()
    assert word_embeddings.MODEL_PATH.stat().st_size > 0
    assert word_embeddings.VECTORS_PATH.stat().st_size > 0

def test_build_report_creates_report(
    sample_dataset,
    trainer_paths,
):
    """Verify the training report contains expected information."""
    _, report_dir = trainer_paths

    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=sample_dataset,
        report_dir=report_dir,
    )

    trainer.load_training_data()
    trainer.train()

    report = trainer.build_report()

    assert word_embeddings.REPORT_PATH.exists()
    assert report["model"] == "Word2Vec"
    assert report["architecture"] == "Skip-gram"
    assert report["training_records"] == 4
    assert report["vocabulary_size"] > 0
    assert "payment" in report["sample_similar_words"]

    saved_report = json.loads(
        word_embeddings.REPORT_PATH.read_text(encoding="utf-8")
    )

    assert saved_report["training_records"] == 4

def test_build_report_requires_trained_model():
    """Verify reporting cannot run before model training."""
    trainer = word_embeddings.Word2VecTrainer()

    with pytest.raises(RuntimeError, match="Train the Word2Vec"):
        trainer.build_report()

def test_run_completes_training_workflow(
    sample_dataset,
    trainer_paths,
):
    """Verify the complete Word2Vec workflow."""
    trainer = word_embeddings.Word2VecTrainer(
        dataset_path=sample_dataset,
        artifact_dir=trainer_paths[0],
        report_dir=trainer_paths[1],
    )

    report = trainer.run()

    assert report["training_records"] == 4
    assert word_embeddings.MODEL_PATH.exists()
    assert word_embeddings.VECTORS_PATH.exists()
    assert word_embeddings.REPORT_PATH.exists()