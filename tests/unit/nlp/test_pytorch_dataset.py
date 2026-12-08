import json
import pytest
import torch
from gensim.models import Word2Vec
from rovika.nlp.pytorch_dataset import (
    PAD_INDEX,
    PAD_TOKEN,
    UNK_INDEX,
    UNK_TOKEN,
    LABEL_COLUMNS,
    TEXT_COLUMN,
    TicketVocabulary,
    TicketDataset,
    build_label_mappings,
    build_embedding_matrix,
    load_jsonl,
)

def sample_records():
    return [
        {
            "ticket_text": "Hello! My payment is delayed.",
            "category": "Billing",
            "priority": "High",
            "sentiment": "Negative",
            "intent": "Complaint",
        },
        {
            "ticket_text": "Please update my account.",
            "category": "Account",
            "priority": "Low",
            "sentiment": "Neutral",
            "intent": "Request",
        },
    ]

def sample_label_mappings():
    return {
        "category": {"Account": 0, "Billing": 1},
        "priority": {"High": 0, "Low": 1},
        "sentiment": {"Negative": 0, "Neutral": 1},
        "intent": {"Complaint": 0, "Request": 1},
    }

def test_tokenize_removes_punctuation_consistently():
    from rovika.nlp.pytorch_dataset import tokenize

    tokens = tokenize("Hello! My payment is delayed.")

    assert tokens == [
        "hello",
        "my",
        "payment",
        "is",
        "delayed",
    ]

def test_vocabulary_build_uses_special_tokens():
    vocabulary = TicketVocabulary.build(
        ["Hello payment", "Payment delayed"]
    )

    assert vocabulary.token_to_index[PAD_TOKEN] == PAD_INDEX
    assert vocabulary.token_to_index[UNK_TOKEN] == UNK_INDEX
    assert "payment" in vocabulary.token_to_index

def test_vocabulary_encoding_and_padding():
    vocabulary = TicketVocabulary.build(["hello payment"])

    encoded = vocabulary.encode(
        "Hello! payment.",
        max_length=5,
    )

    assert len(encoded) == 5
    assert encoded[0] == vocabulary.token_to_index["hello"]
    assert encoded[1] == vocabulary.token_to_index["payment"]
    assert encoded[2:] == [PAD_INDEX, PAD_INDEX, PAD_INDEX]

def test_unknown_words_use_unk_index():
    vocabulary = TicketVocabulary.build(["hello"])

    encoded = vocabulary.encode("unknownword", max_length=3)

    assert encoded[0] == UNK_INDEX

def test_vocabulary_rejects_invalid_max_length():
    vocabulary = TicketVocabulary.build(["hello"])

    with pytest.raises(ValueError):
        vocabulary.encode("hello", max_length=0)

def test_vocabulary_save_and_load(tmp_path):
    vocabulary = TicketVocabulary.build(
        ["hello payment", "payment delayed"]
    )

    file_path = tmp_path / "vocabulary.json"
    vocabulary.save(file_path)

    loaded = TicketVocabulary.load(file_path)

    assert loaded.token_to_index == vocabulary.token_to_index

def test_vocabulary_load_rejects_invalid_special_tokens(tmp_path):
    file_path = tmp_path / "invalid_vocab.json"

    file_path.write_text(
        json.dumps({"hello": 0}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        TicketVocabulary.load(file_path)

def test_build_label_mappings():
    mappings = build_label_mappings(sample_records())

    assert set(mappings.keys()) == set(LABEL_COLUMNS)
    assert mappings["category"] == {
        "Account": 0,
        "Billing": 1,
    }

def test_ticket_dataset_returns_expected_tensors():
    records = sample_records()

    vocabulary = TicketVocabulary.build(
        [record[TEXT_COLUMN] for record in records]
    )

    dataset = TicketDataset(
        records,
        vocabulary,
        sample_label_mappings(),
        max_length=10,
    )

    item = dataset[0]

    assert len(dataset) == 2
    assert item["input_ids"].shape == (10,)
    assert item["input_ids"].dtype == torch.long

    for column in LABEL_COLUMNS:
        assert item["labels"][column].dtype == torch.long
        assert item["labels"][column].ndim == 0

def test_ticket_dataset_rejects_missing_ticket_text():
    records = sample_records()
    del records[0]["ticket_text"]

    vocabulary = TicketVocabulary.build(["hello"])

    with pytest.raises(ValueError):
        TicketDataset(
            records,
            vocabulary,
            sample_label_mappings(),
        )

def test_ticket_dataset_rejects_unknown_label():
    records = sample_records()
    records[0]["category"] = "UnknownCategory"

    vocabulary = TicketVocabulary.build(
        [record[TEXT_COLUMN] for record in records]
    )

    with pytest.raises(ValueError):
        TicketDataset(
            records,
            vocabulary,
            sample_label_mappings(),
        )

def test_embedding_matrix_uses_word2vec_vectors():
    sentences = [
        ["hello", "payment"],
        ["payment", "delayed"],
        ["hello", "account"],
    ]

    word2vec_model = Word2Vec(
        sentences=sentences,
        vector_size=10,
        window=2,
        min_count=1,
        workers=1,
        seed=42,
        epochs=5,
    )

    vocabulary = TicketVocabulary.build(
        ["hello payment delayed account"]
    )

    matrix = build_embedding_matrix(
        vocabulary,
        word2vec_model,
    )

    assert matrix.shape == (len(vocabulary), 10)

    payment_index = vocabulary.token_to_index["payment"]

    assert torch.allclose(
        matrix[payment_index],
        torch.tensor(
            word2vec_model.wv["payment"],
            dtype=torch.float32,
        ),
    )

def test_embedding_matrix_padding_vector_is_zero():
    word2vec_model = Word2Vec(
        sentences=[["hello", "payment"], ["payment", "hello"]],
        vector_size=10,
        min_count=1,
        workers=1,
        seed=42,
        epochs=5,
    )

    vocabulary = TicketVocabulary.build(["hello payment"])

    matrix = build_embedding_matrix(
        vocabulary,
        word2vec_model,
    )

    assert torch.all(matrix[PAD_INDEX] == 0)

def test_load_jsonl_reads_records(tmp_path):
    file_path = tmp_path / "sample.jsonl"

    records = sample_records()

    with file_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    loaded = load_jsonl(file_path)

    assert len(loaded) == 2
    assert loaded[0]["category"] == "Billing"
    assert TEXT_COLUMN in loaded[0]

def test_load_jsonl_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_jsonl(tmp_path / "missing.jsonl")

def test_load_jsonl_rejects_invalid_json(tmp_path):
    file_path = tmp_path / "invalid.jsonl"
    file_path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_jsonl(file_path)