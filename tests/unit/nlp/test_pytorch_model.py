import pytest
import torch
from torch.utils.data import TensorDataset
from rovika.nlp.pytorch_model import (
    TicketBiLSTM,
    build_model,
    create_dataloaders,
)
from rovika.nlp.pytorch_dataset import LABEL_COLUMNS, PAD_INDEX

@pytest.fixture
def embedding_matrix():
    torch.manual_seed(42)
    matrix = torch.randn(12, 50)
    matrix[PAD_INDEX] = 0.0
    return matrix

@pytest.fixture
def label_mappings():
    return {
        "category": {"Account": 0, "Billing": 1, "Technical": 2},
        "priority": {"High": 0, "Low": 1},
        "sentiment": {"Negative": 0, "Neutral": 1, "Positive": 2},
        "intent": {"Complaint": 0, "Question": 1},
    }

@pytest.fixture
def model(embedding_matrix, label_mappings):
    return TicketBiLSTM(
        embedding_matrix=embedding_matrix,
        label_mappings=label_mappings,
        hidden_size=16,
        dropout=0.2,
    )

def test_model_initializes_successfully(model):
    assert isinstance(model, TicketBiLSTM)
    assert model.embedding.embedding_dim == 50

def test_model_has_four_classification_heads(model):
    assert set(model.classification_heads.keys()) == set(LABEL_COLUMNS)

def test_model_forward_returns_all_four_predictions(model):
    input_ids = torch.randint(1, 12, (4, 20))

    outputs = model(input_ids)

    assert set(outputs.keys()) == set(LABEL_COLUMNS)

def test_model_output_shapes(model):
    input_ids = torch.randint(1, 12, (4, 20))

    outputs = model(input_ids)

    assert outputs["category"].shape == (4, 3)
    assert outputs["priority"].shape == (4, 2)
    assert outputs["sentiment"].shape == (4, 3)
    assert outputs["intent"].shape == (4, 2)

def test_model_supports_padding_tokens(model):
    input_ids = torch.tensor(
        [
            [2, 3, 4, 0, 0],
            [5, 6, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    outputs = model(input_ids)

    for column in LABEL_COLUMNS:
        assert torch.isfinite(outputs[column]).all()

def test_model_supports_all_padding_input(model):
    input_ids = torch.zeros((2, 10), dtype=torch.long)

    outputs = model(input_ids)

    for column in LABEL_COLUMNS:
        assert torch.isfinite(outputs[column]).all()

def test_model_rejects_invalid_input_dimensions(model):
    input_ids = torch.tensor([1, 2, 3])

    with pytest.raises(ValueError):
        model(input_ids)

def test_model_rejects_invalid_embedding_dimensions(label_mappings):
    invalid_embeddings = torch.randn(10)

    with pytest.raises(ValueError):
        TicketBiLSTM(
            embedding_matrix=invalid_embeddings,
            label_mappings=label_mappings,
        )

@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_size": 0},
        {"num_layers": 0},
        {"dropout": 1.0},
        {"dropout": -0.1},
    ],
)
def test_model_rejects_invalid_configuration(
    embedding_matrix,
    label_mappings,
    kwargs,
):
    with pytest.raises(ValueError):
        TicketBiLSTM(
            embedding_matrix=embedding_matrix,
            label_mappings=label_mappings,
            **kwargs,
        )

def test_model_rejects_missing_label_mapping(embedding_matrix):
    incomplete_mappings = {
        "category": {"Billing": 0},
        "priority": {"High": 0},
    }

    with pytest.raises(ValueError):
        TicketBiLSTM(
            embedding_matrix=embedding_matrix,
            label_mappings=incomplete_mappings,
        )

def test_pretrained_embeddings_are_loaded(embedding_matrix, label_mappings):
    model = build_model(
        embedding_matrix,
        label_mappings,
        freeze_embeddings=True,
    )

    assert torch.allclose(
        model.embedding.weight,
        embedding_matrix,
    )
    assert model.embedding.weight.requires_grad is False

def test_trainable_embeddings_configuration(embedding_matrix, label_mappings):
    model = build_model(
        embedding_matrix,
        label_mappings,
        freeze_embeddings=False,
    )

    assert model.embedding.weight.requires_grad is True

def test_create_dataloaders_returns_three_loaders():
    train_dataset = TensorDataset(torch.arange(10))
    validation_dataset = TensorDataset(torch.arange(4))
    test_dataset = TensorDataset(torch.arange(3))

    train_loader, validation_loader, test_loader = create_dataloaders(
        train_dataset,
        validation_dataset,
        test_dataset,
        batch_size=4,
    )

    assert len(train_loader.dataset) == 10
    assert len(validation_loader.dataset) == 4
    assert len(test_loader.dataset) == 3

def test_dataloader_batch_size():
    dataset = TensorDataset(torch.arange(10))

    train_loader, _, _ = create_dataloaders(
        dataset,
        dataset,
        dataset,
        batch_size=4,
    )

    first_batch = next(iter(train_loader))

    assert first_batch[0].shape[0] == 4

def test_dataloader_rejects_invalid_batch_size():
    dataset = TensorDataset(torch.arange(5))

    with pytest.raises(ValueError):
        create_dataloaders(
            dataset,
            dataset,
            dataset,
            batch_size=0,
        )

def test_model_forward_supports_batch_size_one(model):
    input_ids = torch.randint(1, 12, (1, 15))

    outputs = model(input_ids)

    for column in LABEL_COLUMNS:
        assert outputs[column].shape[0] == 1

def test_model_outputs_are_finite(model):
    input_ids = torch.randint(1, 12, (3, 20))

    outputs = model(input_ids)

    for column in LABEL_COLUMNS:
        assert torch.isfinite(outputs[column]).all()