"""Unit tests for the multi-task DistilBERT ticket classifier."""

import pytest
import torch
import torch.nn as nn
from rovika.nlp.distilbert_model import (
    LABEL_COLUMNS,
    DistilBERTTicketClassifier,
    build_distilbert_model,
)

@pytest.fixture
def label_mappings():
    return {
        "category": {
            "Account": 0,
            "Billing": 1,
            "Technical": 2,
        },
        "priority": {
            "Low": 0,
            "Medium": 1,
            "High": 2,
        },
        "sentiment": {
            "Negative": 0,
            "Neutral": 1,
            "Positive": 2,
        },
        "intent": {
            "Complaint": 0,
            "Question": 1,
            "Request": 2,
        },
    }

@pytest.fixture
def model(label_mappings):
    return build_distilbert_model(
        label_mappings=label_mappings,
        dropout=0.3,
    )

@pytest.fixture
def dummy_batch():
    batch_size = 2
    sequence_length = 16

    input_ids = torch.randint(
        low=0,
        high=1000,
        size=(batch_size, sequence_length),
    )

    attention_mask = torch.ones(
        batch_size,
        sequence_length,
        dtype=torch.long,
    )

    labels = {
        "category": torch.tensor([0, 1]),
        "priority": torch.tensor([1, 2]),
        "sentiment": torch.tensor([0, 2]),
        "intent": torch.tensor([1, 0]),
    }

    return input_ids, attention_mask, labels

def test_model_initialization(model):
    assert isinstance(model, DistilBERTTicketClassifier)
    assert model.encoder is not None

def test_model_has_four_classification_heads(model):
    assert set(model.classifiers.keys()) == set(LABEL_COLUMNS)

def test_model_output_contains_all_tasks(model, dummy_batch):
    input_ids, attention_mask, _ = dummy_batch

    model.eval()

    with torch.no_grad():
        output = model(input_ids, attention_mask)

    assert "logits" in output
    assert set(output["logits"].keys()) == set(LABEL_COLUMNS)

def test_output_shapes(model, dummy_batch):
    input_ids, attention_mask, _ = dummy_batch

    model.eval()

    with torch.no_grad():
        output = model(input_ids, attention_mask)

    expected_classes = {
        "category": 3,
        "priority": 3,
        "sentiment": 3,
        "intent": 3,
    }

    for column, class_count in expected_classes.items():
        assert output["logits"][column].shape == (2, class_count)

def test_loss_is_calculated(model, dummy_batch):
    input_ids, attention_mask, labels = dummy_batch

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    assert "loss" in output
    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])
    assert output["loss"].item() > 0

def test_individual_task_losses(model, dummy_batch):
    input_ids, attention_mask, labels = dummy_batch

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    assert set(output["task_losses"].keys()) == set(LABEL_COLUMNS)

    for loss in output["task_losses"].values():
        assert torch.isfinite(loss)
        assert loss.item() > 0

def test_combined_loss_is_mean_of_task_losses(model, dummy_batch):
    input_ids, attention_mask, labels = dummy_batch

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    expected_loss = torch.stack(
        list(output["task_losses"].values())
    ).mean()

    assert torch.allclose(output["loss"], expected_loss)

def test_backward_pass(model, dummy_batch):
    input_ids, attention_mask, labels = dummy_batch

    model.train()

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    output["loss"].backward()

    assert model.classifiers["category"].weight.grad is not None
    assert model.classifiers["priority"].weight.grad is not None
    assert model.classifiers["sentiment"].weight.grad is not None
    assert model.classifiers["intent"].weight.grad is not None

def test_encoder_can_be_frozen(label_mappings):
    model = build_distilbert_model(
        label_mappings=label_mappings,
        freeze_encoder=True,
    )

    assert all(
        not parameter.requires_grad
        for parameter in model.encoder.parameters()
    )

    assert any(
        parameter.requires_grad
        for parameter in model.classifiers.parameters()
    )

def test_invalid_dropout_raises_error():
    with pytest.raises(ValueError):
        DistilBERTTicketClassifier(dropout=1.5)

def test_missing_label_mapping_raises_error():
    with pytest.raises(ValueError):
        build_distilbert_model(
            label_mappings={"category": {"Technical": 0}}
        )

def test_invalid_input_dimensions(model):
    input_ids = torch.ones(10, dtype=torch.long)
    attention_mask = torch.ones(10, dtype=torch.long)

    with pytest.raises(ValueError):
        model(input_ids, attention_mask)

def test_attention_mask_shape_mismatch(model):
    input_ids = torch.ones((2, 16), dtype=torch.long)
    attention_mask = torch.ones((2, 10), dtype=torch.long)

    with pytest.raises(ValueError):
        model(input_ids, attention_mask)

def test_missing_target_label_raises_error(model, dummy_batch):
    input_ids, attention_mask, labels = dummy_batch
    labels.pop("intent")

    with pytest.raises(ValueError):
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

def test_custom_label_counts(label_mappings):
    model = build_distilbert_model(
        label_mappings=label_mappings,
    )

    assert model.label_counts["category"] == 3
    assert model.label_counts["priority"] == 3
    assert model.label_counts["sentiment"] == 3
    assert model.label_counts["intent"] == 3