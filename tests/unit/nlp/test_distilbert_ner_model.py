"""Unit tests for the DistilBERT NER model."""

import pytest
import torch
from rovika.nlp.distilbert_ner_dataset import (
    LABEL_TO_ID,
    NUM_NER_LABELS,
)
from rovika.nlp.distilbert_ner_model import (
    build_ner_model,
    calculate_ner_loss,
    forward_ner,
)

@pytest.fixture(scope="module")
def ner_model():
    """Build one real DistilBERT NER model for model tests."""
    return build_ner_model()

def test_build_ner_model_has_seven_labels(ner_model):
    assert ner_model.config.num_labels == NUM_NER_LABELS
    assert ner_model.config.num_labels == 7

def test_build_ner_model_has_correct_label_mappings(ner_model):
    assert ner_model.config.label2id == LABEL_TO_ID

def test_build_ner_model_has_trainable_parameters(ner_model):
    trainable = [
        parameter
        for parameter in ner_model.parameters()
        if parameter.requires_grad
    ]

    assert trainable
    assert sum(parameter.numel() for parameter in trainable) > 0

def test_build_ner_model_invalid_dropout():
    with pytest.raises(ValueError, match="dropout"):
        build_ner_model(dropout=1.0)

def test_forward_ner_output_shape(ner_model):
    ner_model.eval()

    input_ids = torch.randint(0, 1000, (2, 16))
    attention_mask = torch.ones((2, 16), dtype=torch.long)

    with torch.no_grad():
        outputs = forward_ner(
            model=ner_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    assert outputs["logits"].shape == (2, 16, NUM_NER_LABELS)

def test_forward_ner_returns_loss(ner_model):
    ner_model.eval()

    input_ids = torch.randint(0, 1000, (2, 16))
    attention_mask = torch.ones((2, 16), dtype=torch.long)

    labels = torch.full((2, 16), LABEL_TO_ID["O"])
    labels[:, 0] = -100

    outputs = forward_ner(
        model=ner_model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    assert "loss" in outputs
    assert torch.isfinite(outputs["loss"])
    assert outputs["loss"].item() > 0

def test_calculate_ner_loss_ignores_special_tokens():
    logits = torch.randn(2, 4, NUM_NER_LABELS)
    labels = torch.tensor([
        [-100, 0, 1, 2],
        [-100, 0, 3, 4],
    ])

    loss = calculate_ner_loss(logits, labels)

    assert torch.isfinite(loss)
    assert loss.item() > 0

def test_calculate_ner_loss_rejects_wrong_dimensions():
    logits = torch.randn(2, NUM_NER_LABELS)

    labels = torch.tensor([
        [0, 1],
        [2, 3],
    ])

    with pytest.raises(ValueError, match="logits must have shape"):
        calculate_ner_loss(logits, labels)

def test_calculate_ner_loss_rejects_mismatched_shapes():
    logits = torch.randn(2, 4, NUM_NER_LABELS)
    labels = torch.zeros((2, 3), dtype=torch.long)

    with pytest.raises(ValueError, match="dimensions must match"):
        calculate_ner_loss(logits, labels)

def test_calculate_ner_loss_rejects_wrong_label_count():
    logits = torch.randn(2, 4, 5)
    labels = torch.zeros((2, 4), dtype=torch.long)

    with pytest.raises(ValueError, match="Expected 7 NER labels"):
        calculate_ner_loss(logits, labels)

def test_calculate_ner_loss_rejects_all_ignored_labels():
    logits = torch.randn(2, 4, NUM_NER_LABELS)
    labels = torch.full((2, 4), -100)

    with pytest.raises(ValueError, match="No valid token labels"):
        calculate_ner_loss(logits, labels)

def test_forward_ner_rejects_invalid_input_dimensions(ner_model):
    input_ids = torch.ones((2, 4, 3), dtype=torch.long)
    attention_mask = torch.ones((2, 4), dtype=torch.long)

    with pytest.raises(ValueError, match="input_ids must have shape"):
        forward_ner(
            ner_model,
            input_ids,
            attention_mask,
        )

def test_forward_ner_rejects_mismatched_attention_mask(ner_model):
    input_ids = torch.ones((2, 4), dtype=torch.long)
    attention_mask = torch.ones((2, 3), dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask shape"):
        forward_ner(
            ner_model,
            input_ids,
            attention_mask,
        )

def test_forward_ner_rejects_mismatched_labels(ner_model):
    input_ids = torch.ones((2, 4), dtype=torch.long)
    attention_mask = torch.ones((2, 4), dtype=torch.long)
    labels = torch.zeros((2, 3), dtype=torch.long)

    with pytest.raises(ValueError, match="labels shape"):
        forward_ner(
            ner_model,
            input_ids,
            attention_mask,
            labels,
        )