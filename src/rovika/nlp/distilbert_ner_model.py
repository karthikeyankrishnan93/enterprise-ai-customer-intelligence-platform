"""DistilBERT token-classification model for ticket NER."""

from __future__ import annotations
import logging
import torch
from torch import nn
from transformers import (
    AutoConfig,
    DistilBertForTokenClassification,
)
from rovika.nlp.distilbert_ner_dataset import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    MODEL_NAME,
)

logger = logging.getLogger(__name__)

NUM_NER_LABELS = len(LABEL_TO_ID)

def build_ner_model(
    model_name: str = MODEL_NAME,
    dropout: float = 0.2,
) -> DistilBertForTokenClassification:
    """Initialize pretrained DistilBERT with a NER token-classification head."""

    if not 0.0 <= dropout < 1.0:
        raise ValueError(
            "dropout must be between 0.0 and 1.0"
        )

    config = AutoConfig.from_pretrained(model_name)

    config.num_labels = NUM_NER_LABELS
    config.id2label = ID_TO_LABEL
    config.label2id = LABEL_TO_ID

    config.dropout = dropout
    config.attention_dropout = dropout
    config.seq_classif_dropout = dropout

    model = DistilBertForTokenClassification.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
    )

    model.train()

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    logger.info(
        "Initialized DistilBERT NER model: model=%s, labels=%s, "
        "trainable_parameters=%s, total_parameters=%s",
        model_name,
        NUM_NER_LABELS,
        trainable_parameters,
        total_parameters,
    )

    return model

def calculate_ner_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Calculate token-level cross-entropy loss, ignoring special/padded tokens."""

    if logits.ndim != 3:
        raise ValueError(
            "logits must have shape (batch_size, sequence_length, num_labels)"
        )

    if labels.ndim != 2:
        raise ValueError(
            "labels must have shape (batch_size, sequence_length)"
        )

    if logits.shape[:2] != labels.shape:
        raise ValueError(
            "Logits and labels batch/sequence dimensions must match"
        )

    if logits.shape[-1] != NUM_NER_LABELS:
        raise ValueError(
            f"Expected {NUM_NER_LABELS} NER labels, "
            f"received {logits.shape[-1]}"
        )

    valid_positions = labels != -100

    if not torch.any(valid_positions):
        raise ValueError(
            "No valid token labels found for NER loss calculation"
        )

    loss_function = nn.CrossEntropyLoss(
        ignore_index=-100,
    )

    return loss_function(
        logits.reshape(-1, NUM_NER_LABELS),
        labels.reshape(-1),
    )

def forward_ner(
    model: DistilBertForTokenClassification,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run token-level NER inference or training."""

    if input_ids.ndim != 2:
        raise ValueError(
            "input_ids must have shape (batch_size, sequence_length)"
        )

    if attention_mask.shape != input_ids.shape:
        raise ValueError(
            "attention_mask shape must match input_ids shape"
        )

    if labels is not None and labels.shape != input_ids.shape:
        raise ValueError(
            "labels shape must match input_ids shape"
        )

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    result = {
        "logits": outputs.logits,
    }

    if labels is not None:
        result["loss"] = calculate_ner_loss(
            logits=outputs.logits,
            labels=labels,
        )

    return result