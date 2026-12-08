"""Multi-task DistilBERT model for support ticket classification."""

from __future__ import annotations
import logging
from typing import Any
import torch
import torch.nn as nn
from transformers import AutoModel

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "distilbert-base-uncased"

DEFAULT_LABEL_COUNTS = {
    "category": 5,
    "priority": 4,
    "sentiment": 3,
    "intent": 4,
}

LABEL_COLUMNS = ["category", "priority", "sentiment", "intent"]

class DistilBERTTicketClassifier(nn.Module):
    """DistilBERT classifier with four independent prediction heads."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        label_counts: dict[str, int] | None = None,
        dropout: float = 0.3,
        freeze_encoder: bool = False,
        freeze_encoder_layers: int = 0,
    ) -> None:
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be between 0.0 and 1.0")

        if freeze_encoder_layers < 0:
            raise ValueError("freeze_encoder_layers cannot be negative")

        self.label_counts = (
            label_counts.copy()
            if label_counts is not None
            else DEFAULT_LABEL_COUNTS.copy()
        )

        missing = set(LABEL_COLUMNS).difference(self.label_counts)
        if missing:
            raise ValueError(f"Missing label counts: {sorted(missing)}")

        for column in LABEL_COLUMNS:
            count = self.label_counts[column]

            if not isinstance(count, int) or count < 2:
                raise ValueError(
                    f"Label count for {column} must be an integer >= 2"
                )

        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)

        self.classifiers = nn.ModuleDict({
            column: nn.Linear(hidden_size, self.label_counts[column])
            for column in LABEL_COLUMNS
        })

        self.freeze_encoder = freeze_encoder
        self.freeze_encoder_layers = freeze_encoder_layers

        transformer_layers = self.encoder.transformer.layer
        total_layers = len(transformer_layers)

        if freeze_encoder_layers > total_layers:
            raise ValueError(
                f"Cannot freeze {freeze_encoder_layers} layers; "
                f"model has only {total_layers} layers"
            )

        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

        elif freeze_encoder_layers > 0:
            for parameter in self.encoder.embeddings.parameters():
                parameter.requires_grad = False

            for layer in transformer_layers[:freeze_encoder_layers]:
                for parameter in layer.parameters():
                    parameter.requires_grad = False

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        total_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        logger.info(
            "Initialized DistilBERT: model=%s, hidden_size=%s, "
            "label_counts=%s, frozen_layers=%s, "
            "trainable_parameters=%s, total_parameters=%s",
            model_name,
            hidden_size,
            self.label_counts,
            total_layers if freeze_encoder else freeze_encoder_layers,
            trainable_parameters,
            total_parameters,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Run DistilBERT and produce four classification outputs."""

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch_size, sequence_length]"
            )

        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                "attention_mask shape must match input_ids shape"
            )

        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        pooled_output = encoder_outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)

        logits = {
            column: self.classifiers[column](pooled_output)
            for column in LABEL_COLUMNS
        }

        result: dict[str, Any] = {"logits": logits}

        if labels is not None:
            missing = set(LABEL_COLUMNS).difference(labels)

            if missing:
                raise ValueError(
                    f"Missing target labels: {sorted(missing)}"
                )

            criterion = nn.CrossEntropyLoss()
            task_losses = []

            for column in LABEL_COLUMNS:
                targets = labels[column]

                if targets.ndim != 1:
                    raise ValueError(
                        f"{column} labels must have shape [batch_size]"
                    )

                if targets.shape[0] != input_ids.shape[0]:
                    raise ValueError(
                        f"{column} label batch size does not match input batch"
                    )

                task_losses.append(
                    criterion(logits[column], targets)
                )

            result["loss"] = torch.stack(task_losses).mean()
            result["task_losses"] = {
                column: loss
                for column, loss in zip(LABEL_COLUMNS, task_losses)
            }

        return result

def build_distilbert_model(
    label_mappings: dict[str, dict[str, int]],
    model_name: str = DEFAULT_MODEL_NAME,
    dropout: float = 0.3,
    freeze_encoder: bool = False,
    freeze_encoder_layers: int = 0,
) -> DistilBERTTicketClassifier:
    """Build the model using the dataset's label mappings."""

    label_counts = {}

    for column in LABEL_COLUMNS:
        if column not in label_mappings:
            raise ValueError(f"Missing label mapping for {column}")

        mapping = label_mappings[column]

        if not mapping:
            raise ValueError(f"Empty label mapping for {column}")

        label_counts[column] = len(mapping)

    return DistilBERTTicketClassifier(
        model_name=model_name,
        label_counts=label_counts,
        dropout=dropout,
        freeze_encoder=freeze_encoder,
        freeze_encoder_layers=freeze_encoder_layers,
    )