"""Training pipeline for DistilBERT token-level NER."""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from rovika.nlp.distilbert_ner_dataset import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    MAX_LENGTH,
    MODEL_NAME,
    create_dataloaders,
    prepare_datasets,
)
from rovika.nlp.distilbert_ner_model import (
    build_ner_model,
    forward_ner,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIR = (
    PROJECT_ROOT / "artifacts" / "nlp" / "distilbert_ner"
)
REPORT_DIR = (
    PROJECT_ROOT / "reports" / "nlp" / "distilbert_ner"
)

CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "best_distilbert_ner_model.pt"
)
HISTORY_PATH = REPORT_DIR / "training_history.json"

DEFAULT_EPOCHS = 3
DEFAULT_BATCH_SIZE = 8
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_PATIENCE = 2
DEFAULT_MAX_GRAD_NORM = 1.0

def configure_logging() -> None:
    """Configure training logs."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

def freeze_lower_layers(model: torch.nn.Module) -> int:
    """Freeze embeddings and the first five DistilBERT layers."""

    if not hasattr(model, "distilbert"):
        raise ValueError(
            "Expected a DistilBERT token classification model"
        )

    encoder = model.distilbert

    for parameter in encoder.embeddings.parameters():
        parameter.requires_grad = False

    layers = encoder.transformer.layer

    if len(layers) < 6:
        raise ValueError(
            "Expected at least six DistilBERT transformer layers"
        )

    for layer in layers[:5]:
        for parameter in layer.parameters():
            parameter.requires_grad = False

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    if trainable_parameters == 0:
        raise RuntimeError(
            "No trainable parameters remain after freezing"
        )

    logger.info(
        "Frozen embeddings and first five transformer layers"
    )
    logger.info(
        "Trainable parameters: %s",
        f"{trainable_parameters:,}",
    )

    return trainable_parameters

def run_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: AdamW | None,
    device: torch.device,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
) -> float:
    """Run one training or validation epoch."""

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = forward_ner(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs.get("loss")

            if loss is None:
                raise RuntimeError(
                    "Model did not return a loss during NER training"
                )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected during NER training"
                )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_grad_norm,
                )

                optimizer.step()

        total_loss += loss.detach().item()
        total_batches += 1

    if total_batches == 0:
        raise RuntimeError(
            "DataLoader produced no batches"
        )

    return total_loss / total_batches

def save_checkpoint(
    model: torch.nn.Module,
    epoch: int,
    validation_loss: float,
    trainable_parameters: int,
) -> None:
    """Save the best model checkpoint."""

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "epoch": epoch,
        "validation_loss": validation_loss,
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "model_state_dict": model.state_dict(),
        "label_to_id": LABEL_TO_ID,
        "id_to_label": ID_TO_LABEL,
        "trainable_parameters": trainable_parameters,
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH,
    )

    logger.info(
        "Best checkpoint saved: %s",
        CHECKPOINT_PATH,
    )

def save_training_history(
    history: dict[str, Any],
) -> None:
    """Save epoch metrics and training configuration."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with HISTORY_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            history,
            file,
            indent=4,
        )

    logger.info(
        "Training history saved: %s",
        HISTORY_PATH,
    )

def train_ner_model(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    patience: int = DEFAULT_PATIENCE,
) -> dict[str, Any]:
    """Train and save the best DistilBERT NER model."""

    if epochs <= 0:
        raise ValueError("epochs must be greater than zero")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero")

    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")

    if patience <= 0:
        raise ValueError("patience must be greater than zero")

    configure_logging()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Starting DistilBERT NER training")
    logger.info("Device: %s", device)

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        _,
    ) = prepare_datasets()

    (
        train_loader,
        validation_loader,
        _,
    ) = create_dataloaders(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
    )

    model = build_ner_model()

    trainable_parameters = freeze_lower_layers(model)

    model.to(device)

    optimizer = AdamW(
        (
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history: dict[str, Any] = {
        "model_name": MODEL_NAME,
        "task": "Named Entity Recognition",
        "entity_types": ["PERSON", "DATE", "MONEY"],
        "labels": list(LABEL_TO_ID.keys()),
        "device": str(device),
        "train_records": len(train_dataset),
        "validation_records": len(validation_dataset),
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "frozen_transformer_layers": 5,
        "trainable_parameters": trainable_parameters,
        "max_length": MAX_LENGTH,
        "epoch_metrics": [],
        "best_epoch": None,
        "best_validation_loss": None,
        "checkpoint": str(CHECKPOINT_PATH),
    }

    best_validation_loss = float("inf")
    best_epoch = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        logger.info(
            "Epoch %s/%s started",
            epoch,
            epochs,
        )

        train_loss = run_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
        )

        validation_loss = run_epoch(
            model=model,
            dataloader=validation_loader,
            optimizer=None,
            device=device,
        )

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }

        history["epoch_metrics"].append(epoch_metrics)

        logger.info(
            "Epoch %s | train_loss=%.6f | validation_loss=%.6f",
            epoch,
            train_loss,
            validation_loss,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                epoch=epoch,
                validation_loss=validation_loss,
                trainable_parameters=trainable_parameters,
            )
        else:
            epochs_without_improvement += 1

            logger.info(
                "No validation improvement: %s/%s",
                epochs_without_improvement,
                patience,
            )

        if epochs_without_improvement >= patience:
            logger.info(
                "Early stopping triggered at epoch %s",
                epoch,
            )
            break

    history["best_epoch"] = best_epoch
    history["best_validation_loss"] = best_validation_loss

    save_training_history(history)

    logger.info(
        "NER training completed. Best epoch: %s",
        best_epoch,
    )

    return history

if __name__ == "__main__":
    result = train_ner_model()

    print("\n========== NER TRAINING SUMMARY ==========")
    print(f"Best epoch: {result['best_epoch']}")
    print(
        "Best validation loss: "
        f"{result['best_validation_loss']:.6f}"
    )
    print(f"Checkpoint: {result['checkpoint']}")