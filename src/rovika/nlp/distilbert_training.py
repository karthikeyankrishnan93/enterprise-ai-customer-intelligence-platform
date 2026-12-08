"""Training pipeline for multi-task DistilBERT ticket classification."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

from rovika.nlp.distilbert_dataset import (
    LABEL_COLUMNS,
    MODEL_NAME,
    create_dataloaders,
    prepare_datasets,
)
from rovika.nlp.distilbert_model import build_distilbert_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIR = PROJECT_ROOT / "artifacts" / "nlp" / "distilbert"
REPORT_DIR = PROJECT_ROOT / "reports" / "nlp" / "distilbert"

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_distilbert_ticket_model.pt"
HISTORY_PATH = REPORT_DIR / "training_history.json"

DEFAULT_BATCH_SIZE = 8
DEFAULT_EPOCHS = 3
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_PATIENCE = 2
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_SEED = 42

DEFAULT_FREEZE_ENCODER_LAYERS = 5

def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set random seeds for reproducible training."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    """Select the available training device."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Move model inputs and targets to the selected device."""

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    labels = {
        column: batch[f"{column}_label"].to(device)
        for column in LABEL_COLUMNS
    }

    return input_ids, attention_mask, labels

def calculate_classification_metrics(
    actual: dict[str, list[int]],
    predicted: dict[str, list[int]],
) -> dict[str, dict[str, float]]:
    """Calculate accuracy and F1 metrics for all classification tasks."""

    results: dict[str, dict[str, float]] = {}

    for column in LABEL_COLUMNS:
        results[column] = {
            "accuracy": float(
                accuracy_score(actual[column], predicted[column])
            ),
            "macro_f1": float(
                f1_score(
                    actual[column],
                    predicted[column],
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    actual[column],
                    predicted[column],
                    average="weighted",
                    zero_division=0,
                )
            ),
        }

    return results

def run_training_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
) -> dict[str, Any]:
    """Run one complete training epoch."""

    model.train()

    total_loss = 0.0
    batch_count = 0

    actual = {column: [] for column in LABEL_COLUMNS}
    predicted = {column: [] for column in LABEL_COLUMNS}

    for batch in data_loader:
        input_ids, attention_mask, labels = move_batch_to_device(
            batch, device
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        loss = outputs["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss detected")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_grad_norm,
        )

        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

        for column in LABEL_COLUMNS:
            predictions = outputs["logits"][column].argmax(dim=1)

            actual[column].extend(
                labels[column].detach().cpu().tolist()
            )
            predicted[column].extend(
                predictions.detach().cpu().tolist()
            )

    if batch_count == 0:
        raise ValueError("Training DataLoader is empty")

    metrics = calculate_classification_metrics(actual, predicted)

    return {
        "loss": float(total_loss / batch_count),
        "metrics": metrics,
    }

def run_validation_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate the model on validation data without updating weights."""

    model.eval()

    total_loss = 0.0
    batch_count = 0

    actual = {column: [] for column in LABEL_COLUMNS}
    predicted = {column: [] for column in LABEL_COLUMNS}

    with torch.no_grad():
        for batch in data_loader:
            input_ids, attention_mask, labels = move_batch_to_device(
                batch, device
            )

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation loss detected")

            total_loss += loss.item()
            batch_count += 1

            for column in LABEL_COLUMNS:
                predictions = outputs["logits"][column].argmax(dim=1)

                actual[column].extend(
                    labels[column].detach().cpu().tolist()
                )
                predicted[column].extend(
                    predictions.detach().cpu().tolist()
                )

    if batch_count == 0:
        raise ValueError("Validation DataLoader is empty")

    metrics = calculate_classification_metrics(actual, predicted)

    return {
        "loss": float(total_loss / batch_count),
        "metrics": metrics,
    }

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    validation_loss: float,
    label_mappings: dict[str, dict[str, int]],
    model_name: str,
    max_length: int,
) -> None:
    """Save the best model checkpoint."""

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_loss": float(validation_loss),
        "label_mappings": label_mappings,
        "max_length": max_length,
        "label_columns": LABEL_COLUMNS,
        "freeze_encoder_layers": DEFAULT_FREEZE_ENCODER_LAYERS,
    }

    torch.save(checkpoint, CHECKPOINT_PATH)

    logger.info(
        "Best DistilBERT checkpoint saved: %s",
        CHECKPOINT_PATH,
    )

def save_training_history(history: dict[str, Any]) -> None:
    """Save training history as JSON."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)

    logger.info("Training history saved: %s", HISTORY_PATH)

def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    label_mappings: dict[str, dict[str, int]],
    model_name: str = MODEL_NAME,
    max_length: int = 128,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    patience: int = DEFAULT_PATIENCE,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fine-tune DistilBERT and save the best validation checkpoint."""

    if epochs <= 0:
        raise ValueError("epochs must be greater than zero")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero")

    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")

    if patience <= 0:
        raise ValueError("patience must be greater than zero")

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be greater than zero")

    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise ValueError(
            "Training and validation DataLoaders cannot be empty"
        )

    selected_device = device or get_device()
    model.to(selected_device)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("Model has no trainable parameters")

    optimizer = AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history: dict[str, Any] = {
        "model_name": model_name,
        "device": str(selected_device),
        "epochs_requested": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "batch_size": train_loader.batch_size,
        "train_samples": len(train_loader.dataset),
        "validation_samples": len(validation_loader.dataset),
        "freeze_encoder_layers": DEFAULT_FREEZE_ENCODER_LAYERS,
        "epochs": [],
        "best_epoch": None,
        "best_validation_loss": None,
    }

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        logger.info(
            "Starting DistilBERT epoch %s/%s",
            epoch,
            epochs,
        )

        train_result = run_training_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            device=selected_device,
            max_grad_norm=max_grad_norm,
        )

        validation_result = run_validation_epoch(
            model=model,
            data_loader=validation_loader,
            device=selected_device,
        )

        epoch_result = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "validation_loss": validation_result["loss"],
            "train_metrics": train_result["metrics"],
            "validation_metrics": validation_result["metrics"],
        }

        history["epochs"].append(epoch_result)

        logger.info(
            "Epoch %s | train_loss=%.4f | validation_loss=%.4f",
            epoch,
            train_result["loss"],
            validation_result["loss"],
        )

        if validation_result["loss"] < best_validation_loss:
            best_validation_loss = validation_result["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_loss=best_validation_loss,
                label_mappings=label_mappings,
                model_name=model_name,
                max_length=max_length,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            logger.info(
                "Early stopping triggered at epoch %s",
                epoch,
            )
            break

    if best_epoch == 0:
        raise RuntimeError(
            "Training did not produce a valid checkpoint"
        )

    history["best_epoch"] = best_epoch
    history["best_validation_loss"] = float(best_validation_loss)

    save_training_history(history)

    logger.info(
        "Training completed. Best epoch=%s, validation_loss=%.4f",
        best_epoch,
        best_validation_loss,
    )

    return history

def main() -> None:
    """Prepare datasets, fine-tune DistilBERT and save artifacts."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    set_seed()

    logger.info("Preparing DistilBERT datasets")

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        _tokenizer,
        label_mappings,
    ) = prepare_datasets()

    train_loader, validation_loader, _test_loader = create_dataloaders(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        batch_size=DEFAULT_BATCH_SIZE,
    )

    logger.info("Building partially fine-tuned DistilBERT model")

    model = build_distilbert_model(
        label_mappings=label_mappings,
        model_name=MODEL_NAME,
        dropout=0.3,
        freeze_encoder=False,
        freeze_encoder_layers=DEFAULT_FREEZE_ENCODER_LAYERS,
    )

    train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        label_mappings=label_mappings,
        model_name=MODEL_NAME,
        max_length=128,
        epochs=DEFAULT_EPOCHS,
        learning_rate=DEFAULT_LEARNING_RATE,
        weight_decay=DEFAULT_WEIGHT_DECAY,
        patience=DEFAULT_PATIENCE,
    )

if __name__ == "__main__":
    main()