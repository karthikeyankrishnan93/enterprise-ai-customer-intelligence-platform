import json
import logging
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from rovika.nlp.pytorch_dataset import LABEL_COLUMNS
from rovika.nlp.pytorch_model import prepare_model_and_loaders

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIR = PROJECT_ROOT / "artifacts/nlp/pytorch"
REPORT_DIR = PROJECT_ROOT / "reports/nlp/pytorch"

RANDOM_STATE = 42
DEFAULT_EPOCHS = 10
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_PATIENCE = 3
DEFAULT_GRADIENT_CLIP = 1.0

def set_seed(seed: int = RANDOM_STATE) -> None:
    """Set random seeds for reproducible training."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def calculate_metrics(
    predictions: dict[str, list[int]],
    targets: dict[str, list[int]],
    label_mappings: dict[str, dict[str, int]],
) -> dict:
    """Calculate accuracy and macro F1 for every classification task."""

    results = {}

    for column in LABEL_COLUMNS:
        if not targets[column]:
            raise ValueError(
                f"No evaluation samples available for '{column}'."
            )

        number_of_classes = len(label_mappings[column])

        results[column] = {
            "accuracy": float(
                accuracy_score(
                    targets[column],
                    predictions[column],
                )
            ),
            "macro_f1": float(
                f1_score(
                    targets[column],
                    predictions[column],
                    labels=list(range(number_of_classes)),
                    average="macro",
                    zero_division=0,
                )
            ),
        }

    return results

def run_epoch(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
    gradient_clip: float = DEFAULT_GRADIENT_CLIP,
) -> tuple[float, dict, dict]:
    """Run one training or validation epoch."""

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    predictions = {column: [] for column in LABEL_COLUMNS}
    targets = {column: [] for column in LABEL_COLUMNS}

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)

        labels = {
            column: batch["labels"][column].to(device)
            for column in LABEL_COLUMNS
        }

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            outputs = model(input_ids)

            task_losses = [
                criterion(outputs[column], labels[column])
                for column in LABEL_COLUMNS
            ]

            loss = torch.stack(task_losses).mean()

            if is_training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=gradient_clip,
                )

                optimizer.step()

        batch_size = input_ids.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        for column in LABEL_COLUMNS:
            predicted_labels = outputs[column].argmax(dim=1)

            predictions[column].extend(
                predicted_labels.detach().cpu().tolist()
            )

            targets[column].extend(
                labels[column].detach().cpu().tolist()
            )

    if total_samples == 0:
        raise ValueError("DataLoader contains no samples.")

    average_loss = total_loss / total_samples

    return average_loss, predictions, targets

def train_model(
    model: nn.Module,
    train_loader,
    validation_loader,
    label_mappings: dict[str, dict[str, int]],
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    patience: int = DEFAULT_PATIENCE,
    device: str | None = None,
) -> dict:
    """Train the multi-task BiLSTM and save the best checkpoint."""

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if patience < 1:
        raise ValueError("patience must be at least 1.")

    for column in LABEL_COLUMNS:
        if column not in label_mappings or not label_mappings[column]:
            raise ValueError(
                f"Missing or empty label mapping for '{column}'."
            )

    set_seed()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    selected_device = torch.device(device)

    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    model = model.to(selected_device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = CHECKPOINT_DIR / "best_ticket_bilstm.pt"
    report_path = REPORT_DIR / "training_history.json"

    history = []
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    logger.info(
        "Starting PyTorch training on %s for up to %s epochs.",
        selected_device,
        epochs,
    )

    for epoch in range(1, epochs + 1):
        train_loss, _, _ = run_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            device=selected_device,
            optimizer=optimizer,
        )

        validation_loss, validation_predictions, validation_targets = (
            run_epoch(
                model=model,
                data_loader=validation_loader,
                criterion=criterion,
                device=selected_device,
            )
        )

        validation_metrics = calculate_metrics(
            validation_predictions,
            validation_targets,
            label_mappings,
        )

        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_metrics": validation_metrics,
        }

        history.append(epoch_result)

        logger.info(
            "Epoch %s/%s | train_loss=%.4f | validation_loss=%.4f",
            epoch,
            epochs,
            train_loss,
            validation_loss,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            # Clone tensors so the checkpoint keeps the best weights.
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            checkpoint = {
                "model_state_dict": best_state,
                "epoch": best_epoch,
                "validation_loss": best_validation_loss,
                "label_mappings": label_mappings,
                "model_config": {
                    "hidden_size": model.lstm.hidden_size,
                    "num_layers": model.lstm.num_layers,
                    "embedding_dimension": model.embedding.embedding_dim,
                    "vocabulary_size": model.vocabulary_size,
                },
            }

            torch.save(checkpoint, checkpoint_path)

            logger.info(
                "Best checkpoint saved at epoch %s.",
                best_epoch,
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            logger.info(
                "Early stopping triggered after epoch %s.",
                epoch,
            )
            break

    report = {
        "device": str(selected_device),
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "checkpoint": str(checkpoint_path),
        "history": history,
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    logger.info("Training report saved at %s.", report_path)

    return report

def load_best_checkpoint(
    model: nn.Module,
    checkpoint_path: Path = CHECKPOINT_DIR / "best_ticket_bilstm.pt",
    device: str = "cpu",
) -> dict:
    """Load the saved best model checkpoint."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info(
        "Loaded checkpoint from epoch %s.",
        checkpoint["epoch"],
    )

    return checkpoint

def main() -> None:
    """Prepare datasets and start model training."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    (
        model,
        train_loader,
        validation_loader,
        test_loader,
        vocabulary,
        label_mappings,
    ) = prepare_model_and_loaders(batch_size=32)

    report = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        label_mappings=label_mappings,
        epochs=DEFAULT_EPOCHS,
        learning_rate=DEFAULT_LEARNING_RATE,
        patience=DEFAULT_PATIENCE,
    )

    print("\n========== PYTORCH TRAINING SUMMARY ==========")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(validation_loader.dataset)}")
    print(f"Test samples reserved: {len(test_loader.dataset)}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Best epoch: {report['best_epoch']}")
    print(
        "Best validation loss: "
        f"{report['best_validation_loss']:.4f}"
    )
    print(f"Checkpoint: {report['checkpoint']}")

if __name__ == "__main__":
    main()