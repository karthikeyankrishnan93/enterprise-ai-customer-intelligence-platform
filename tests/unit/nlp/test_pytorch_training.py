import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from rovika.nlp.pytorch_dataset import LABEL_COLUMNS
from rovika.nlp.pytorch_model import TicketBiLSTM
from rovika.nlp.pytorch_training import (
    calculate_metrics,
    run_epoch,
    train_model,
    load_best_checkpoint,
)


@pytest.fixture
def label_mappings():
    return {
        "category": {"Account": 0, "Billing": 1},
        "priority": {"High": 0, "Low": 1},
        "sentiment": {"Negative": 0, "Positive": 1},
        "intent": {"Complaint": 0, "Request": 1},
    }


@pytest.fixture
def model(label_mappings):
    torch.manual_seed(42)

    embedding_matrix = torch.randn(12, 10)
    embedding_matrix[0] = 0.0

    return TicketBiLSTM(
        embedding_matrix=embedding_matrix,
        label_mappings=label_mappings,
        hidden_size=4,
        dropout=0.0,
    )


def create_batch(batch_size=4, sequence_length=6):
    torch.manual_seed(42)

    input_ids = torch.randint(
        1,
        12,
        (batch_size, sequence_length),
    )

    labels = {
        "category": torch.randint(0, 2, (batch_size,)),
        "priority": torch.randint(0, 2, (batch_size,)),
        "sentiment": torch.randint(0, 2, (batch_size,)),
        "intent": torch.randint(0, 2, (batch_size,)),
    }

    return {
        "input_ids": input_ids,
        "labels": labels,
    }


def create_loader(number_of_samples=8, batch_size=4):
    batches = []

    for start in range(0, number_of_samples, batch_size):
        batches.append(create_batch(batch_size=batch_size))

    class MockTicketDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(batches) * batch_size

        def __getitem__(self, index):
            batch_index = index // batch_size
            item_index = index % batch_size

            batch = batches[batch_index]

            return {
                "input_ids": batch["input_ids"][item_index],
                "labels": {
                    column: batch["labels"][column][item_index]
                    for column in LABEL_COLUMNS
                },
            }

    return DataLoader(
        MockTicketDataset(),
        batch_size=batch_size,
        shuffle=False,
    )


def test_calculate_metrics_returns_all_tasks(label_mappings):
    predictions = {
        column: [0, 1, 0, 1]
        for column in LABEL_COLUMNS
    }

    targets = {
        column: [0, 1, 1, 1]
        for column in LABEL_COLUMNS
    }

    results = calculate_metrics(
        predictions,
        targets,
        label_mappings,
    )

    assert set(results.keys()) == set(LABEL_COLUMNS)

    for column in LABEL_COLUMNS:
        assert "accuracy" in results[column]
        assert "macro_f1" in results[column]
        assert 0.0 <= results[column]["accuracy"] <= 1.0
        assert 0.0 <= results[column]["macro_f1"] <= 1.0


def test_calculate_metrics_rejects_empty_targets(label_mappings):
    predictions = {column: [] for column in LABEL_COLUMNS}
    targets = {column: [] for column in LABEL_COLUMNS}

    with pytest.raises(ValueError):
        calculate_metrics(
            predictions,
            targets,
            label_mappings,
        )


def test_run_epoch_validation_returns_loss_and_metrics(model):
    loader = create_loader()
    criterion = nn.CrossEntropyLoss()

    loss, predictions, targets = run_epoch(
        model=model,
        data_loader=loader,
        criterion=criterion,
        device=torch.device("cpu"),
    )

    assert loss >= 0
    assert set(predictions.keys()) == set(LABEL_COLUMNS)
    assert set(targets.keys()) == set(LABEL_COLUMNS)

    for column in LABEL_COLUMNS:
        assert len(predictions[column]) == 8
        assert len(targets[column]) == 8


def test_run_epoch_training_updates_weights(model):
    loader = create_loader()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    run_epoch(
        model=model,
        data_loader=loader,
        criterion=criterion,
        device=torch.device("cpu"),
        optimizer=optimizer,
    )

    changed = any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )

    assert changed


def test_run_epoch_rejects_empty_loader(model):
    empty_loader = DataLoader(
        TensorDataset(torch.empty((0, 6), dtype=torch.long)),
        batch_size=4,
    )

    with pytest.raises((KeyError, ValueError)):
        run_epoch(
            model=model,
            data_loader=empty_loader,
            criterion=nn.CrossEntropyLoss(),
            device=torch.device("cpu"),
        )


def test_train_model_saves_checkpoint(
    model,
    label_mappings,
    tmp_path,
    monkeypatch,
):
    import rovika.nlp.pytorch_training as training_module

    monkeypatch.setattr(
        training_module,
        "CHECKPOINT_DIR",
        tmp_path / "checkpoints",
    )

    monkeypatch.setattr(
        training_module,
        "REPORT_DIR",
        tmp_path / "reports",
    )

    loader = create_loader()

    report = train_model(
        model=model,
        train_loader=loader,
        validation_loader=loader,
        label_mappings=label_mappings,
        epochs=2,
        learning_rate=0.001,
        patience=2,
        device="cpu",
    )

    checkpoint_path = tmp_path / "checkpoints" / "best_ticket_bilstm.pt"
    report_path = tmp_path / "reports" / "training_history.json"

    assert checkpoint_path.exists()
    assert report_path.exists()
    assert report["epochs_completed"] >= 1
    assert report["best_epoch"] >= 1


def test_load_best_checkpoint_restores_weights(
    model,
    label_mappings,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    saved_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    torch.save(
        {
            "model_state_dict": saved_state,
            "epoch": 2,
            "validation_loss": 0.5,
            "label_mappings": label_mappings,
            "model_config": {
                "hidden_size": model.lstm.hidden_size,
                "num_layers": model.lstm.num_layers,
                "embedding_dimension": model.embedding.embedding_dim,
                "vocabulary_size": model.vocabulary_size,
            },
        },
        checkpoint_path,
    )

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)

    checkpoint = load_best_checkpoint(
        model,
        checkpoint_path=checkpoint_path,
        device="cpu",
    )

    assert checkpoint["epoch"] == 2
    assert model.training is False

    for key, value in model.state_dict().items():
        assert torch.equal(value.cpu(), saved_state[key])


def test_load_checkpoint_rejects_missing_file(model, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_best_checkpoint(
            model,
            checkpoint_path=tmp_path / "missing.pt",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"learning_rate": 0},
        {"patience": 0},
    ],
)
def test_train_model_rejects_invalid_configuration(
    model,
    label_mappings,
    kwargs,
):
    loader = create_loader()

    with pytest.raises(ValueError):
        train_model(
            model=model,
            train_loader=loader,
            validation_loader=loader,
            label_mappings=label_mappings,
            **kwargs,
        )


def test_train_model_rejects_missing_label_mapping(model):
    loader = create_loader()

    with pytest.raises(ValueError):
        train_model(
            model=model,
            train_loader=loader,
            validation_loader=loader,
            label_mappings={"category": {"Account": 0}},
            epochs=1,
            device="cpu",
        )


def test_training_uses_validation_for_checkpoint_selection(
    model,
    label_mappings,
    tmp_path,
    monkeypatch,
):
    import rovika.nlp.pytorch_training as training_module

    monkeypatch.setattr(
        training_module,
        "CHECKPOINT_DIR",
        tmp_path / "checkpoints",
    )

    monkeypatch.setattr(
        training_module,
        "REPORT_DIR",
        tmp_path / "reports",
    )

    loader = create_loader()

    report = train_model(
        model=model,
        train_loader=loader,
        validation_loader=loader,
        label_mappings=label_mappings,
        epochs=3,
        patience=3,
        device="cpu",
    )

    assert report["best_validation_loss"] < float("inf")
    assert report["best_epoch"] in range(1, report["epochs_completed"] + 1)


def test_checkpoint_load_sets_model_to_evaluation_mode(
    model,
    label_mappings,
    tmp_path,
):
    checkpoint_path = tmp_path / "checkpoint.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "validation_loss": 0.7,
            "label_mappings": label_mappings,
            "model_config": {
                "hidden_size": model.lstm.hidden_size,
                "num_layers": model.lstm.num_layers,
                "embedding_dimension": model.embedding.embedding_dim,
                "vocabulary_size": model.vocabulary_size,
            },
        },
        checkpoint_path,
    )

    model.train()

    load_best_checkpoint(
        model,
        checkpoint_path=checkpoint_path,
    )

    assert not model.training