import json
import pytest
import torch
from torch.utils.data import DataLoader, Dataset
from rovika.nlp.pytorch_dataset import LABEL_COLUMNS
from rovika.nlp.pytorch_evaluation import (
    evaluate_model,
    save_evaluation_report,
)

class DummyTicketDataset(Dataset):
    """Small deterministic dataset for evaluation unit tests."""

    def __init__(self, size=8):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        expected_label = index % 2

        return {
            "input_ids": torch.tensor(
                [expected_label + 1, 2, 3, 0],
                dtype=torch.long,
            ),
            "labels": {
                column: torch.tensor(
                    expected_label,
                    dtype=torch.long,
                )
                for column in LABEL_COLUMNS
            },
        }

class DummyTicketModel(torch.nn.Module):
    """Deterministic model for testing evaluation logic."""

    def forward(self, input_ids):
        batch_size = input_ids.size(0)

        predictions = ((input_ids[:, 0] - 1) % 2).long()

        outputs = {}

        for column in LABEL_COLUMNS:
            logits = torch.zeros(
                batch_size,
                2,
                device=input_ids.device,
            )

            logits.scatter_(
                1,
                predictions.unsqueeze(1),
                5.0,
            )

            outputs[column] = logits

        return outputs

@pytest.fixture
def label_mappings():
    return {
        "category": {"Account": 0, "Billing": 1},
        "priority": {"High": 0, "Low": 1},
        "sentiment": {"Negative": 0, "Positive": 1},
        "intent": {"Complaint": 0, "Request": 1},
    }

def test_evaluate_model_returns_all_tasks(label_mappings):
    dataset = DummyTicketDataset(size=8)
    loader = DataLoader(dataset, batch_size=4)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    assert set(results.keys()) == set(LABEL_COLUMNS)

def test_evaluation_metrics_have_valid_ranges(label_mappings):
    dataset = DummyTicketDataset(size=8)
    loader = DataLoader(dataset, batch_size=4)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    for column in LABEL_COLUMNS:
        assert 0.0 <= results[column]["accuracy"] <= 1.0
        assert 0.0 <= results[column]["macro_f1"] <= 1.0
        assert 0.0 <= results[column]["weighted_f1"] <= 1.0

def test_evaluation_returns_confusion_matrices(label_mappings):
    dataset = DummyTicketDataset(size=8)
    loader = DataLoader(dataset, batch_size=4)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    for column in LABEL_COLUMNS:
        matrix = results[column]["confusion_matrix"]

        assert len(matrix) == 2
        assert all(len(row) == 2 for row in matrix)
        assert sum(sum(row) for row in matrix) == 8

def test_evaluation_returns_classification_report(label_mappings):
    dataset = DummyTicketDataset(size=8)
    loader = DataLoader(dataset, batch_size=4)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    for column in LABEL_COLUMNS:
        report = results[column]["classification_report"]

        assert "accuracy" in report
        assert "macro avg" in report
        assert "weighted avg" in report

def test_evaluation_records_sample_count(label_mappings):
    dataset = DummyTicketDataset(size=8)
    loader = DataLoader(dataset, batch_size=4)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    for column in LABEL_COLUMNS:
        assert results[column]["sample_count"] == 8

def test_evaluation_preserves_model_predictions(label_mappings):
    dataset = DummyTicketDataset(size=8)
    loader = DataLoader(dataset, batch_size=4)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    for column in LABEL_COLUMNS:
        assert results[column]["accuracy"] == 1.0
        assert results[column]["macro_f1"] == 1.0

def test_save_evaluation_report(tmp_path, monkeypatch):
    import rovika.nlp.pytorch_evaluation as evaluation_module

    monkeypatch.setattr(
        evaluation_module,
        "REPORT_DIR",
        tmp_path,
    )

    sample_results = {
        "category": {
            "accuracy": 0.90,
            "macro_f1": 0.88,
        }
    }

    report_path = save_evaluation_report(sample_results)

    assert report_path.exists()

    with report_path.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report == sample_results

def test_evaluation_does_not_enable_gradients(label_mappings):
    dataset = DummyTicketDataset(size=4)
    loader = DataLoader(dataset, batch_size=4)

    model = DummyTicketModel()

    evaluate_model(
        model=model,
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    assert model.training is False

def test_evaluation_class_names_follow_label_mapping_order(label_mappings):
    dataset = DummyTicketDataset(size=4)
    loader = DataLoader(dataset, batch_size=4)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    assert results["category"]["class_names"] == [
        "Account",
        "Billing",
    ]

def test_evaluation_supports_single_sample(label_mappings):
    dataset = DummyTicketDataset(size=1)
    loader = DataLoader(dataset, batch_size=1)

    results = evaluate_model(
        model=DummyTicketModel(),
        test_loader=loader,
        label_mappings=label_mappings,
        device="cpu",
    )

    for column in LABEL_COLUMNS:
        assert results[column]["sample_count"] == 1