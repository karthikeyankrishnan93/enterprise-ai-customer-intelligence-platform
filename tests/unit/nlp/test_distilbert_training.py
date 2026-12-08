"""Unit tests for DistilBERT NER training utilities."""

import json
import pytest
import torch
from rovika.nlp import distilbert_ner_training as training

class DummyEncoder:
    """Minimal DistilBERT-like encoder for layer-freezing tests."""

    def __init__(self):
        self.embeddings = torch.nn.Embedding(20, 8)
        self.transformer = type("Transformer", (), {})()
        self.transformer.layer = torch.nn.ModuleList(
            [torch.nn.Linear(8, 8) for _ in range(6)]
        )

class DummyNERModel(torch.nn.Module):
    """Minimal model with DistilBERT-like structure."""

    def __init__(self):
        super().__init__()
        self.distilbert = DummyEncoder()
        self.classifier = torch.nn.Linear(8, 7)

class DummyTokenClassifier(torch.nn.Module):
    """Small token classifier for testing the epoch loop."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(20, 8)
        self.classifier = torch.nn.Linear(8, 7)

    def forward(self, input_ids, attention_mask):
        embeddings = self.embedding(input_ids)
        return self.classifier(embeddings)

def dummy_forward_ner(model, input_ids, attention_mask, labels=None):
    """Mock forward_ner using the same dictionary contract as production."""

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    result = {"logits": logits}

    if labels is not None:
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        result["loss"] = loss

    return result

def make_token_dataloader(
    number_of_records=8,
    sequence_length=6,
    batch_size=4,
):
    """Create token-level NER batches with correct tensor shapes."""

    input_ids = torch.randint(
        0,
        20,
        (number_of_records, sequence_length),
    )

    attention_mask = torch.ones_like(input_ids)

    labels = torch.randint(
        0,
        7,
        (number_of_records, sequence_length),
    )

    labels[:, 0] = -100

    dataset = torch.utils.data.TensorDataset(
        input_ids,
        attention_mask,
        labels,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
    )

    class AdaptedLoader:
        def __iter__(self):
            for ids, mask, target_labels in loader:
                yield {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "labels": target_labels,
                }

    return AdaptedLoader()

def test_freeze_lower_layers_freezes_embeddings_and_first_five():
    model = DummyNERModel()

    trainable = training.freeze_lower_layers(model)

    assert trainable > 0

    assert all(
        not parameter.requires_grad
        for parameter in model.distilbert.embeddings.parameters()
    )

    for layer in model.distilbert.transformer.layer[:5]:
        assert all(
            not parameter.requires_grad
            for parameter in layer.parameters()
        )

    for parameter in model.distilbert.transformer.layer[5].parameters():
        assert parameter.requires_grad

    assert all(
        parameter.requires_grad
        for parameter in model.classifier.parameters()
    )

def test_freeze_lower_layers_rejects_invalid_model():
    model = torch.nn.Linear(4, 4)

    with pytest.raises(ValueError):
        training.freeze_lower_layers(model)

def test_freeze_lower_layers_rejects_insufficient_layers():
    model = DummyNERModel()

    model.distilbert.transformer.layer = torch.nn.ModuleList(
        [torch.nn.Linear(8, 8) for _ in range(4)]
    )

    with pytest.raises(ValueError):
        training.freeze_lower_layers(model)

def test_run_epoch_training_updates_model(monkeypatch):
    model = DummyTokenClassifier()

    monkeypatch.setattr(
        training,
        "forward_ner",
        dummy_forward_ner,
    )

    dataloader = make_token_dataloader()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01,
    )

    before = model.classifier.weight.detach().clone()

    loss = training.run_epoch(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    assert loss >= 0
    assert torch.isfinite(torch.tensor(loss))

    assert not torch.equal(
        before,
        model.classifier.weight.detach(),
    )

def test_run_epoch_validation_does_not_update_model(monkeypatch):
    model = DummyTokenClassifier()

    monkeypatch.setattr(
        training,
        "forward_ner",
        dummy_forward_ner,
    )

    dataloader = make_token_dataloader(
        number_of_records=4,
        batch_size=2,
    )

    before = model.classifier.weight.detach().clone()

    loss = training.run_epoch(
        model=model,
        dataloader=dataloader,
        optimizer=None,
        device=torch.device("cpu"),
    )

    assert loss >= 0
    assert torch.isfinite(torch.tensor(loss))

    assert torch.equal(
        before,
        model.classifier.weight.detach(),
    )

def test_run_epoch_rejects_empty_dataloader(monkeypatch):
    model = DummyTokenClassifier()

    monkeypatch.setattr(
        training,
        "forward_ner",
        dummy_forward_ner,
    )

    class EmptyLoader:
        def __iter__(self):
            return iter([])

    with pytest.raises(RuntimeError, match="no batches"):
        training.run_epoch(
            model=model,
            dataloader=EmptyLoader(),
            optimizer=None,
            device=torch.device("cpu"),
        )

def test_save_checkpoint_creates_file(tmp_path, monkeypatch):
    model = torch.nn.Linear(4, 2)

    checkpoint_path = tmp_path / "best_model.pt"

    monkeypatch.setattr(
        training,
        "CHECKPOINT_PATH",
        checkpoint_path,
    )

    monkeypatch.setattr(
        training,
        "CHECKPOINT_DIR",
        tmp_path,
    )

    training.save_checkpoint(
        model=model,
        epoch=2,
        validation_loss=0.25,
        trainable_parameters=10,
    )

    assert checkpoint_path.exists()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["epoch"] == 2
    assert checkpoint["validation_loss"] == 0.25
    assert "model_state_dict" in checkpoint

def test_save_training_history_creates_json(tmp_path, monkeypatch):
    report_dir = tmp_path / "reports"
    history_path = report_dir / "training_history.json"

    monkeypatch.setattr(
        training,
        "REPORT_DIR",
        report_dir,
    )

    monkeypatch.setattr(
        training,
        "HISTORY_PATH",
        history_path,
    )

    history = {
        "best_epoch": 2,
        "best_validation_loss": 0.15,
        "epoch_metrics": [
            {
                "epoch": 1,
                "train_loss": 0.5,
                "validation_loss": 0.3,
            },
            {
                "epoch": 2,
                "train_loss": 0.2,
                "validation_loss": 0.15,
            },
        ],
    }

    training.save_training_history(history)

    assert history_path.exists()

    with history_path.open(encoding="utf-8") as file:
        saved_history = json.load(file)

    assert saved_history["best_epoch"] == 2
    assert len(saved_history["epoch_metrics"]) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0},
        {"weight_decay": -0.1},
        {"patience": 0},
    ],
)
def test_train_ner_model_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        training.train_ner_model(**kwargs)