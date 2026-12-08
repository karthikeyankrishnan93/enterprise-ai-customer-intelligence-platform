import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from rovika.nlp.pytorch_dataset import (
    LABEL_COLUMNS,
    PAD_INDEX,
    MAX_SEQUENCE_LENGTH,
    prepare_datasets,
)

logger = logging.getLogger(__name__)

class TicketBiLSTM(nn.Module):
    """Multi-task BiLSTM model for support ticket classification."""

    def __init__(
        self,
        embedding_matrix: torch.Tensor,
        label_mappings: dict[str, dict[str, int]],
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.3,
        freeze_embeddings: bool = False,
    ):
        super().__init__()

        if embedding_matrix.ndim != 2:
            raise ValueError("Embedding matrix must be two-dimensional.")

        if hidden_size < 1:
            raise ValueError("hidden_size must be positive.")

        if num_layers < 1:
            raise ValueError("num_layers must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1.")

        for column in LABEL_COLUMNS:
            if column not in label_mappings:
                raise ValueError(
                    f"Missing label mapping for '{column}'."
                )

            if not label_mappings[column]:
                raise ValueError(
                    f"Label mapping for '{column}' cannot be empty."
                )

        vocabulary_size, embedding_dimension = embedding_matrix.shape

        self.embedding = nn.Embedding.from_pretrained(
            embeddings=embedding_matrix.clone().detach(),
            freeze=freeze_embeddings,
            padding_idx=PAD_INDEX,
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dimension,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        representation_size = hidden_size * 2

        self.dropout = nn.Dropout(dropout)

        self.classification_heads = nn.ModuleDict(
            {
                column: nn.Linear(
                    representation_size,
                    len(label_mappings[column]),
                )
                for column in LABEL_COLUMNS
            }
        )

        self.vocabulary_size = vocabulary_size
        self.label_mappings = label_mappings

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape (batch_size, sequence_length)."
            )

        embedded = self.embedding(input_ids)

        lstm_output, _ = self.lstm(embedded)

        # Ignore padding tokens while calculating the mean.
        valid_tokens = (input_ids != PAD_INDEX).unsqueeze(-1)

        masked_output = lstm_output * valid_tokens

        token_counts = valid_tokens.sum(dim=1).clamp(min=1)

        pooled_output = masked_output.sum(dim=1) / token_counts

        representation = self.dropout(pooled_output)

        outputs = {
            column: head(representation)
            for column, head in self.classification_heads.items()
        }

        return outputs

def create_dataloaders(
    train_dataset,
    validation_dataset,
    test_dataset,
    batch_size: int = 32,
):
    """Create DataLoaders for all three dataset splits."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, validation_loader, test_loader

def build_model(
    embedding_matrix: torch.Tensor,
    label_mappings: dict[str, dict[str, int]],
    hidden_size: int = 64,
    num_layers: int = 1,
    dropout: float = 0.3,
    freeze_embeddings: bool = False,
) -> TicketBiLSTM:
    """Build the multi-task BiLSTM classification model."""

    return TicketBiLSTM(
        embedding_matrix=embedding_matrix,
        label_mappings=label_mappings,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        freeze_embeddings=freeze_embeddings,
    )

def prepare_model_and_loaders(batch_size: int = 32):
    """Prepare datasets, DataLoaders and the classification model."""

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        vocabulary,
        label_mappings,
        embedding_matrix,
    ) = prepare_datasets()

    train_loader, validation_loader, test_loader = create_dataloaders(
        train_dataset,
        validation_dataset,
        test_dataset,
        batch_size=batch_size,
    )

    model = build_model(
        embedding_matrix=embedding_matrix,
        label_mappings=label_mappings,
    )

    logger.info(
        "Model prepared. Vocabulary size=%s, embedding dimension=%s",
        len(vocabulary),
        embedding_matrix.shape[1],
    )

    return (
        model,
        train_loader,
        validation_loader,
        test_loader,
        vocabulary,
        label_mappings,
    )