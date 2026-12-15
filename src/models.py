"""Compact 1D CNN for 30-second, multi-channel EEG epochs, and a sequence model."""
from __future__ import annotations

import torch
from torch import nn

EMBED_DIM = 128


class SleepCNN(nn.Module):
    """Small convolutional encoder with global average pooling.

    Input shape is ``(batch, channels, time)``. Adaptive pooling keeps the model
    usable if epoch length changes, so the 6000-sample assumption is not baked
    into a fully connected layer.
    """

    def __init__(
        self, in_channels: int = 8, num_classes: int = 5, dropout: float = 0.5
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, EMBED_DIM, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(EMBED_DIM),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(EMBED_DIM, num_classes),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Per-epoch embedding of shape ``(batch, EMBED_DIM)``."""
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class SleepSeqModel(nn.Module):
    """The CNN as a per-epoch encoder plus a BiLSTM over neighbouring epochs.

    Input ``(batch, L, channels, time)``; output logits ``(batch, L, classes)``,
    one prediction per epoch of the window.
    """

    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 5,
        dropout: float = 0.5,
        hidden: int = 128,
        layers: int = 1,
    ) -> None:
        super().__init__()
        self.encoder = SleepCNN(in_channels, num_classes, dropout)
        # The encoder's own classifier is not used by this model.
        self.encoder.classifier = nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(
            EMBED_DIM,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(2 * hidden, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """``(n, channels, time)`` -> ``(n, EMBED_DIM)``."""
        return self.encoder.embed(x)

    def sequence(self, embeddings: torch.Tensor) -> torch.Tensor:
        """``(batch, L, EMBED_DIM)`` -> ``(batch, L, classes)``."""
        output, _ = self.rnn(self.dropout(embeddings))
        return self.head(self.dropout(output))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length = x.shape[:2]
        embeddings = self.encode(x.reshape(batch * length, *x.shape[2:]))
        return self.sequence(embeddings.reshape(batch, length, -1))


def build_model(
    in_channels: int = 8,
    num_classes: int = 5,
    dropout: float = 0.5,
    kind: str = "cnn",
    seq_hidden: int = 128,
) -> nn.Module:
    if kind == "cnn":
        return SleepCNN(in_channels=in_channels, num_classes=num_classes, dropout=dropout)
    if kind == "seq":
        return SleepSeqModel(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=dropout,
            hidden=seq_hidden,
        )
    raise ValueError(f"Unknown model kind: {kind!r}")
