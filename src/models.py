"""Compact 1D CNN for 30-second, multi-channel EEG epochs."""
from __future__ import annotations

import torch
from torch import nn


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
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(
    in_channels: int = 8, num_classes: int = 5, dropout: float = 0.5
) -> SleepCNN:
    return SleepCNN(in_channels=in_channels, num_classes=num_classes, dropout=dropout)
