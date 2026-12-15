"""Windows of neighbouring epochs for the sequence model.

Rules:
- A window holds ``L`` consecutive epochs of one subject; it never crosses
  subjects, and the subjects come from the same subject-wise splits as the CNN.
- Unknown/unscored epochs inside a window still provide context but carry the
  ignore label (-100), so they never contribute to the loss or to metrics.
- At evaluation every labeled epoch gets exactly one prediction: each epoch is
  encoded once, and epoch ``i`` is read from the window that places it as close
  to the centre as the recording allows.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, get_worker_info

from augmentations import apply_augmentations
from data import SubjectRecord
from utils import NUM_CLASSES, compute_metrics

IGNORE_INDEX = -100


def subjects_of(epoch_index: np.ndarray, indices: np.ndarray) -> List[int]:
    """Subject positions (into ``records``) covered by a set of epoch indices."""
    return sorted(set(epoch_index[np.asarray(indices, dtype=np.int64), 0].tolist()))


def full_label_track(record: SubjectRecord) -> np.ndarray:
    """Labels for every stored epoch; unlabeled epochs get IGNORE_INDEX."""
    track = np.full(record.n_epochs, IGNORE_INDEX, dtype=np.int64)
    track[record.valid_local_indices] = record.valid_labels
    return track


def window_starts(n_epochs: int, length: int, stride: int) -> List[int]:
    if n_epochs <= length:
        return [0]
    starts = list(range(0, n_epochs - length + 1, stride))
    if starts[-1] != n_epochs - length:
        starts.append(n_epochs - length)
    return starts


def centered_starts(n_epochs: int, length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Window start and position for every epoch, for one prediction per epoch."""
    span = min(length, n_epochs)
    epochs = np.arange(n_epochs)
    starts = np.clip(epochs - span // 2, 0, n_epochs - span)
    return starts, epochs - starts


class _Loader:
    """Shared helpers: memmapped arrays, channel selection, normalization."""

    def __init__(self, records, mean, std, channel_indices, cache_in_ram):
        self.records = list(records)
        self.mean = mean
        self.std = std
        self.channel_indices = (
            None if channel_indices is None else np.asarray(channel_indices, dtype=np.int64)
        )
        self.cache_in_ram = cache_in_ram
        self._arrays: Dict[int, np.ndarray] = {}

    def array(self, subject: int) -> np.ndarray:
        if subject not in self._arrays:
            path = self.records[subject].input_path
            self._arrays[subject] = (
                np.load(path) if self.cache_in_ram else np.load(path, mmap_mode="r")
            )
        return self._arrays[subject]

    def epochs(self, subject: int, start: int, stop: int) -> np.ndarray:
        """Normalized ``(n, time, channels)`` float32 epochs."""
        values = np.asarray(self.array(subject)[start:stop], dtype=np.float32)
        if self.records[subject].layout == "CT":
            values = values.transpose(0, 2, 1)
        if self.channel_indices is not None:
            values = values[:, :, self.channel_indices]
        return (values - self.mean) / self.std


class SequenceDataset(Dataset):
    """Training windows of ``length`` epochs, labels for every position."""

    def __init__(
        self,
        records: Sequence[SubjectRecord],
        subjects: Sequence[int],
        length: int,
        stride: int,
        mean,
        std,
        channel_indices: Optional[Sequence[int]] = None,
        augmentation_names: Optional[Sequence[str]] = None,
        augmentation_probability: float = 0.5,
        seed: int = 42,
        cache_in_ram: bool = False,
    ) -> None:
        self.loader = _Loader(records, mean, std, channel_indices, cache_in_ram)
        self.length = length
        self.augmentation_names = list(augmentation_names or [])
        self.augmentation_probability = augmentation_probability
        self.seed = seed
        self._rng: Optional[np.random.Generator] = None
        self.tracks = {s: full_label_track(records[s]) for s in subjects}
        self.windows: List[Tuple[int, int]] = []
        for subject in subjects:
            track = self.tracks[subject]
            for start in window_starts(track.size, length, stride):
                if np.any(track[start : start + length] != IGNORE_INDEX):
                    self.windows.append((subject, start))

    def __len__(self) -> int:
        return len(self.windows)

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            worker = get_worker_info()
            worker_id = worker.id if worker is not None else 0
            self._rng = np.random.default_rng(self.seed + 100_003 * worker_id)
        return self._rng

    def __getitem__(self, index: int):
        subject, start = self.windows[index]
        stop = min(start + self.length, self.tracks[subject].size)
        epochs = self.loader.epochs(subject, start, stop)
        labels = self.tracks[subject][start:stop]
        if self.augmentation_names:
            rng = self._get_rng()
            epochs = np.stack([
                apply_augmentations(e, self.augmentation_names, rng, self.augmentation_probability)
                for e in epochs
            ])
        if epochs.shape[0] < self.length:  # recording shorter than one window
            pad = self.length - epochs.shape[0]
            epochs = np.concatenate([epochs, np.zeros((pad, *epochs.shape[1:]), np.float32)])
            labels = np.concatenate([labels, np.full(pad, IGNORE_INDEX, np.int64)])
        sample = np.ascontiguousarray(epochs.transpose(0, 2, 1))  # (L, C, T)
        return torch.from_numpy(sample), torch.from_numpy(labels.astype(np.int64))


@torch.no_grad()
def predict_subject(
    model: nn.Module,
    loader: _Loader,
    subject: int,
    length: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Logits ``(n_epochs, classes)``: one prediction per stored epoch."""
    n_epochs = loader.records[subject].n_epochs
    chunks = []
    for start in range(0, n_epochs, batch_size):
        values = loader.epochs(subject, start, min(start + batch_size, n_epochs))
        tensor = torch.from_numpy(np.ascontiguousarray(values.transpose(0, 2, 1)))
        chunks.append(model.encode(tensor.to(device)))
    embeddings = torch.cat(chunks)  # (n_epochs, D)

    starts, positions = centered_starts(n_epochs, length)
    span = min(length, n_epochs)
    offsets = torch.arange(span, device=device)
    logits = []
    for begin in range(0, n_epochs, batch_size):
        s = torch.as_tensor(starts[begin : begin + batch_size], device=device)
        p = torch.as_tensor(positions[begin : begin + batch_size], device=device)
        windows = embeddings[s[:, None] + offsets[None, :]]  # (b, span, D)
        out = model.sequence(windows)
        logits.append(out[torch.arange(out.shape[0], device=device), p])
    return torch.cat(logits)


@torch.no_grad()
def evaluate_sequence(
    model: nn.Module,
    records: Sequence[SubjectRecord],
    subjects: Sequence[int],
    length: int,
    mean,
    std,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    channel_indices: Optional[Sequence[int]] = None,
    cache_in_ram: bool = False,
):
    """Same return values as ``train.evaluate_model`` for the given subjects."""
    model.eval()
    loader = _Loader(records, mean, std, channel_indices, cache_in_ram)
    total_loss = 0.0
    y_true: List[int] = []
    y_pred: List[int] = []
    for subject in subjects:
        record = records[subject]
        logits = predict_subject(model, loader, subject, length, batch_size, device)
        keep = torch.as_tensor(record.valid_local_indices, device=device)
        targets = torch.as_tensor(record.valid_labels, device=device)
        selected = logits[keep]
        total_loss += criterion(selected, targets).item() * targets.numel()
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(selected.argmax(dim=1).cpu().tolist())
    if not y_true:
        raise RuntimeError("Sequence evaluation produced no labeled epochs.")
    metrics = compute_metrics(y_true, y_pred, NUM_CLASSES)
    return total_loss / len(y_true), metrics, np.asarray(y_true), np.asarray(y_pred)
