"""ISRUC epoch loading, subject-wise splits, normalization, and Dataset."""
from __future__ import annotations

import json
import random
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, get_worker_info

from augmentations import apply_augmentations
from isruc import DEFAULT_CHANNELS, EEG_CHANNELS, EOG_CHANNELS

# ISRUC-Sleep annotation codes -> contiguous 0..4.
# 0=Wake, 1=N1, 2=N2, 3=N3, 5=REM. Code 6 (Unknown) and anything else is dropped.
LABEL_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}


@dataclass
class SubjectRecord:
    subject_id: str
    input_path: Path
    label_path: Path
    layout: str  # "TC": (epochs, time, channels); "CT": (epochs, channels, time)
    channels: int
    time_steps: int
    valid_local_indices: np.ndarray
    valid_labels: np.ndarray
    n_epochs: int = 0  # epochs kept on disk (after dropping trailing padding)
    channel_names: Tuple[str, ...] = ()


def _read_channel_names(folder: Path, channels: int) -> Tuple[Tuple[str, ...], str]:
    """Channel order from channels.json, else the thesis-era default order."""
    meta_path = folder / "channels.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as handle:
            names = tuple(json.load(handle)["channels"])
        if len(names) != channels:
            raise ValueError(
                f"{meta_path}: lists {len(names)} channels but input.npy has {channels}."
            )
        return names, "channels.json"
    if channels == len(DEFAULT_CHANNELS):
        return tuple(DEFAULT_CHANNELS), "default"
    return tuple(f"ch{index}" for index in range(channels)), "generic"


def resolve_channel_subset(spec: str, channel_names: Sequence[str]) -> List[int]:
    """Turn ``all``, ``eeg``, ``eog``, ``eeg+eog`` or names like ``C4`` / ``C3+C4``
    into column indices, in the file's channel order."""
    groups = {
        "all": tuple(channel_names),
        "eeg": EEG_CHANNELS,
        "eog": EOG_CHANNELS,
    }
    upper = {name.upper(): index for index, name in enumerate(channel_names)}
    wanted: List[int] = []
    for token in re.split(r"[+,]", spec):
        token = token.strip()
        if not token:
            continue
        names = groups.get(token.lower(), (token,))
        for name in names:
            if name.upper() not in upper:
                raise ValueError(
                    f"Channel {name!r} from --channels-subset {spec!r} is not in "
                    f"the data channels {list(channel_names)}."
                )
            index = upper[name.upper()]
            if index not in wanted:
                wanted.append(index)
    if not wanted:
        raise ValueError(f"--channels-subset {spec!r} selects no channels.")
    return sorted(wanted)


def _subject_sort_key(path: Path):
    match = re.search(r"(\d+)$", path.name)
    return (0, int(match.group(1))) if match else (1, path.name)


def _infer_layout(
    shape: Tuple[int, ...], expected_time: int, expected_channels: int
) -> Tuple[str, int, int]:
    if len(shape) != 3:
        raise ValueError(f"Expected a 3D epoch array, got shape {shape}.")
    trailing = tuple(shape[1:])
    if trailing == (expected_time, expected_channels):
        return "TC", expected_time, expected_channels
    if trailing == (expected_channels, expected_time):
        return "CT", expected_time, expected_channels
    raise ValueError(
        f"Unexpected epoch shape {shape}. Expected "
        f"(N, {expected_time}, {expected_channels}) or "
        f"(N, {expected_channels}, {expected_time})."
    )


def _count_trailing_all_zero_epochs(input_path: Path, n_epochs: int) -> int:
    """Count all-zero epochs at the end of a recording.

    The earlier preprocessing notebook padded short recordings with zero signal
    and Wake labels. Those padded epochs are indistinguishable from signal-free
    Wake epochs once written to disk, so they must be removed at load time.
    """
    array = np.load(input_path, mmap_mode="r")
    count = 0
    for index in range(n_epochs - 1, -1, -1):
        values = np.asarray(array[index])
        if values.size == 0 or np.any(values != 0):
            break
        count += 1
    del array
    return count


def discover_subjects(
    data_dir: str | Path,
    max_subjects: Optional[int] = None,
    expected_channels: int = 8,
    expected_time: int = 6000,
    drop_trailing_zero_epochs: bool = True,
) -> List[SubjectRecord]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    candidates = sorted(
        (
            path
            for path in data_dir.iterdir()
            if path.is_dir()
            and (path / "input.npy").exists()
            and (path / "labels.npy").exists()
        ),
        key=_subject_sort_key,
    )
    if max_subjects is not None:
        candidates = candidates[:max_subjects]
    if not candidates:
        raise FileNotFoundError(
            f"No subject folders with input.npy and labels.npy found under {data_dir}."
        )

    records: List[SubjectRecord] = []
    for path in candidates:
        input_path = path / "input.npy"
        label_path = path / "labels.npy"

        probe = np.load(input_path, mmap_mode="r")
        shape = probe.shape
        del probe
        layout, time_steps, channels = _infer_layout(
            shape, expected_time, expected_channels
        )

        labels_raw = np.load(label_path).astype(np.int64).reshape(-1)
        n_epochs = min(shape[0], labels_raw.shape[0])
        if shape[0] != labels_raw.shape[0]:
            warnings.warn(
                f"{path.name}: input has {shape[0]} epochs but labels has "
                f"{labels_raw.shape[0]}; using the first {n_epochs}.",
                stacklevel=2,
            )

        if drop_trailing_zero_epochs:
            trailing_zeros = _count_trailing_all_zero_epochs(input_path, n_epochs)
            if trailing_zeros:
                warnings.warn(
                    f"{path.name}: dropping {trailing_zeros} trailing all-zero "
                    "epochs (likely padding from an earlier preprocessing step).",
                    stacklevel=2,
                )
                n_epochs -= trailing_zeros
                if n_epochs == 0:
                    raise ValueError(
                        f"{path.name}: every epoch is all-zero; check the file."
                    )

        mapped = np.full(n_epochs, -1, dtype=np.int64)
        for source, target in LABEL_MAP.items():
            mapped[labels_raw[:n_epochs] == source] = target

        keep = mapped >= 0
        dropped = int((~keep).sum())
        if dropped:
            values, counts = np.unique(
                labels_raw[:n_epochs][~keep], return_counts=True
            )
            warnings.warn(
                f"{path.name}: dropped {dropped} epochs with unmapped labels "
                f"{dict(zip(values.tolist(), counts.tolist()))}.",
                stacklevel=2,
            )

        valid_local = np.flatnonzero(keep).astype(np.int64)
        valid_labels = mapped[keep]
        if valid_local.size == 0:
            raise ValueError(
                f"{path.name}: no valid labeled epochs remained after label mapping."
            )

        channel_names, _ = _read_channel_names(path, channels)
        records.append(
            SubjectRecord(
                subject_id=path.name,
                input_path=input_path,
                label_path=label_path,
                layout=layout,
                channels=channels,
                time_steps=time_steps,
                valid_local_indices=valid_local,
                valid_labels=valid_labels,
                n_epochs=n_epochs,
                channel_names=channel_names,
            )
        )

    channel_set = {record.channels for record in records}
    time_set = {record.time_steps for record in records}
    if len(channel_set) != 1 or len(time_set) != 1:
        raise ValueError(
            "Inconsistent epoch shapes across subjects: "
            f"channels={sorted(channel_set)}, time_steps={sorted(time_set)}."
        )
    name_set = {record.channel_names for record in records}
    if len(name_set) != 1:
        raise ValueError(
            f"Subjects disagree on channel order: {sorted(name_set)}. "
            "Regenerate the arrays with scripts/prepare_isruc.py."
        )
    return records


def build_epoch_index(
    records: Sequence[SubjectRecord],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    epoch_index: List[Tuple[int, int]] = []
    labels: List[int] = []
    subject_ids: List[str] = []
    for subject_idx, record in enumerate(records):
        for local_idx, label in zip(
            record.valid_local_indices, record.valid_labels
        ):
            epoch_index.append((subject_idx, int(local_idx)))
            labels.append(int(label))
            subject_ids.append(record.subject_id)
    return (
        np.asarray(epoch_index, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(subject_ids),
    )


def subject_folds(
    labels: np.ndarray,
    subject_ids: np.ndarray,
    n_splits: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    unique_subjects = np.unique(subject_ids)
    if n_splits < 2:
        raise ValueError("--folds must be at least 2.")
    if n_splits > unique_subjects.size:
        raise ValueError(
            f"--folds={n_splits} exceeds the number of subjects "
            f"({unique_subjects.size})."
        )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    return [
        (train_idx, test_idx)
        for train_idx, test_idx in splitter.split(
            np.zeros(labels.size), labels, groups=subject_ids
        )
    ]


def inner_split(
    train_indices: np.ndarray,
    labels: np.ndarray,
    subject_ids: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split training subjects again for early stopping; epochs never cross groups."""
    train_indices = np.asarray(train_indices, dtype=np.int64)
    n_groups = np.unique(subject_ids[train_indices]).size
    if n_groups < 2:
        raise ValueError(
            "Each outer training fold needs at least two subjects for an inner "
            "validation split. Reduce --folds or add more subjects."
        )
    n_splits = min(5, int(n_groups))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    relative_train, relative_val = next(
        splitter.split(
            np.zeros(train_indices.size),
            labels[train_indices],
            groups=subject_ids[train_indices],
        )
    )
    return train_indices[relative_train], train_indices[relative_val]


def compute_norm_stats(
    records: Sequence[SubjectRecord],
    epoch_index: np.ndarray,
    indices: np.ndarray,
    mode: str = "channel",
    chunk_size: int = 256,
    channel_indices: Optional[Sequence[int]] = None,
):
    """Fit normalization on the supplied epochs only.

    ``mode="channel"`` returns arrays of shape ``(1, channels)``;
    ``mode="global"`` returns scalars; ``mode="none"`` returns 0 and 1.
    With ``channel_indices``, statistics cover only those channels, in order.
    """
    if mode not in {"channel", "global", "none"}:
        raise ValueError(f"Unknown normalization mode: {mode!r}")
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        raise ValueError("Cannot compute normalization statistics on no epochs.")
    if mode == "none":
        return np.float32(0.0), np.float32(1.0)

    selected = (
        np.arange(records[0].channels)
        if channel_indices is None
        else np.asarray(channel_indices, dtype=np.int64)
    )
    channels = int(selected.size)
    sums = np.zeros(channels, dtype=np.float64)
    sum_squares = np.zeros(channels, dtype=np.float64)
    count = 0

    by_subject: Dict[int, List[int]] = {}
    for global_idx in indices:
        subject_idx, local_idx = epoch_index[global_idx]
        by_subject.setdefault(int(subject_idx), []).append(int(local_idx))

    for subject_idx, local_indices in by_subject.items():
        record = records[subject_idx]
        array = np.load(record.input_path, mmap_mode="r")
        local_indices = np.asarray(sorted(local_indices), dtype=np.int64)
        for start in range(0, local_indices.size, chunk_size):
            chunk = local_indices[start : start + chunk_size]
            values = np.asarray(array[chunk], dtype=np.float64)
            if record.layout == "CT":
                values = values.transpose(0, 2, 1)
            values = values[:, :, selected]
            sums += values.sum(axis=(0, 1))
            sum_squares += np.square(values).sum(axis=(0, 1))
            count += values.shape[0] * values.shape[1]
        del array

    if count == 0:
        raise ValueError("No samples were found while computing normalization.")

    if mode == "global":
        total = count * channels
        mean = sums.sum() / total
        variance = max(sum_squares.sum() / total - mean * mean, 0.0)
        return np.float32(mean), np.float32(np.sqrt(variance))

    mean = sums / count
    variance = np.maximum(sum_squares / count - mean * mean, 0.0)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32).reshape(1, -1), std.astype(np.float32).reshape(1, -1)


def build_class_weights(
    labels: np.ndarray, indices: np.ndarray, num_classes: int = 5
) -> torch.Tensor:
    indices = np.asarray(indices, dtype=np.int64)
    counts = np.bincount(labels[indices], minlength=num_classes).astype(np.float64)
    weights = np.ones(num_classes, dtype=np.float64)
    present = counts > 0
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return torch.tensor(weights, dtype=torch.float32)


def seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


class EEGDataset(Dataset):
    """Loads single epochs from memmapped subject arrays and applies augmentation."""

    def __init__(
        self,
        records: Sequence[SubjectRecord],
        epoch_index: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        mean,
        std,
        augment: bool = False,
        augmentation_names: Optional[Sequence[str]] = None,
        augmentation_probability: float = 0.5,
        seed: int = 42,
        cache_in_ram: bool = False,
        channel_indices: Optional[Sequence[int]] = None,
    ) -> None:
        self.records = list(records)
        self.channel_indices = (
            None if channel_indices is None else np.asarray(channel_indices, dtype=np.int64)
        )
        self.epoch_index = epoch_index
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = mean
        self.std = std
        self.augment = augment
        self.augmentation_names = list(augmentation_names or [])
        self.augmentation_probability = augmentation_probability
        self.seed = seed
        self.cache_in_ram = cache_in_ram
        self._memmaps: Dict[int, np.ndarray] = {}
        self._ram_cache: Dict[int, np.ndarray] = {}
        self._rng: Optional[np.random.Generator] = None

    def __len__(self) -> int:
        return int(self.indices.size)

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            worker = get_worker_info()
            worker_id = worker.id if worker is not None else 0
            self._rng = np.random.default_rng(self.seed + 100_003 * worker_id)
        return self._rng

    def _get_array(self, subject_idx: int) -> np.ndarray:
        if self.cache_in_ram:
            if subject_idx not in self._ram_cache:
                self._ram_cache[subject_idx] = np.load(
                    self.records[subject_idx].input_path
                )
            return self._ram_cache[subject_idx]
        if subject_idx not in self._memmaps:
            self._memmaps[subject_idx] = np.load(
                self.records[subject_idx].input_path, mmap_mode="r"
            )
        return self._memmaps[subject_idx]

    def __getitem__(self, index: int):
        global_idx = int(self.indices[index])
        subject_idx, local_idx = self.epoch_index[global_idx]
        record = self.records[int(subject_idx)]

        sample = np.asarray(
            self._get_array(int(subject_idx))[int(local_idx)], dtype=np.float32
        )
        if record.layout == "CT":
            sample = sample.T
        if self.channel_indices is not None:
            sample = sample[:, self.channel_indices]

        sample = (sample - self.mean) / self.std
        if self.augment and self.augmentation_names:
            sample = apply_augmentations(
                sample,
                self.augmentation_names,
                self._get_rng(),
                self.augmentation_probability,
            )

        sample = np.ascontiguousarray(sample.T)  # channels first for Conv1d
        label = int(self.labels[global_idx])
        return torch.from_numpy(sample), torch.tensor(label, dtype=torch.long)
