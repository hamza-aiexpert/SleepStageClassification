"""Readers for raw ISRUC-Sleep files: EDF signals (``.rec``) and hypnograms.

ISRUC distributes each recording as ``<id>.rec``, which is an EDF file with a
different extension, plus one hypnogram per scorer (``<id>_1.txt``,
``<id>_2.txt``) holding one integer stage code per 30-second epoch.

The EDF reader below follows the public EDF specification (Kemp et al., 1992)
and only needs numpy, so it does not depend on the file extension.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Default channel order. It matches the order of the thesis-era input.npy files
# (LOC-A2, ROC-A1, F3-A2, C3-A2, O1-A2, F4-A1, C4-A1, O2-A1), so new and old
# arrays can be used interchangeably.
DEFAULT_CHANNELS: Tuple[str, ...] = ("LOC", "ROC", "F3", "C3", "O1", "F4", "C4", "O2")

EEG_CHANNELS: Tuple[str, ...] = ("F3", "C3", "O1", "F4", "C4", "O2")
EOG_CHANNELS: Tuple[str, ...] = ("LOC", "ROC")

# Accepted EDF labels for each canonical channel, compared case-insensitively
# after removing spaces. The first entry is the label seen in the thesis data;
# the others are common equivalent names (A1/A2 vs M1/M2 mastoid references,
# E1/E2 for the eye channels). If none matches, preparation stops and lists the
# labels that are present, so a mismatch is never silently guessed.
CHANNEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "LOC": ("LOC-A2", "E1-M2", "LOC", "E1"),
    "ROC": ("ROC-A1", "E2-M1", "ROC", "E2"),
    "F3": ("F3-A2", "F3-M2", "F3"),
    "C3": ("C3-A2", "C3-M2", "C3"),
    "O1": ("O1-A2", "O1-M2", "O1"),
    "F4": ("F4-A1", "F4-M1", "F4"),
    "C4": ("C4-A1", "C4-M1", "C4"),
    "O2": ("O2-A1", "O2-M1", "O2"),
}

# ISRUC stage codes: 0=Wake, 1=N1, 2=N2, 3=N3, 5=REM. Unscored/padding epochs
# are written as UNKNOWN_CODE, which the training code drops.
UNKNOWN_CODE = 6


@dataclass
class EDFSignalHeader:
    label: str
    physical_dimension: str
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    samples_per_record: int


@dataclass
class EDFHeader:
    path: Path
    header_bytes: int
    n_records: int
    record_duration: float
    signals: List[EDFSignalHeader]

    @property
    def labels(self) -> List[str]:
        return [signal.label for signal in self.signals]

    def sampling_rate(self, index: int) -> float:
        return self.signals[index].samples_per_record / self.record_duration


def _field(raw: bytes, start: int, width: int) -> str:
    return raw[start : start + width].decode("ascii", errors="replace").strip()


def read_edf_header(path: str | Path) -> EDFHeader:
    path = Path(path)
    with open(path, "rb") as handle:
        fixed = handle.read(256)
        if len(fixed) < 256:
            raise ValueError(f"{path}: file is too short to be EDF.")
        header_bytes = int(_field(fixed, 184, 8))
        n_records = int(_field(fixed, 236, 8))
        record_duration = float(_field(fixed, 244, 8))
        n_signals = int(_field(fixed, 252, 4))
        raw = handle.read(256 * n_signals)
    if header_bytes != 256 * (n_signals + 1):
        raise ValueError(
            f"{path}: header size {header_bytes} does not match {n_signals} signals."
        )

    def column(offset: int, width: int) -> List[str]:
        base = offset * n_signals
        return [
            _field(raw, base + index * width, width) for index in range(n_signals)
        ]

    # Field widths in order: label 16, transducer 80, dimension 8, phys min 8,
    # phys max 8, dig min 8, dig max 8, prefiltering 80, samples 8, reserved 32.
    labels = column(0, 16)
    dimensions = [
        _field(raw, (16 + 80) * n_signals + i * 8, 8) for i in range(n_signals)
    ]
    offsets = {
        "phys_min": (16 + 80 + 8) * n_signals,
        "phys_max": (16 + 80 + 16) * n_signals,
        "dig_min": (16 + 80 + 24) * n_signals,
        "dig_max": (16 + 80 + 32) * n_signals,
        "samples": (16 + 80 + 40 + 80) * n_signals,
    }

    def numbers(key: str) -> List[str]:
        return [
            _field(raw, offsets[key] + i * 8, 8) for i in range(n_signals)
        ]

    signals = [
        EDFSignalHeader(
            label=labels[i],
            physical_dimension=dimensions[i],
            physical_min=float(numbers("phys_min")[i]),
            physical_max=float(numbers("phys_max")[i]),
            digital_min=int(float(numbers("dig_min")[i])),
            digital_max=int(float(numbers("dig_max")[i])),
            samples_per_record=int(numbers("samples")[i]),
        )
        for i in range(n_signals)
    ]

    record_samples = sum(signal.samples_per_record for signal in signals)
    data_bytes = path.stat().st_size - header_bytes
    complete_records = data_bytes // (2 * record_samples)
    if n_records < 0 or n_records > complete_records:
        # -1 means "unknown" in EDF; a larger value means a truncated file.
        n_records = int(complete_records)
    return EDFHeader(path, header_bytes, n_records, record_duration, signals)


def read_edf_signals(
    header: EDFHeader, indices: Sequence[int]
) -> List[np.ndarray]:
    """Return physical-unit float32 signals for the requested signal indices."""
    spr = [signal.samples_per_record for signal in header.signals]
    record_samples = int(sum(spr))
    starts = np.concatenate([[0], np.cumsum(spr)[:-1]]).astype(int)
    data = np.memmap(
        header.path,
        dtype="<i2",
        mode="r",
        offset=header.header_bytes,
        shape=(header.n_records, record_samples),
    )
    output = []
    for index in indices:
        signal = header.signals[index]
        digital = np.asarray(
            data[:, starts[index] : starts[index] + spr[index]], dtype=np.float64
        ).reshape(-1)
        digital_span = signal.digital_max - signal.digital_min
        if digital_span == 0:
            raise ValueError(f"{header.path}: signal {signal.label!r} has no range.")
        gain = (signal.physical_max - signal.physical_min) / digital_span
        physical = (digital - signal.digital_min) * gain + signal.physical_min
        output.append(physical.astype(np.float32))
    del data
    return output


def _normalize_label(label: str) -> str:
    return re.sub(r"\s+", "", label).upper()


def match_channels(
    available: Sequence[str],
    wanted: Sequence[str] = DEFAULT_CHANNELS,
    aliases: Optional[Mapping[str, Sequence[str]]] = None,
) -> List[int]:
    """Map canonical channel names to EDF signal indices, or raise with details."""
    aliases = dict(CHANNEL_ALIASES if aliases is None else aliases)
    normalized = {_normalize_label(label): i for i, label in enumerate(available)}
    indices = []
    missing = []
    for name in wanted:
        candidates = aliases.get(name, (name,))
        found = next(
            (
                normalized[_normalize_label(candidate)]
                for candidate in candidates
                if _normalize_label(candidate) in normalized
            ),
            None,
        )
        if found is None:
            missing.append(f"{name} (tried {list(candidates)})")
        else:
            indices.append(found)
    if missing:
        raise KeyError(
            "Channels not found: " + "; ".join(missing)
            + f". Labels in file: {list(available)}. "
            "Pass --channel-map to add the right names."
        )
    return indices


def read_hypnogram(path: str | Path) -> np.ndarray:
    """Read one integer stage code per non-empty line."""
    path = Path(path)
    codes = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                codes.append(int(float(text)))
            except ValueError as error:
                raise ValueError(
                    f"{path}:{number}: expected an integer stage code, got {text!r}."
                ) from error
    if not codes:
        raise ValueError(f"{path}: no stage codes found.")
    return np.asarray(codes, dtype=np.int64)


def walk_files(root: str | Path) -> List[Path]:
    """All files under ``root``, following directory links.

    ``Path.rglob`` does not descend into symlinked folders, and Google Drive
    shortcuts mounted in Colab can appear as links.
    """
    files: List[Path] = []
    seen = set()
    for folder, dirs, names in os.walk(root, followlinks=True):
        real = os.path.realpath(folder)
        if real in seen:  # guard against link cycles
            dirs[:] = []
            continue
        seen.add(real)
        files.extend(Path(folder) / name for name in names)
    return files


def subject_id_from_path(path: Path) -> Optional[str]:
    match = re.fullmatch(r"(\d+)", path.stem)
    return match.group(1) if match else None


def find_raw_subjects(raw_dir: str | Path, scorer: int = 1) -> Dict[str, Tuple[Path, Path]]:
    """Find ``<id>.rec`` (or ``.edf``) files and their ``<id>_<scorer>.txt`` hypnograms."""
    raw_dir = Path(raw_dir)
    found: Dict[str, Tuple[Path, Path]] = {}
    for signal_path in sorted(walk_files(raw_dir)):
        if signal_path.suffix.lower() not in {".rec", ".edf"}:
            continue
        subject = subject_id_from_path(signal_path)
        if subject is None:
            continue
        label_path = signal_path.with_name(f"{subject}_{scorer}.txt")
        if not label_path.exists():
            continue
        if subject in found:
            raise ValueError(
                f"Subject {subject} appears twice: {found[subject][0]} and {signal_path}."
            )
        found[subject] = (signal_path, label_path)
    return dict(sorted(found.items(), key=lambda item: int(item[0])))
