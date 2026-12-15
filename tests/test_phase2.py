"""Channel subsets, sequence windows and feature-space SMOTE."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from data import (
    EEGDataset,
    build_epoch_index,
    compute_norm_stats,
    discover_subjects,
    resolve_channel_subset,
)
from models import SleepSeqModel, build_model
from oversample import fit_feature_head
from sequence import (
    IGNORE_INDEX,
    SequenceDataset,
    centered_starts,
    evaluate_sequence,
    window_starts,
)

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("LOC", "ROC", "F3", "C3", "O1", "F4", "C4", "O2")
T = 300


def make_subjects(root: Path, lengths, codes=(0, 1, 2, 3, 5), channels=8, seed=0):
    """Subjects whose channel c is the constant (subject*100 + c)."""
    rng = np.random.default_rng(seed)
    for subject, n in enumerate(lengths, start=1):
        folder = root / str(subject)
        folder.mkdir(parents=True)
        x = np.zeros((n, T, channels), dtype=np.float32)
        x += (subject * 100 + np.arange(channels, dtype=np.float32))[None, None, :]
        x += rng.normal(0, 0.1, size=x.shape).astype(np.float32)
        np.save(folder / "input.npy", x)
        np.save(folder / "labels.npy", np.resize(np.asarray(codes, dtype=np.int8), n))
    return discover_subjects(root, expected_channels=channels, expected_time=T)


# ---- channel subsets ---------------------------------------------------------

def test_resolve_channel_subset() -> None:
    assert resolve_channel_subset("all", NAMES) == list(range(8))
    assert resolve_channel_subset("eeg", NAMES) == [2, 3, 4, 5, 6, 7]
    assert resolve_channel_subset("eog", NAMES) == [0, 1]
    assert resolve_channel_subset("eeg+eog", NAMES) == list(range(8))
    assert resolve_channel_subset("c4", NAMES) == [6]
    assert resolve_channel_subset("C4+C3", NAMES) == [3, 6]
    with pytest.raises(ValueError, match="not in the data channels"):
        resolve_channel_subset("Fz", NAMES)


def test_channels_json_order_is_used(tmp_path: Path) -> None:
    records = make_subjects(tmp_path, [6, 6])
    assert records[0].channel_names == NAMES  # thesis default without metadata
    order = ["F3", "F4", "C3", "C4", "O1", "O2", "LOC", "ROC"]
    for subject in ("1", "2"):
        (tmp_path / subject / "channels.json").write_text(json.dumps({"channels": order}))
    records = discover_subjects(tmp_path, expected_time=T)
    assert list(records[0].channel_names) == order
    assert resolve_channel_subset("eog", records[0].channel_names) == [6, 7]


def test_subset_norm_stats_and_dataset(tmp_path: Path) -> None:
    records = make_subjects(tmp_path, [6, 6])
    epoch_index, labels, _ = build_epoch_index(records)
    train = np.flatnonzero(epoch_index[:, 0] == 0)  # subject 1 only
    full_mean, full_std = compute_norm_stats(records, epoch_index, train)
    sub_mean, sub_std = compute_norm_stats(records, epoch_index, train, channel_indices=[6])
    np.testing.assert_allclose(sub_mean, full_mean[:, [6]], rtol=1e-6)
    np.testing.assert_allclose(sub_std, full_std[:, [6]], rtol=1e-6)
    np.testing.assert_allclose(sub_mean, [[106.0]], atol=0.05)  # train subject only

    dataset = EEGDataset(records, epoch_index, labels, train, sub_mean, sub_std,
                         channel_indices=[6])
    sample, _ = dataset[0]
    assert sample.shape == (1, T)
    assert abs(float(sample.mean())) < 1.0  # normalized C4 of subject 1


# ---- sequence model ---------------------------------------------------------

def test_window_starts_cover_recording() -> None:
    for n, length, stride in [(40, 15, 15), (40, 15, 5), (15, 15, 15), (7, 15, 15)]:
        covered = np.zeros(n, dtype=bool)
        for start in window_starts(n, length, stride):
            assert 0 <= start and (n < length or start + length <= n)
            covered[start : start + length] = True
        assert covered.all()


def test_centered_starts_one_prediction_per_epoch() -> None:
    for n, length in [(40, 15), (15, 15), (7, 15), (16, 15)]:
        starts, positions = centered_starts(n, length)
        span = min(n, length)
        assert len(starts) == n
        assert (starts >= 0).all() and (starts + span <= n).all()
        np.testing.assert_array_equal(starts + positions, np.arange(n))
        middle = np.arange(span // 2, n - span // 2)
        assert (positions[middle] == span // 2).all()


def test_sequence_windows_never_cross_subjects(tmp_path: Path) -> None:
    records = make_subjects(tmp_path, [20, 17, 9])
    # Mark an Unknown epoch in the middle of subject 2.
    labels_path = tmp_path / "2" / "labels.npy"
    raw = np.load(labels_path)
    raw[5] = 6
    np.save(labels_path, raw)
    records = discover_subjects(tmp_path, expected_time=T)

    dataset = SequenceDataset(records, [0, 1, 2], length=6, stride=4, mean=0.0, std=1.0)
    seen = {0: set(), 1: set(), 2: set()}
    for index, (subject, start) in enumerate(dataset.windows):
        x, y = dataset[index]
        assert x.shape == (6, 8, T) and y.shape == (6,)
        # Every epoch in the window carries this subject's channel signature.
        values = x[:, 0, :].mean(dim=1).numpy()
        np.testing.assert_allclose(values, (subject + 1) * 100, atol=0.1)
        seen[subject].update(range(start, start + 6))
        if subject == 1 and start <= 5 < start + 6:
            assert y[5 - start].item() == IGNORE_INDEX
    for subject, record in enumerate(records):
        assert seen[subject] >= set(range(record.n_epochs))


def test_sequence_model_and_evaluation(tmp_path: Path) -> None:
    records = make_subjects(tmp_path, [20, 7])
    model = build_model(in_channels=8, kind="seq", seq_hidden=16)
    assert isinstance(model, SleepSeqModel)
    assert model(torch.zeros(2, 5, 8, T)).shape == (2, 5, 5)
    loss, metrics, y_true, y_pred = evaluate_sequence(
        model, records, [0, 1], length=15, mean=0.0, std=1.0,
        criterion=torch.nn.CrossEntropyLoss(), device=torch.device("cpu"), batch_size=4,
    )
    expected = np.concatenate([r.valid_labels for r in records])
    np.testing.assert_array_equal(y_true, expected)  # every labeled epoch once
    assert y_pred.shape == y_true.shape and np.isfinite(loss)


# ---- feature-space SMOTE -----------------------------------------------------

def test_feature_smote_oversamples_training_only() -> None:
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 3, size=(3, 16))
    sizes = [200, 60, 25]
    x = np.concatenate([c + rng.normal(0, 1.5, (n, 16)) for c, n in zip(centers, sizes)])
    y = np.repeat(np.arange(3), sizes)

    control, control_counts = fit_feature_head(x, y, seed=1)
    smote, smote_counts = fit_feature_head(x, y, seed=1, smote_kind="regular")
    assert control_counts["after"] == control_counts["before"] == {0: 200, 1: 60, 2: 25}
    assert smote_counts["after"] == {0: 200, 1: 200, 2: 200}
    assert control.predict(x[:5]).shape == (5,)
    assert smote.predict(x[:5]).shape == (5,)


def test_train_cli_phase2_smoke(tmp_path: Path) -> None:
    make_subjects(tmp_path / "data", [12] * 6, seed=3)
    common = [sys.executable, str(ROOT / "src" / "train.py"),
              "--data-dir", str(tmp_path / "data"), "--folds", "2", "--epochs", "1",
              "--batch-size", "4", "--time-steps", str(T)]
    runs = {
        "seq": ["--model", "seq", "--seq-len", "5", "--channels-subset", "eeg"],
        "smote": ["--oversample", "feature-smote", "--channels-subset", "C4"],
    }
    for name, flags in runs.items():
        out = tmp_path / name
        subprocess.run(common + ["--output-dir", str(out)] + flags,
                       check=True, capture_output=True, text=True)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert sum(f["n_test"] for f in summary["folds"]) == 72  # each epoch tested once
        assert np.sum(summary["aggregate"]["confusion_matrix_total"]) == 72
    smote = json.loads((tmp_path / "smote" / "summary.json").read_text(encoding="utf-8"))
    assert smote["channels_used"] == ["C4"]
    assert {"cnn_end_to_end", "feature_head_control"} <= set(smote["folds"][0])
    bad = subprocess.run(common + ["--output-dir", str(tmp_path / "bad"),
                                   "--model", "seq", "--oversample", "feature-smote"],
                         capture_output=True, text=True)
    assert bad.returncode != 0 and "--model cnn only" in bad.stdout + bad.stderr
