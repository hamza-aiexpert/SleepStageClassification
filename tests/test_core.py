"""Core protocol guarantees: splits, normalization, augmentations, model, end-to-end."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from augmentations import AUGMENTATION_NAMES, apply_augmentations, resolve_augmentations
from data import (
    build_class_weights,
    build_epoch_index,
    compute_norm_stats,
    discover_subjects,
    inner_split,
    subject_folds,
)
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
T = 300


@pytest.fixture()
def offset_subjects(tmp_path: Path):
    """10 subjects; every sample of subject s equals s (plus tiny noise)."""
    rng = np.random.default_rng(0)
    codes = np.asarray([0, 1, 2, 3, 5], dtype=np.int8)
    for subject in range(1, 11):
        folder = tmp_path / str(subject)
        folder.mkdir()
        n = 10 + subject  # different lengths per subject
        x = np.full((n, T, 8), float(subject), dtype=np.float32)
        x += rng.normal(0, 1e-3, size=x.shape).astype(np.float32)
        np.save(folder / "input.npy", x)
        np.save(folder / "labels.npy", np.resize(codes, n))
    records = discover_subjects(tmp_path, expected_time=T)
    return records, *build_epoch_index(records)


def test_subject_splits_never_overlap(offset_subjects) -> None:
    records, epoch_index, labels, subject_ids = offset_subjects
    folds = subject_folds(labels, subject_ids, n_splits=5, seed=42)
    tested = []
    for fold, (train, test) in enumerate(folds, start=1):
        inner_train, inner_val = inner_split(train, labels, subject_ids, seed=42 + fold)
        train_s = set(subject_ids[inner_train])
        val_s = set(subject_ids[inner_val])
        test_s = set(subject_ids[test])
        assert not train_s & test_s
        assert not train_s & val_s
        assert not val_s & test_s
        assert np.intersect1d(train, test).size == 0
        assert np.sort(np.concatenate([inner_train, inner_val])).tolist() == np.sort(train).tolist()
        tested.extend(test.tolist())
    # Every epoch is tested exactly once across the outer folds.
    assert sorted(tested) == list(range(labels.size))
    # Same seed -> same folds (needed to compare experiments fairly).
    again = subject_folds(labels, subject_ids, n_splits=5, seed=42)
    for (a_train, a_test), (b_train, b_test) in zip(folds, again):
        assert np.array_equal(a_test, b_test) and np.array_equal(a_train, b_train)


def test_normalization_uses_training_subjects_only(offset_subjects) -> None:
    records, epoch_index, labels, subject_ids = offset_subjects
    train, test = subject_folds(labels, subject_ids, n_splits=5, seed=42)[0]
    mean, std = compute_norm_stats(records, epoch_index, train, mode="channel")

    train_values = np.asarray([float(s) for s in subject_ids[train]])
    all_values = np.asarray([float(s) for s in subject_ids])
    assert mean.shape == (1, 8)
    np.testing.assert_allclose(mean, train_values.mean(), atol=1e-3)
    np.testing.assert_allclose(std, train_values.std(), rtol=1e-3)
    # The held-out subjects shift the full-data statistics; the fit must not see them.
    assert abs(train_values.mean() - all_values.mean()) > 1e-2

    g_mean, g_std = compute_norm_stats(records, epoch_index, train, mode="global")
    assert np.ndim(g_mean) == 0
    np.testing.assert_allclose(g_mean, train_values.mean(), atol=1e-3)
    assert compute_norm_stats(records, epoch_index, train, mode="none") == (0.0, 1.0)


def test_class_weights_use_given_indices(offset_subjects) -> None:
    _, _, labels, _ = offset_subjects
    subset = np.flatnonzero(labels != 4)  # no REM in this subset
    weights = build_class_weights(labels, subset, num_classes=5)
    assert weights.shape == (5,)
    assert weights[4].item() == 1.0  # absent class keeps weight 1
    counts = np.bincount(labels[subset], minlength=5)[:4]
    np.testing.assert_allclose(weights[:4].numpy(), counts.sum() / (4 * counts), rtol=1e-6)


@pytest.mark.parametrize("name", list(AUGMENTATION_NAMES) + ["combined"])
def test_augmentations_preserve_shape_and_dtype(name: str) -> None:
    rng = np.random.default_rng(1)
    sample = rng.normal(size=(6000, 8)).astype(np.float32)
    original = sample.copy()
    output = apply_augmentations(sample, resolve_augmentations(name), rng, probability=1.0)
    assert output.shape == sample.shape
    assert output.dtype == np.float32
    assert np.isfinite(output).all()
    assert not np.array_equal(output, original)  # it really changed something
    np.testing.assert_array_equal(sample, original)  # input left untouched


def test_unknown_augmentation_is_rejected() -> None:
    assert resolve_augmentations("none") == []
    with pytest.raises(ValueError, match="Unknown augmentation"):
        resolve_augmentations("mixup")


@pytest.mark.parametrize("channels", [1, 6, 8])
def test_model_forward(channels: int) -> None:
    cnn = build_model(in_channels=channels)
    cnn.eval()
    x = torch.randn(4, channels, 6000)
    assert cnn(x).shape == (4, 5)
    assert cnn.embed(x).shape == (4, 128)
    assert cnn(torch.randn(2, channels, 3000)).shape == (2, 5)  # length-agnostic

    seq = build_model(in_channels=channels, kind="seq", seq_hidden=32)
    seq.eval()
    assert seq(torch.randn(2, 3, channels, 6000)).shape == (2, 3, 5)


def test_synthetic_end_to_end(tmp_path: Path) -> None:
    """make_synthetic_data.py -> train.py, smallest valid run (2 folds, 1 epoch)."""
    data = tmp_path / "synthetic"
    out = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_synthetic_data.py"),
         "--out-dir", str(data), "--num-subjects", "4", "--epochs-per-subject", "10",
         "--time-steps", "600"],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_data.py"),
         "--data-dir", str(data), "--time-steps", "600"],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "src" / "train.py"), "--data-dir", str(data),
         "--output-dir", str(out), "--folds", "2", "--epochs", "1", "--batch-size", "4",
         "--time-steps", "600", "--augment", "combined", "--class-weights", "--save-plots"],
        check=True, capture_output=True, text=True,
    )
    for name in ["summary.json", "fold_metrics.csv", "fold_1_report.txt",
                 "confusion_matrix_fold_1.png", "checkpoints/fold_1_best.pt"]:
        assert (out / name).exists(), name
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["dataset"]["subjects"] == 4
    assert len(summary["folds"]) == 2
    tested = [s for fold in summary["folds"] for s in fold["test_subjects"]]
    assert sorted(tested) == ["1", "2", "3", "4"]  # each subject tested once
    for key in ("accuracy", "f1_macro"):
        assert 0.0 <= summary["aggregate"][key]["mean"] <= 1.0
    assert -1.0 <= summary["aggregate"]["kappa"]["mean"] <= 1.0

    table = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "summarize_results.py"), f"Smoke={out}",
         "--figure", str(tmp_path / "cm.png")],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    assert "| Smoke |" in table and (tmp_path / "cm.png").exists()


def test_train_one_epoch_reports_progress(caplog: pytest.LogCaptureFixture) -> None:
    """Long passes must log progress instead of staying silent."""
    import logging

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from models import build_model
    from train import train_one_epoch

    torch.manual_seed(0)
    data = TensorDataset(torch.randn(24, 2, 600), torch.randint(0, 5, (24,)))
    loader = DataLoader(data, batch_size=4)
    model = build_model(2, 5, 0.0)
    optimizer = torch.optim.Adam(model.parameters())
    with caplog.at_level(logging.INFO, logger="sleep-stage"):
        train_one_epoch(
            model, loader, torch.nn.CrossEntropyLoss(), optimizer,
            torch.device("cpu"), progress_seconds=1e-9,
        )
    lines = [r.getMessage() for r in caplog.records if "batches/s" in r.getMessage()]
    assert lines and lines[0].strip().startswith("step 1/6")
    assert not any("step 6/6" in line for line in lines)  # no line for the last step


def test_fold_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    """A run stopped after fold 1 and restarted must give the same results."""
    data = tmp_path / "synthetic"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_synthetic_data.py"),
         "--out-dir", str(data), "--num-subjects", "6", "--epochs-per-subject", "10",
         "--time-steps", "600"],
        check=True, capture_output=True, text=True,
    )

    def train(out: Path, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(ROOT / "src" / "train.py"), "--data-dir", str(data),
             "--output-dir", str(out), "--folds", "3", "--epochs", "1",
             "--batch-size", "4", "--time-steps", "600", "--augment", "noise", *extra],
            capture_output=True, text=True,
        )

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    assert train(full).returncode == 0
    assert train(resumed).returncode == 0
    # Simulate a disconnect during fold 2: only fold 1 was saved.
    for name in ("fold_2.json", "fold_3.json"):
        (resumed / "folds" / name).unlink()
    (resumed / "summary.json").unlink()
    second = train(resumed)
    assert second.returncode == 0, second.stderr
    log = second.stderr + second.stdout
    assert "Fold 1 already finished" in log and "Fold 2 already finished" not in log

    def folds(out: Path) -> list:
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))["folds"]

    assert folds(resumed) == folds(full)

    # A saved fold from different settings must not be mixed in.
    changed = train(resumed, "--lr", "0.01")
    assert changed.returncode != 0
    assert "different settings" in changed.stderr
    assert train(resumed, "--lr", "0.01", "--no-resume").returncode == 0
