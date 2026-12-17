#!/usr/bin/env python3
"""Subject-wise training and evaluation for ISRUC sleep staging.

Protocol:
- Outer ``StratifiedGroupKFold`` splits subjects, never individual epochs.
- Normalization statistics are fit on inner-training subjects only.
- An inner subject-wise split is used for early stopping.
- Held-out outer subjects are used once per fold for final metrics.
- Augmentations are applied only to the training dataset.
- Class-weighted cross-entropy is available; SMOTE is never applied before a split.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from augmentations import resolve_augmentations
from data import (
    EEGDataset,
    LABEL_MAP,
    build_class_weights,
    build_epoch_index,
    compute_norm_stats,
    discover_subjects,
    inner_split,
    resolve_channel_subset,
    seed_worker,
    subject_folds,
)
from models import build_model
from oversample import extract_embeddings, fit_feature_head
from sequence import IGNORE_INDEX, SequenceDataset, evaluate_sequence, subjects_of
from utils import (
    CLASS_NAMES,
    NUM_CLASSES,
    classification_report_dict,
    compute_metrics,
    confusion_matrix_array,
    count_parameters,
    get_device,
    mean_std,
    set_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Subject-wise ISRUC sleep-stage training and evaluation."
    )
    parser.add_argument("--data-dir", required=True, help="Folder of subject folders.")
    parser.add_argument("--output-dir", default="results", help="Where logs and metrics go.")
    parser.add_argument("--folds", type=int, default=5, help="Outer subject-wise folds.")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum epochs per fold.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=7, help="Early-stopping patience.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--augment",
        default="none",
        choices=[
            "none",
            "noise",
            "scale",
            "timeshift",
            "freqshift",
            "timemask",
            "permute",
            "combined",
        ],
    )
    parser.add_argument(
        "--aug-prob", type=float, default=0.5, help="Probability per augmentation."
    )
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="Use inverse-frequency class weights in the loss.",
    )
    parser.add_argument(
        "--norm",
        default="channel",
        choices=["channel", "global", "none"],
        help="Train-only normalization mode.",
    )
    parser.add_argument(
        "--cache-in-ram",
        action="store_true",
        help="Load full subject arrays into RAM (memory-heavy with workers).",
    )
    parser.add_argument(
        "--keep-zero-epochs",
        action="store_true",
        help="Keep trailing all-zero epochs instead of dropping padding.",
    )
    parser.add_argument(
        "--max-subjects", type=int, default=None, help="Limit subjects for debugging."
    )
    parser.add_argument(
        "--debug-max-steps",
        type=int,
        default=0,
        help="If >0, stop each loader after this many batches.",
    )
    parser.add_argument("--save-plots", action="store_true")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Retrain every fold. By default each finished fold is saved to "
            "<output-dir>/folds/ and skipped when the same run is started again."
        ),
    )
    parser.add_argument(
        "--fit-final",
        action="store_true",
        help="After cross-validation, fit a deployable model on all subjects.",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument("--time-steps", type=int, default=6000)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument(
        "--channels-subset",
        default="all",
        help="Channels to use: all, eeg, eog, eeg+eog, or names such as C4 or C3+C4.",
    )
    parser.add_argument(
        "--model",
        default="cnn",
        choices=["cnn", "seq"],
        help="cnn: single-epoch CNN; seq: CNN encoder + BiLSTM over neighbouring epochs.",
    )
    parser.add_argument(
        "--seq-len", type=int, default=15, help="Epochs per window for --model seq."
    )
    parser.add_argument(
        "--seq-stride",
        type=int,
        default=None,
        help="Step between training windows (default: --seq-len, no overlap).",
    )
    parser.add_argument("--seq-hidden", type=int, default=128, help="BiLSTM hidden size.")
    parser.add_argument(
        "--oversample",
        default="none",
        choices=["none", "feature-smote"],
        help="feature-smote: SMOTE on CNN embeddings of inner-training epochs only.",
    )
    parser.add_argument(
        "--smote-kind", default="borderline", choices=["borderline", "regular"]
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    checks = [
        (args.epochs >= 1, "--epochs must be at least 1."),
        (args.folds >= 2, "--folds must be at least 2."),
        (args.batch_size >= 1, "--batch-size must be at least 1."),
        (args.patience >= 1, "--patience must be at least 1."),
        (args.num_workers >= 0, "--num-workers cannot be negative."),
        (args.debug_max_steps >= 0, "--debug-max-steps cannot be negative."),
        (args.lr > 0, "--lr must be positive."),
        (args.weight_decay >= 0, "--weight-decay cannot be negative."),
        (0.0 <= args.dropout < 1.0, "--dropout must be in [0, 1)."),
        (0.0 <= args.aug_prob <= 1.0, "--aug-prob must be in [0, 1]."),
        (args.seq_len >= 1, "--seq-len must be at least 1."),
        (args.seq_stride is None or args.seq_stride >= 1, "--seq-stride must be at least 1."),
        (args.seq_hidden >= 1, "--seq-hidden must be at least 1."),
        (
            args.oversample == "none" or args.model == "cnn",
            "--oversample feature-smote works with --model cnn only.",
        ),
        (
            not args.fit_final or (args.model == "cnn" and args.oversample == "none"),
            "--fit-final supports --model cnn without --oversample only.",
        ),
    ]
    for valid, message in checks:
        if not valid:
            raise SystemExit(message)
    if args.seq_stride is None:
        args.seq_stride = args.seq_len


def setup_logging(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("sleep-stage")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(
        output_dir / "train.log", mode="w", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_steps: int = 0,
    progress_seconds: float = 60.0,
):
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    # One pass over a full fold can take many minutes, so report progress
    # roughly every ``progress_seconds`` instead of staying silent until the end.
    logger = logging.getLogger("sleep-stage")
    n_steps = min(len(loader), max_steps) if max_steps else len(loader)
    started = last_report = time.perf_counter()
    for step, (inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        # Sequence models return (batch, L, classes); flatten to one row per epoch
        # and skip positions marked with the ignore label (-100).
        logits = logits.reshape(-1, logits.shape[-1])
        targets = targets.reshape(-1)
        labeled = targets != IGNORE_INDEX
        loss = criterion(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        count = int(labeled.sum().item())
        total_loss += loss.item() * count
        total += count
        correct += (logits.argmax(dim=1)[labeled] == targets[labeled]).sum().item()
        now = time.perf_counter()
        if progress_seconds > 0 and now - last_report >= progress_seconds and step < n_steps:
            rate = step / (now - started)
            logger.info(
                "  step %d/%d | %.1f batches/s | about %.0f min left in this pass",
                step, n_steps, rate, (n_steps - step) / rate / 60,
            )
            last_report = now
        if max_steps and step >= max_steps:
            break
    if total == 0:
        raise RuntimeError("Training loader produced no samples.")
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_steps: int = 0,
):
    model.eval()
    total_loss = 0.0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    for step, (inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        total_loss += loss.item() * targets.size(0)
        total += targets.size(0)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        if max_steps and step >= max_steps:
            break
    if total == 0:
        raise RuntimeError("Evaluation loader produced no samples.")
    metrics = compute_metrics(y_true, y_pred, NUM_CLASSES)
    return total_loss / total, metrics, np.asarray(y_true), np.asarray(y_pred)


def train_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    device: torch.device,
    epochs: int,
    patience: int,
    max_steps: int,
    logger: logging.Logger,
    tag: str,
    evaluate_fn: Optional[Callable[[nn.Module], tuple]] = None,
):
    """Train with early stopping on validation macro-F1.

    ``evaluate_fn(model)`` replaces the default ``evaluate_model`` on
    ``val_loader``; the sequence model uses it for whole-recording evaluation.
    """
    if evaluate_fn is None:
        def evaluate_fn(current: nn.Module):
            return evaluate_model(current, val_loader, criterion, device, max_steps)

    best_state = copy.deepcopy(model.state_dict())
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device, max_steps
        )
        val_loss, val_metrics, _, _ = evaluate_fn(model)
        scheduler.step(val_metrics["f1_macro"])

        improved = val_metrics["f1_macro"] > best_f1 + 1e-4
        if improved:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        logger.info(
            "%s epoch %03d/%03d | train loss %.4f acc %.4f | "
            "val loss %.4f acc %.4f f1 %.4f kappa %.4f",
            tag,
            epoch,
            epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_metrics["accuracy"],
            val_metrics["f1_macro"],
            val_metrics["kappa"],
        )

        if stale_epochs >= patience:
            logger.info("%s early stopping at epoch %d", tag, epoch)
            break

    model.load_state_dict(best_state)
    return model, best_epoch, best_f1


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    threshold = matrix.max() / 2 if matrix.max() > 0 else 0.5
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_report(path: Path, report: Dict[str, Dict[str, float]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        if "accuracy" in report:
            handle.write(f"accuracy: {report['accuracy']:.4f}\n")
        for label in list(CLASS_NAMES) + ["macro avg", "weighted avg"]:
            if label not in report:
                continue
            row = report[label]
            handle.write(
                f"{label}: precision={row['precision']:.4f} "
                f"recall={row['recall']:.4f} f1={row['f1-score']:.4f} "
                f"support={row['support']}\n"
            )


def write_fold_csv(path: Path, rows: Sequence[Dict]) -> None:
    fieldnames = [
        "fold",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "kappa",
        "best_epoch",
        "best_val_f1",
        "test_loss",
        "n_train",
        "n_val",
        "n_test",
    ] + [f"f1_{name}" for name in CLASS_NAMES]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = {key: row[key] for key in fieldnames if key in row}
            for index, name in enumerate(CLASS_NAMES):
                output[f"f1_{name}"] = row["per_class_f1"][index]
            writer.writerow(output)


def aggregate_folds(rows: Sequence[Dict]) -> Dict:
    aggregate = {}
    for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"]:
        aggregate[key] = mean_std([row[key] for row in rows])

    per_class = np.asarray([row["per_class_f1"] for row in rows], dtype=np.float64)
    aggregate["per_class_f1"] = {
        name: mean_std(per_class[:, index].tolist())
        for index, name in enumerate(CLASS_NAMES)
    }
    if all("confusion_matrix" in row for row in rows):
        # Sum of held-out confusion matrices: every epoch is tested exactly once.
        aggregate["confusion_matrix_total"] = np.sum(
            [np.asarray(row["confusion_matrix"]) for row in rows], axis=0
        ).astype(int).tolist()
    return aggregate


def print_summary(rows: Sequence[Dict], aggregate: Dict, logger: logging.Logger) -> None:
    logger.info("=" * 72)
    logger.info("Subject-wise evaluation over %d held-out folds", len(rows))
    for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"]:
        logger.info(
            "%s: %.4f +/- %.4f",
            key,
            aggregate[key]["mean"],
            aggregate[key]["std"],
        )
    logger.info("Per-class F1:")
    for name in CLASS_NAMES:
        stats = aggregate["per_class_f1"][name]
        logger.info("  %s: %.4f +/- %.4f", name, stats["mean"], stats["std"])


def cpu_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu() for key, value in model.state_dict().items()
    }


def make_loaders(
    args: argparse.Namespace,
    device: torch.device,
    records,
    epoch_index: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    mean,
    std,
    augmentation_names: Sequence[str],
    fold_seed: int,
    channel_indices: Optional[Sequence[int]] = None,
):
    train_dataset = EEGDataset(
        records,
        epoch_index,
        labels,
        train_indices,
        mean,
        std,
        augment=bool(augmentation_names),
        augmentation_names=augmentation_names,
        augmentation_probability=args.aug_prob,
        seed=fold_seed,
        cache_in_ram=args.cache_in_ram,
        channel_indices=channel_indices,
    )
    val_dataset = EEGDataset(
        records,
        epoch_index,
        labels,
        val_indices,
        mean,
        std,
        augment=False,
        cache_in_ram=args.cache_in_ram,
        channel_indices=channel_indices,
    )
    if len(train_dataset) < 2:
        raise ValueError(
            "The inner training split has fewer than two epochs; cannot train "
            "with BatchNorm. Use more subjects or fewer folds."
        )
    common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=len(train_dataset) > args.batch_size,
        worker_init_fn=seed_worker,
        **common,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    return train_loader, val_loader


def fit_final_model(
    args: argparse.Namespace,
    records,
    epoch_index: np.ndarray,
    labels: np.ndarray,
    subject_ids: np.ndarray,
    augmentation_names: Sequence[str],
    device: torch.device,
    output_dir: Path,
    checkpoints_dir: Path,
    logger: logging.Logger,
    channel_indices: Optional[Sequence[int]] = None,
) -> None:
    n_groups = np.unique(subject_ids).size
    if n_groups < 2:
        logger.warning("Skipping final model: need at least two subjects.")
        return

    n_splits = min(5, int(n_groups))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=args.seed
    )
    train_indices, val_indices = next(
        splitter.split(np.zeros(labels.size), labels, groups=subject_ids)
    )

    mean, std = compute_norm_stats(
        records, epoch_index, train_indices, mode=args.norm,
        channel_indices=channel_indices,
    )
    train_loader, val_loader = make_loaders(
        args,
        device,
        records,
        epoch_index,
        labels,
        train_indices,
        val_indices,
        mean,
        std,
        augmentation_names,
        fold_seed=args.seed,
        channel_indices=channel_indices,
    )

    model = build_model(
        in_channels=len(channel_indices) if channel_indices is not None else records[0].channels,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
    ).to(device)
    if args.class_weights:
        weights = build_class_weights(labels, train_indices, NUM_CLASSES).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    model, best_epoch, best_f1 = train_with_early_stopping(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=args.epochs,
        patience=args.patience,
        max_steps=args.debug_max_steps,
        logger=logger,
        tag="final",
    )

    torch.save(cpu_state_dict(model), checkpoints_dir / "final_model.pt")
    metadata = {
        "mean": np.asarray(mean).tolist(),
        "std": np.asarray(std).tolist(),
        "norm_mode": args.norm,
        "channels": records[0].channels,
        "channel_names": list(records[0].channel_names),
        "channel_indices": None if channel_indices is None else list(channel_indices),
        "time_steps": records[0].time_steps,
        "class_names": CLASS_NAMES,
        "label_map": {str(key): value for key, value in LABEL_MAP.items()},
        "input_layout": "channels_first (C, T) after loading",
        "dropout": args.dropout,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
    }
    write_json(output_dir / "inference_metadata.json", metadata)
    logger.info("Saved final model to %s", checkpoints_dir / "final_model.pt")


# Arguments that do not change a fold's result; a fold saved with different
# values of these may still be reused.
RESUME_IGNORED_ARGS = {
    "output_dir", "num_workers", "device", "save_plots", "fit_final", "no_resume",
}


def resume_fingerprint(args: argparse.Namespace, n_subjects: int, n_epochs: int) -> Dict:
    config = {k: v for k, v in sorted(vars(args).items()) if k not in RESUME_IGNORED_ARGS}
    return {"config": config, "subjects": n_subjects, "labeled_epochs": n_epochs}


def load_finished_fold(
    path: Path, fingerprint: Dict, test_subjects: List, logger: logging.Logger
) -> Optional[Dict]:
    """Return the saved row of a finished fold, or None if there is none.

    Refuses to mix folds from a different configuration or dataset, because the
    aggregate would then describe no single experiment.
    """
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Ignoring unreadable %s; the fold will be retrained.", path)
        return None
    if saved.get("fingerprint") != fingerprint:
        raise SystemExit(
            f"{path} was saved by a run with different settings or data. Use a new "
            "--output-dir, delete the folds/ folder, or pass --no-resume."
        )
    row = saved["row"]
    if row.get("test_subjects") != test_subjects:
        raise SystemExit(f"{path} holds different test subjects; delete it to retrain.")
    return row


def save_finished_fold(path: Path, fingerprint: Dict, row: Dict, device: str) -> None:
    # Write to a temporary file first so a disconnect cannot leave half a file.
    temporary = path.with_suffix(".tmp")
    write_json(temporary, {"fingerprint": fingerprint, "device": device, "row": row})
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(output_dir)

    set_seed(args.seed)
    device = get_device(args.device)
    logger.info("Device: %s", device)
    if device.type == "cpu":
        logger.warning(
            "Training on CPU. At full ISRUC scale one pass over a fold takes many "
            "minutes; use a GPU runtime for the real experiments."
        )
    logger.info("Arguments:\n%s", json.dumps(vars(args), indent=2))

    records = discover_subjects(
        args.data_dir,
        max_subjects=args.max_subjects,
        expected_channels=args.channels,
        expected_time=args.time_steps,
        drop_trailing_zero_epochs=not args.keep_zero_epochs,
    )
    epoch_index, labels, subject_ids = build_epoch_index(records)
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    logger.info("Subjects: %d | labeled epochs: %d", len(records), labels.size)
    logger.info(
        "Class distribution: %s",
        {CLASS_NAMES[index]: int(counts[index]) for index in range(NUM_CLASSES)},
    )
    if np.unique(subject_ids).size < 2:
        raise SystemExit("Need at least two subjects for subject-wise evaluation.")

    folds = subject_folds(
        labels, subject_ids, args.folds, args.seed
    )
    augmentation_names = resolve_augmentations(args.augment)
    logger.info("Augmentations: %s", augmentation_names or ["none"])
    channel_indices = resolve_channel_subset(
        args.channels_subset, records[0].channel_names
    )
    logger.info(
        "Channels: %s (subset %r of %s)",
        [records[0].channel_names[i] for i in channel_indices],
        args.channels_subset,
        list(records[0].channel_names),
    )

    rows: List[Dict] = []
    folds_dir = output_dir / "folds"
    fingerprint = resume_fingerprint(args, len(records), int(labels.size))
    parameters_logged = False
    for fold_number, (train_indices, test_indices) in enumerate(folds, start=1):
        logger.info("-" * 72)
        logger.info("Fold %d/%d", fold_number, args.folds)
        fold_file = folds_dir / f"fold_{fold_number}.json"
        if not args.no_resume:
            saved_row = load_finished_fold(
                fold_file,
                fingerprint,
                sorted(set(subject_ids[test_indices].tolist())),
                logger,
            )
            if saved_row is not None:
                logger.info(
                    "Fold %d already finished (f1 %.4f); loaded from %s",
                    fold_number, saved_row["f1_macro"], fold_file,
                )
                rows.append(saved_row)
                continue
        # Reseed per fold so each fold's initialization and shuffling do not
        # depend on random numbers consumed by earlier folds (for example by
        # the extra loaders of --oversample). Same seed + fold => same model.
        set_seed(args.seed + fold_number)

        inner_train_indices, inner_val_indices = inner_split(
            train_indices, labels, subject_ids, args.seed + fold_number
        )
        train_subjects = sorted(set(subject_ids[inner_train_indices].tolist()))
        val_subjects = sorted(set(subject_ids[inner_val_indices].tolist()))
        test_subjects = sorted(set(subject_ids[test_indices].tolist()))
        logger.info("Inner train subjects: %s", train_subjects)
        logger.info("Inner validation subjects: %s", val_subjects)
        logger.info("Held-out test subjects: %s", test_subjects)

        if set(train_subjects) & set(test_subjects):
            raise RuntimeError("Subject leakage between training and outer test fold.")
        if set(train_subjects) & set(val_subjects):
            raise RuntimeError("Subject leakage between inner train and validation.")

        logger.info(
            "Computing normalization statistics over %d training epochs...",
            len(inner_train_indices),
        )
        mean, std = compute_norm_stats(
            records,
            epoch_index,
            inner_train_indices,
            mode=args.norm,
            channel_indices=channel_indices,
        )
        if args.model == "seq":
            train_subject_idx = subjects_of(epoch_index, inner_train_indices)
            val_subject_idx = subjects_of(epoch_index, inner_val_indices)
            test_subject_idx = subjects_of(epoch_index, test_indices)
            train_dataset = SequenceDataset(
                records,
                train_subject_idx,
                length=args.seq_len,
                stride=args.seq_stride,
                mean=mean,
                std=std,
                channel_indices=channel_indices,
                augmentation_names=augmentation_names,
                augmentation_probability=args.aug_prob,
                seed=args.seed + fold_number,
                cache_in_ram=args.cache_in_ram,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                drop_last=len(train_dataset) > args.batch_size,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                worker_init_fn=seed_worker,
            )
            val_loader = None
            logger.info(
                "Sequence windows: %d training windows of %d epochs (stride %d)",
                len(train_dataset),
                args.seq_len,
                args.seq_stride,
            )

            def run_sequence_eval(current: nn.Module, subject_idx: List[int]):
                return evaluate_sequence(
                    current,
                    records,
                    subject_idx,
                    length=args.seq_len,
                    mean=mean,
                    std=std,
                    criterion=criterion,
                    device=device,
                    batch_size=args.batch_size,
                    channel_indices=channel_indices,
                    cache_in_ram=args.cache_in_ram,
                )

            validation_fn = lambda current: run_sequence_eval(current, val_subject_idx)
        else:
            train_loader, val_loader = make_loaders(
                args,
                device,
                records,
                epoch_index,
                labels,
                inner_train_indices,
                inner_val_indices,
                mean,
                std,
                augmentation_names,
                fold_seed=args.seed + fold_number,
                channel_indices=channel_indices,
            )
            test_dataset = EEGDataset(
                records,
                epoch_index,
                labels,
                test_indices,
                mean,
                std,
                augment=False,
                cache_in_ram=args.cache_in_ram,
                channel_indices=channel_indices,
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
            )
            validation_fn = None

        model = build_model(
            in_channels=len(channel_indices),
            num_classes=NUM_CLASSES,
            dropout=args.dropout,
            kind=args.model,
            seq_hidden=args.seq_hidden,
        ).to(device)
        if not parameters_logged:
            logger.info("Model parameters: %s", f"{count_parameters(model):,}")
            parameters_logged = True

        if args.class_weights:
            weights = build_class_weights(
                labels, inner_train_indices, NUM_CLASSES
            ).to(device)
            criterion = nn.CrossEntropyLoss(weight=weights)
            logger.info(
                "Class weights: %s", weights.detach().cpu().tolist()
            )
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
        )

        model, best_epoch, best_val_f1 = train_with_early_stopping(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epochs=args.epochs,
            patience=args.patience,
            max_steps=args.debug_max_steps,
            logger=logger,
            tag=f"fold{fold_number}",
            evaluate_fn=validation_fn,
        )

        if args.model == "seq":
            test_loss, test_metrics, y_true, y_pred = run_sequence_eval(
                model, test_subject_idx
            )
        else:
            test_loss, test_metrics, y_true, y_pred = evaluate_model(
                model, test_loader, criterion, device, max_steps=args.debug_max_steps
            )

        extra: Dict = {}
        if args.oversample == "feature-smote":
            # Embeddings of inner-training epochs (no augmentation) and held-out
            # epochs. Only the inner-training embeddings are used for fitting.
            train_embed_set = EEGDataset(
                records, epoch_index, labels, inner_train_indices, mean, std,
                augment=False, cache_in_ram=args.cache_in_ram,
                channel_indices=channel_indices,
            )
            train_x, train_y = extract_embeddings(
                model, train_embed_set, args.batch_size, device, args.num_workers
            )
            test_x, test_y = extract_embeddings(
                model, test_dataset, args.batch_size, device, args.num_workers
            )
            control_head, _ = fit_feature_head(train_x, train_y, args.seed + fold_number)
            smote_head, counts_info = fit_feature_head(
                train_x, train_y, args.seed + fold_number, smote_kind=args.smote_kind
            )
            control_pred = control_head.predict(test_x)
            smote_pred = smote_head.predict(test_x)
            extra["cnn_end_to_end"] = test_metrics
            extra["feature_head_control"] = compute_metrics(test_y, control_pred, NUM_CLASSES)
            extra["feature_smote_class_counts"] = counts_info
            logger.info(
                "Fold %d feature heads: end-to-end f1 %.4f | head without SMOTE "
                "f1 %.4f | head with %s SMOTE f1 %.4f",
                fold_number,
                test_metrics["f1_macro"],
                extra["feature_head_control"]["f1_macro"],
                args.smote_kind,
                compute_metrics(test_y, smote_pred, NUM_CLASSES)["f1_macro"],
            )
            logger.info("Training class counts before/after SMOTE: %s", counts_info)
            # The run's reported metrics are those of the SMOTE head.
            y_true, y_pred = test_y, smote_pred
            test_metrics = compute_metrics(y_true, y_pred, NUM_CLASSES)

        report = classification_report_dict(y_true, y_pred, CLASS_NAMES)
        write_report(output_dir / f"fold_{fold_number}_report.txt", report)

        matrix = confusion_matrix_array(y_true, y_pred, NUM_CLASSES)
        if args.save_plots:
            plot_confusion_matrix(
                matrix,
                CLASS_NAMES,
                output_dir / f"confusion_matrix_fold_{fold_number}.png",
                title=f"Fold {fold_number} - held-out subjects",
            )

        torch.save(
            cpu_state_dict(model),
            checkpoints_dir / f"fold_{fold_number}_best.pt",
        )

        per_class_f1 = [
            float(report[name]["f1-score"]) for name in CLASS_NAMES
        ]
        row = {
            "fold": fold_number,
            "accuracy": test_metrics["accuracy"],
            "precision_macro": test_metrics["precision_macro"],
            "recall_macro": test_metrics["recall_macro"],
            "f1_macro": test_metrics["f1_macro"],
            "kappa": test_metrics["kappa"],
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
            "test_loss": test_loss,
            "n_train": int(inner_train_indices.size),
            "n_val": int(inner_val_indices.size),
            "n_test": int(test_indices.size),
            "per_class_f1": per_class_f1,
            "test_subjects": test_subjects,
            "confusion_matrix": matrix.astype(int).tolist(),
            **extra,
        }
        rows.append(row)
        # Round-trip through JSON so a fold loaded on resume is identical to
        # one computed in this run (numpy values become plain numbers).
        save_finished_fold(fold_file, fingerprint, row, device.type)
        rows[-1] = json.loads(fold_file.read_text(encoding="utf-8"))["row"]

        logger.info(
            "Fold %d test: acc %.4f | precision %.4f | recall %.4f | "
            "f1 %.4f | kappa %.4f",
            fold_number,
            test_metrics["accuracy"],
            test_metrics["precision_macro"],
            test_metrics["recall_macro"],
            test_metrics["f1_macro"],
            test_metrics["kappa"],
        )

    write_fold_csv(output_dir / "fold_metrics.csv", rows)
    aggregate = aggregate_folds(rows)
    summary = {
        "protocol": (
            "subject-wise outer StratifiedGroupKFold; subject-wise inner "
            "validation for early stopping; train-only normalization; "
            "augmentation only on training data; no pre-split SMOTE"
        ),
        "channels_used": [records[0].channel_names[i] for i in channel_indices],
        "config": vars(args),
        "dataset": {
            "subjects": len(records),
            "labeled_epochs": int(labels.size),
            "class_counts": {
                CLASS_NAMES[index]: int(counts[index])
                for index in range(NUM_CLASSES)
            },
            "label_map": {
                str(key): value for key, value in LABEL_MAP.items()
            },
        },
        "folds": rows,
        "aggregate": aggregate,
    }
    write_json(output_dir / "summary.json", summary)
    print_summary(rows, aggregate, logger)

    if args.fit_final:
        logger.info("=" * 72)
        logger.info(
            "Fitting final model on all subjects with a subject-wise "
            "validation split for early stopping"
        )
        fit_final_model(
            args,
            records,
            epoch_index,
            labels,
            subject_ids,
            augmentation_names,
            device,
            output_dir,
            checkpoints_dir,
            logger,
            channel_indices=channel_indices,
        )


if __name__ == "__main__":
    main()
