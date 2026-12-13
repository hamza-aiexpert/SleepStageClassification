#!/usr/bin/env python3
"""Validate the folder-drop dataset before training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import (  # noqa: E402
    LABEL_MAP,
    build_epoch_index,
    discover_subjects,
)
from utils import CLASS_NAMES  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check ISRUC subject folders.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--time-steps", type=int, default=6000)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument(
        "--keep-zero-epochs",
        action="store_true",
        help="Keep trailing all-zero epochs instead of dropping padding.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = discover_subjects(
        args.data_dir,
        max_subjects=args.max_subjects,
        expected_channels=args.channels,
        expected_time=args.time_steps,
        drop_trailing_zero_epochs=not args.keep_zero_epochs,
    )
    epoch_index, labels, subject_ids = build_epoch_index(records)
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))

    print(f"Data directory: {Path(args.data_dir).resolve()}")
    print(f"Subjects: {len(records)}")
    print(f"Labeled epochs: {labels.size}")
    print("Mapped class counts:")
    for index, name in enumerate(CLASS_NAMES):
        print(f"  {name:>4}: {int(counts[index])}")

    print("\nPer-subject summary:")
    header = f"{'subject':>12} {'layout':>6} {'valid':>8} {'raw':>8}  raw label counts"
    print(header)
    print("-" * len(header))
    for record in records:
        raw = np.load(record.label_path).astype(np.int64).reshape(-1)
        raw_values, raw_counts = np.unique(raw, return_counts=True)
        raw_summary = ", ".join(
            f"{int(value)}:{int(count)}"
            for value, count in zip(raw_values, raw_counts)
        )
        print(
            f"{record.subject_id:>12} {record.layout:>6} "
            f"{record.valid_local_indices.size:>8} {raw.size:>8}  {raw_summary}"
        )

    unknown = {
        str(key): value
        for key, value in LABEL_MAP.items()
    }
    print(f"\nLabel map (ISRUC -> 0..4): {unknown}")
    print(
        "Codes not in the map (for example 6=Unknown) are dropped by training."
    )
    print(f"Unique subjects seen by the splitter: {np.unique(subject_ids).size}")
    print(f"Epoch index entries: {epoch_index.shape[0]}")


if __name__ == "__main__":
    main()
