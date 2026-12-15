#!/usr/bin/env python3
"""Rebuild ``labels.npy`` for existing subject folders from raw ISRUC hypnograms.

The thesis-era preprocessing padded every recording to 880 epochs and padded the
label files with Wake (0). Those padded epochs look like real Wake epochs to a
classifier. This script rewrites ``labels.npy`` from the scorer's raw
``<id>_<scorer>.txt`` file:

- epoch ``k`` gets line ``k`` of the hypnogram (blank lines are ignored);
- epochs past the end of the hypnogram get code 6 (Unknown), which training drops;
- if the hypnogram is longer than ``input.npy``, the extra lines are ignored.

The previous file is kept as ``labels_thesis.npy`` unless ``--no-backup``.
A per-subject report is written to ``<data-dir>/label_rebuild_report.csv``.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isruc import UNKNOWN_CODE, read_hypnogram, walk_files  # noqa: E402

LOGGER = logging.getLogger("build-labels")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, help="Folders with input.npy.")
    parser.add_argument("--raw-dir", required=True, help="Raw ISRUC hypnogram files.")
    parser.add_argument("--scorer", type=int, default=1, choices=[1, 2])
    parser.add_argument("--no-backup", action="store_true")
    return parser.parse_args()


def find_hypnogram(raw_dir: Path, subject: str, scorer: int) -> Path | None:
    name = f"{subject}_{scorer}.txt"
    matches = sorted(p for p in walk_files(raw_dir) if p.name == name)
    if len(matches) > 1:
        raise ValueError(f"Several {name} files under {raw_dir}: {matches}")
    return matches[0] if matches else None


def rebuild(n_epochs: int, codes: np.ndarray) -> np.ndarray:
    labels = np.full(n_epochs, UNKNOWN_CODE, dtype=np.int8)
    keep = min(n_epochs, codes.size)
    labels[:keep] = codes[:keep]
    return labels


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    data_dir = Path(args.data_dir)
    raw_dir = Path(args.raw_dir)
    subjects = sorted(
        (p for p in data_dir.iterdir() if p.is_dir() and (p / "input.npy").exists()),
        key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else 0, p.name),
    )
    if not subjects:
        raise SystemExit(f"No subject folders with input.npy under {data_dir}.")

    rows = []
    for folder in subjects:
        hypnogram = find_hypnogram(raw_dir, folder.name, args.scorer)
        if hypnogram is None:
            LOGGER.error("Subject %s: no %s_%d.txt found; left unchanged.",
                         folder.name, folder.name, args.scorer)
            continue
        n_epochs = int(np.load(folder / "input.npy", mmap_mode="r").shape[0])
        codes = read_hypnogram(hypnogram)
        new = rebuild(n_epochs, codes)

        label_path = folder / "labels.npy"
        old = np.load(label_path).reshape(-1) if label_path.exists() else None
        changed = fake_wake = 0
        if old is not None:
            overlap = min(old.size, new.size)
            changed = int((old[:overlap] != new[:overlap]).sum())
            fake_wake = int(((old[:overlap] == 0) & (new[:overlap] == UNKNOWN_CODE)).sum())
            if not args.no_backup:
                np.save(folder / "labels_thesis.npy", old)
        np.save(label_path, new)

        rows.append({
            "subject": folder.name,
            "input_epochs": n_epochs,
            "hypnogram_lines": int(codes.size),
            "unknown_padded": int(max(n_epochs - codes.size, 0)),
            "ignored_lines": int(max(codes.size - n_epochs, 0)),
            "labels_changed": changed,
            "former_wake_now_unknown": fake_wake,
        })
        LOGGER.info(
            "Subject %s: %d epochs, %d hypnogram lines, %d labels changed, "
            "%d padded Wake labels removed.",
            folder.name, n_epochs, codes.size, changed, fake_wake,
        )

    if rows:
        report = data_dir / "label_rebuild_report.csv"
        with open(report, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        LOGGER.info("Wrote %s", report)


if __name__ == "__main__":
    main()
