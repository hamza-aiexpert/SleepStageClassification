#!/usr/bin/env python3
"""Convert raw ISRUC-Sleep subgroup I files into the layout ``src/data.py`` reads.

Input: a folder (searched recursively) with, per subject, ``<id>.rec`` (EDF) and
the scorer's hypnogram ``<id>_<scorer>.txt``. Extracted per-subject archives
(``1/1.rec``, ``1/1_1.txt``, ...) work as they are.

Output, per subject::

    <out-dir>/<id>/input.npy      float32, (epochs, 6000, 8), channels last
    <out-dir>/<id>/labels.npy     int8, raw ISRUC stage codes, one per epoch
    <out-dir>/<id>/channels.json  channel order, EDF labels used, sampling rate

plus ``<out-dir>/prep_report.csv`` with one row per subject.

Rules: epochs are counted from the first sample of the recording; the number
of epochs kept is ``min(signal epochs, hypnogram lines)``; nothing is padded.
Any length mismatch is logged and written to the report, never hidden.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isruc import (  # noqa: E402
    CHANNEL_ALIASES,
    DEFAULT_CHANNELS,
    find_raw_subjects,
    match_channels,
    walk_files,
    read_edf_header,
    read_edf_signals,
    read_hypnogram,
)

LOGGER = logging.getLogger("prepare-isruc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", required=True, help="Extracted ISRUC subgroup I files.")
    parser.add_argument("--out-dir", default="data/isruc_subgroup1")
    parser.add_argument("--scorer", type=int, default=1, choices=[1, 2])
    parser.add_argument("--target-fs", type=float, default=200.0)
    parser.add_argument("--epoch-seconds", type=float, default=30.0)
    parser.add_argument(
        "--channels",
        default=",".join(DEFAULT_CHANNELS),
        help="Comma-separated canonical channel names, in output order.",
    )
    parser.add_argument(
        "--channel-map",
        default=None,
        help='JSON file of extra EDF labels, e.g. {"LOC": ["EOG-L"]}.',
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help="Resample channels whose rate differs from --target-fs (otherwise stop).",
    )
    parser.add_argument("--subjects", default=None, help="Comma-separated subset of ids.")
    parser.add_argument(
        "--exclude",
        default="",
        help=(
            "Comma-separated ids to leave out, e.g. 8 (ISRUC subgroup I subject 8 has "
            "no F3/F4 recording). Recorded in excluded_subjects.json in --out-dir."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _id_key(subject: str):
    return (0, int(subject)) if subject.isdigit() else (1, subject)


def describe_folder(raw_dir: Path, scorer: int, limit: int = 15) -> str:
    """Explain what is in a folder that yielded no usable subjects."""
    if not raw_dir.exists():
        return f"The folder does not exist: {raw_dir}"
    if not raw_dir.is_dir():
        return f"This is a file, not a folder: {raw_dir}"
    files = walk_files(raw_dir)
    if not files:
        top = sorted(p.name for p in raw_dir.iterdir())[:limit]
        return f"No files found under {raw_dir}. Top-level entries: {top}"
    suffixes: dict = {}
    for path in files:
        key = path.suffix.lower() or "(none)"
        suffixes[key] = suffixes.get(key, 0) + 1
    interesting = [p for p in files if p.suffix.lower() in {".rec", ".edf", ".txt", ".rar", ".zip", ".7z", ".mat"}]
    examples = [str(p.relative_to(raw_dir)) for p in sorted(interesting)[:limit]]
    return (
        f"Found {len(files)} files under {raw_dir}; by extension: "
        f"{dict(sorted(suffixes.items(), key=lambda kv: -kv[1]))}. "
        f"Examples: {examples}. Expected <id>.rec (or .edf) next to <id>_{scorer}.txt, "
        "for example 1/1.rec and 1/1_1.txt."
    )


def load_aliases(path: str | None) -> Dict[str, List[str]]:
    aliases = {key: list(value) for key, value in CHANNEL_ALIASES.items()}
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            extra = json.load(handle)
        for name, labels in extra.items():
            aliases[name] = list(labels) + aliases.get(name, [])
    return aliases


def to_rate(signal: np.ndarray, rate: float, target: float, allow: bool, label: str) -> np.ndarray:
    if abs(rate - target) < 1e-6:
        return signal
    if not allow:
        raise ValueError(
            f"Channel {label!r} is sampled at {rate:g} Hz, not {target:g} Hz. "
            "Pass --resample to convert it."
        )
    from fractions import Fraction

    from scipy.signal import resample_poly

    ratio = Fraction(target / rate).limit_denominator(1000)
    return resample_poly(signal, ratio.numerator, ratio.denominator).astype(np.float32)


def prepare_subject(
    subject: str,
    signal_path: Path,
    label_path: Path,
    args: argparse.Namespace,
    channels: List[str],
    aliases: Dict[str, List[str]],
) -> Dict:
    header = read_edf_header(signal_path)
    indices = match_channels(header.labels, channels, aliases)
    signals = read_edf_signals(header, indices)

    resampled = []
    for index, signal in zip(indices, signals):
        rate = header.sampling_rate(index)
        resampled.append(
            to_rate(signal, rate, args.target_fs, args.resample, header.labels[index])
        )
    length = min(signal.size for signal in resampled)
    stacked = np.stack([signal[:length] for signal in resampled], axis=1)

    samples_per_epoch = int(round(args.target_fs * args.epoch_seconds))
    signal_epochs = stacked.shape[0] // samples_per_epoch
    codes = read_hypnogram(label_path)
    n_epochs = min(signal_epochs, codes.size)
    if n_epochs == 0:
        raise ValueError(f"Subject {subject}: no complete epochs.")
    if signal_epochs != codes.size:
        LOGGER.warning(
            "Subject %s: %d signal epochs vs %d hypnogram lines; keeping %d.",
            subject,
            signal_epochs,
            codes.size,
            n_epochs,
        )

    epochs = stacked[: n_epochs * samples_per_epoch].reshape(
        n_epochs, samples_per_epoch, len(channels)
    )
    labels = codes[:n_epochs].astype(np.int8)

    # Fraction of samples pinned at the physical limits (amplifier saturation).
    saturation = {}
    for name, index, signal in zip(channels, indices, signals):
        limits = header.signals[index]
        pinned = np.isclose(signal, limits.physical_min) | np.isclose(
            signal, limits.physical_max
        )
        saturation[name] = float(pinned.mean())

    out = Path(args.out_dir) / subject
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "input.npy", epochs.astype(np.float32, copy=False))
    np.save(out / "labels.npy", labels)
    meta = {
        "subject": subject,
        "channels": channels,
        "edf_labels": [header.labels[i] for i in indices],
        "units": [header.signals[i].physical_dimension for i in indices],
        "sampling_rate": args.target_fs,
        "source_rates": [header.sampling_rate(i) for i in indices],
        "layout": "TC",
        "scorer": args.scorer,
        "signal_file": signal_path.name,
        "label_file": label_path.name,
    }
    with open(out / "channels.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    values, counts = np.unique(labels, return_counts=True)
    return {
        "subject": subject,
        "signal_epochs": signal_epochs,
        "hypnogram_lines": int(codes.size),
        "kept_epochs": n_epochs,
        "label_counts": json.dumps(dict(zip(values.tolist(), counts.tolist()))),
        "max_saturation": max(saturation.values()),
        "saturation": json.dumps({k: round(v, 6) for k, v in saturation.items()}),
        "edf_labels": "|".join(meta["edf_labels"]),
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    channels = [name.strip() for name in args.channels.split(",") if name.strip()]
    aliases = load_aliases(args.channel_map)

    subjects = find_raw_subjects(args.raw_dir, scorer=args.scorer)
    if args.subjects:
        wanted = {item.strip() for item in args.subjects.split(",")}
        subjects = {key: value for key, value in subjects.items() if key in wanted}
    excluded = sorted({item.strip() for item in args.exclude.split(",") if item.strip()}, key=_id_key)
    for subject in excluded:
        subjects.pop(subject, None)
    if not subjects:
        raise SystemExit(
            f"No <id>.rec/.edf files with <id>_{args.scorer}.txt found under {args.raw_dir}.\n"
            + describe_folder(Path(args.raw_dir), args.scorer)
        )
    LOGGER.info("Found %d subjects under %s", len(subjects), args.raw_dir)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if excluded:
        stale = [subject for subject in excluded if (out_dir / subject).exists()]
        if stale:
            raise SystemExit(
                f"Excluded subject(s) {', '.join(stale)} already have prepared data in "
                f"{out_dir}; delete those folders so training cannot pick them up."
            )
        note = out_dir / "excluded_subjects.json"
        note.write_text(json.dumps({"excluded": excluded}, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Excluding subject(s) %s (written to %s)", ", ".join(excluded), note)
    rows = []
    failures = []
    for subject, (signal_path, label_path) in subjects.items():
        target = out_dir / subject
        if (
            not args.overwrite
            and (target / "input.npy").exists()
            and (target / "labels.npy").exists()
        ):
            LOGGER.info("Subject %s: already prepared, skipping.", subject)
            continue
        try:
            row = prepare_subject(
                subject, signal_path, label_path, args, channels, aliases
            )
        except (KeyError, ValueError) as error:
            LOGGER.error("Subject %s failed: %s", subject, error)
            failures.append(subject)
            continue
        rows.append(row)
        LOGGER.info(
            "Subject %s: %d epochs kept (%d signal, %d labels), labels %s",
            subject,
            row["kept_epochs"],
            row["signal_epochs"],
            row["hypnogram_lines"],
            row["label_counts"],
        )

    if rows:
        report = out_dir / "prep_report.csv"
        write_header = not report.exists()
        with open(report, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        LOGGER.info("Wrote %s", report)
    if failures:
        raise SystemExit(f"{len(failures)} subject(s) failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
