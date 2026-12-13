#!/usr/bin/env python3
"""Create a small synthetic ISRUC-shaped dataset for smoke tests and CI."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ISRUC_CODES = np.asarray([0, 1, 2, 3, 5], dtype=np.int8)
NUM_CLASSES = ISRUC_CODES.size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic EEG epochs.")
    parser.add_argument("--out-dir", default="data/synthetic")
    parser.add_argument("--num-subjects", type=int, default=6)
    parser.add_argument("--epochs-per-subject", type=int, default=24)
    parser.add_argument("--time-steps", type=int, default=6000)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--sampling-rate", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    time = np.arange(args.time_steps, dtype=np.float32) / args.sampling_rate

    for subject in range(1, args.num_subjects + 1):
        repeated = np.tile(
            np.arange(NUM_CLASSES),
            int(np.ceil(args.epochs_per_subject / NUM_CLASSES)),
        )
        class_ids = repeated[: args.epochs_per_subject].copy()
        rng.shuffle(class_ids)

        epochs = rng.normal(
            0.0,
            0.5,
            size=(args.epochs_per_subject, args.time_steps, args.channels),
        ).astype(np.float32)

        for epoch_index, class_id in enumerate(class_ids):
            frequency = 0.5 + 2.0 * class_id
            amplitude = 0.4 + 0.15 * class_id
            wave = amplitude * np.sin(
                2.0 * np.pi * frequency * time
            )
            phase = rng.uniform(0.0, 2.0 * np.pi)
            epochs[epoch_index] += np.roll(wave, int(phase), axis=0)[:, None]
            epochs[epoch_index] += rng.normal(
                0.0, 0.05, size=(1, args.channels)
            )

        subject_dir = output_dir / str(subject)
        subject_dir.mkdir(parents=True, exist_ok=True)
        np.save(subject_dir / "input.npy", epochs)
        np.save(subject_dir / "labels.npy", ISRUC_CODES[class_ids])

    print(
        f"Wrote {args.num_subjects} subjects x {args.epochs_per_subject} epochs "
        f"to {output_dir.resolve()}"
    )
    print(
        f"Epoch shape: ({args.epochs_per_subject}, {args.time_steps}, "
        f"{args.channels}); labels use ISRUC codes {ISRUC_CODES.tolist()}."
    )


if __name__ == "__main__":
    main()
