#!/usr/bin/env python3
"""Summarize finished runs into a Markdown table and one confusion-matrix figure.

Each run folder must contain ``summary.json`` and ``fold_metrics.csv`` written by
``src/train.py``. Every number printed here is read from those files.

Usage::

    python scripts/summarize_results.py results/baseline results/noise \
        results/combined results/weighted
    python scripts/summarize_results.py "Baseline CNN=results/baseline" ...

Std is the population standard deviation across held-out folds (ddof=0), the
same convention ``train.py`` uses.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils import CLASS_NAMES  # noqa: E402

LOGGER = logging.getLogger("summarize")

COLUMNS: Sequence[Tuple[str, str]] = (
    ("accuracy", "Accuracy"),
    ("f1_macro", "Macro-F1"),
    ("kappa", "Cohen's kappa"),
    ("f1_N1", "F1 N1"),
    ("f1_REM", "F1 REM"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "runs", nargs="+", help="Run folders, optionally as 'Label=path'."
    )
    parser.add_argument("--figure", default="docs/figures/confusion_matrices.png")
    parser.add_argument("--markdown-out", default=None, help="Also write the table here.")
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Do not stop when runs used different seeds, folds or test subjects.",
    )
    return parser.parse_args()


def split_run(spec: str) -> Tuple[str, Path]:
    if "=" in spec:
        # Split at the last "=" so labels such as "BiLSTM (L=15)" work.
        label, path = spec.rsplit("=", 1)
        return label.strip(), Path(path.strip())
    return Path(spec).name, Path(spec)


def read_fold_csv(path: Path) -> Dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no fold rows.")
    return {key: np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def load_run(label: str, folder: Path) -> Dict:
    summary_path = folder / "summary.json"
    csv_path = folder / "fold_metrics.csv"
    for path in (summary_path, csv_path):
        if not path.exists():
            raise FileNotFoundError(f"{label}: missing {path}")
    with open(summary_path, encoding="utf-8") as handle:
        summary = json.load(handle)
    folds = read_fold_csv(csv_path)

    stats = {}
    for key, _ in COLUMNS:
        if key not in folds:
            raise KeyError(f"{label}: column {key!r} missing from {csv_path}")
        values = folds[key]
        stats[key] = (float(values.mean()), float(values.std(ddof=0)))

    # Cross-check the CSV against summary.json; they come from the same run.
    aggregate = summary.get("aggregate", {})
    for key in ("accuracy", "f1_macro", "kappa"):
        if key in aggregate and abs(aggregate[key]["mean"] - stats[key][0]) > 1e-6:
            raise ValueError(f"{label}: {key} differs between summary.json and CSV.")

    matrix = aggregate.get("confusion_matrix_total")
    if matrix is None and all("confusion_matrix" in f for f in summary.get("folds", [])):
        matrix = np.sum([f["confusion_matrix"] for f in summary["folds"]], axis=0).tolist()

    # Feature-SMOTE runs also store the end-to-end CNN and a no-SMOTE head
    # for the same encoder in every fold.
    heads = None
    fold_rows = summary.get("folds", [])
    if fold_rows and all("feature_head_control" in f for f in fold_rows):
        heads = {}
        for name, getter in (
            ("CNN end-to-end", lambda f: f["cnn_end_to_end"]),
            ("Head, no SMOTE", lambda f: f["feature_head_control"]),
            ("Head + SMOTE", lambda f: f),
        ):
            heads[name] = {
                key: (
                    float(np.mean([getter(f)[key] for f in fold_rows])),
                    float(np.std([getter(f)[key] for f in fold_rows], ddof=0)),
                )
                for key in ("accuracy", "f1_macro", "kappa")
            }

    config = summary.get("config", {})
    return {
        "heads": heads,
        "label": label,
        "folder": folder,
        "stats": stats,
        "n_folds": int(folds["fold"].size),
        "seed": config.get("seed"),
        "folds_arg": config.get("folds"),
        "test_subjects": [f.get("test_subjects") for f in summary.get("folds", [])],
        "matrix": None if matrix is None else np.asarray(matrix, dtype=np.int64),
        "epochs": summary.get("dataset", {}).get("labeled_epochs"),
        "subjects": summary.get("dataset", {}).get("subjects"),
    }


def check_comparable(runs: Sequence[Dict]) -> List[str]:
    problems = []
    reference = runs[0]
    for run in runs[1:]:
        for key in ("seed", "folds_arg", "subjects", "epochs"):
            if run[key] != reference[key]:
                problems.append(
                    f"{run['label']}: {key}={run[key]} vs {reference['label']}: {reference[key]}"
                )
        known = all(s is not None for s in run["test_subjects"] + reference["test_subjects"])
        if known and run["test_subjects"] != reference["test_subjects"]:
            problems.append(f"{run['label']}: held-out subjects differ from {reference['label']}")
    return problems


def markdown_table(runs: Sequence[Dict]) -> str:
    header = "| Experiment | " + " | ".join(name for _, name in COLUMNS) + " |"
    divider = "|---|" + "---|" * len(COLUMNS)
    lines = [header, divider]
    for run in runs:
        cells = [f"{mean:.3f} ± {std:.3f}" for mean, std in (run["stats"][k] for k, _ in COLUMNS)]
        lines.append(f"| {run['label']} | " + " | ".join(cells) + " |")
    reference = runs[0]
    lines.append("")
    lines.append(
        f"Mean ± std over {reference['n_folds']} subject-wise held-out folds "
        f"(seed {reference['seed']}, {reference['subjects']} subjects, "
        f"{reference['epochs']} labeled epochs)."
    )
    for run in runs:
        if not run.get("heads"):
            continue
        lines += [
            "",
            f"Feature-space SMOTE ({run['label']}), same encoder in every fold:",
            "",
            "| Classifier | Accuracy | Macro-F1 | Cohen's kappa |",
            "|---|---|---|---|",
        ]
        for name, stats in run["heads"].items():
            cells = [f"{m:.3f} ± {s:.3f}" for m, s in (stats[k] for k in ("accuracy", "f1_macro", "kappa"))]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_matrices(runs: Sequence[Dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = [run for run in runs if run["matrix"] is not None]
    if not usable:
        LOGGER.warning("No confusion matrices in summary.json; figure skipped.")
        return
    columns = min(len(usable), 4)
    rows = int(np.ceil(len(usable) / columns))
    figure, axes = plt.subplots(
        rows, columns, figsize=(4.2 * columns, 4.0 * rows), squeeze=False
    )
    for axis in axes.ravel()[len(usable):]:
        axis.axis("off")
    for axis, run in zip(axes.ravel(), usable):
        matrix = run["matrix"]
        totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
        axis.imshow(normalized, vmin=0.0, vmax=1.0, cmap="Blues")
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                axis.text(
                    c, r, f"{normalized[r, c]:.2f}\n({matrix[r, c]})",
                    ha="center", va="center", fontsize=7,
                    color="white" if normalized[r, c] > 0.5 else "black",
                )
        axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=8)
        axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=8)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(run["label"], fontsize=10)
    figure.suptitle(
        "Held-out confusion matrices, summed over folds (row-normalized; counts in brackets)",
        fontsize=10,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)
    LOGGER.info("Saved %s", path)


def main() -> None:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # "±" on Windows consoles
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    runs = [load_run(*split_run(spec)) for spec in args.runs]
    problems = check_comparable(runs)
    if problems:
        message = "Runs are not directly comparable:\n  " + "\n  ".join(problems)
        if not args.allow_mismatch:
            raise SystemExit(message)
        LOGGER.warning(message)

    table = markdown_table(runs)
    print(table)
    if args.markdown_out:
        Path(args.markdown_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown_out).write_text(table + "\n", encoding="utf-8")
    plot_matrices(runs, Path(args.figure))


if __name__ == "__main__":
    main()
