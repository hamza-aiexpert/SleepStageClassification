# Subject-Independent Sleep Stage Classification with Sensor-Data Augmentation

Clean, reproducible pipeline for 5-class sleep staging on the ISRUC-Sleep dataset
(Wake, N1, N2, N3, REM) using a compact 1D CNN and EEG augmentations.

> This repository is a corrected rebuild of an MPhil thesis pipeline. The original
> notebooks split 30-second epochs randomly, computed normalization statistics on
> the full dataset, and applied Borderline-SMOTE before splitting. Those choices
> leak test information. This repository splits by subject, fits normalization on
> training subjects only, and never touches held-out subjects during training or
> early stopping.

## What is implemented

- Subject-wise outer `StratifiedGroupKFold` evaluation.
- Inner subject-wise validation split for early stopping and model selection.
- Train-only normalization (per-channel, global, or none).
- Shape-preserving augmentations: Gaussian noise, amplitude scaling, time shift,
  frequency shift, time masking, and segment permutation.
- Compact 1D CNN (roughly 100k parameters) with BatchNorm, dropout, and global
  average pooling.
- Class-weighted cross-entropy instead of pre-split SMOTE.
- Deterministic seeds, CSV/JSON metrics, confusion matrices, per-class reports.
- Optional final model plus inference metadata for deployment.

## Why not SMOTE?

SMOTE interpolates raw 6,000 x 8 EEG epochs in 48,000-dimensional space. Beyond
being scientifically questionable for EEG, applying it before the train/test split
leaks synthetic information. Use the class-weighted loss in this repository, or
apply a sampler inside the training fold only. A feature-space SMOTE baseline is a
good next experiment.

## Data preparation

Download ISRUC-Sleep subgroup I from the official source
(<https://sleeptight.isr.uc.pt/>). The data is not included. Then convert the
raw files (`<id>.rec`, an EDF file, plus the scorer 1 hypnogram `<id>_1.txt`):

```bash
python scripts/prepare_isruc.py --raw-dir path/to/subgroupI --out-dir data/isruc_subgroup1
python scripts/check_data.py --data-dir data/isruc_subgroup1
```

`prepare_isruc.py` selects the eight channels by name (LOC, ROC, F3, C3, O1,
F4, C4, O2 with their A1/A2 references), checks the 200 Hz rate, cuts 30-second
epochs from the start of the recording, keeps `min(signal epochs, hypnogram
lines)`, and never pads. Every length mismatch is logged and written to
`prep_report.csv`. If a recording uses other channel names, the script stops
and lists the names it found; pass `--channel-map` to map them.

If you already have arrays from the thesis-era preprocessing (padded to 880
epochs), rebuild their labels from the raw hypnograms instead:

```bash
python scripts/build_labels.py --data-dir data/isruc_subgroup1 --raw-dir path/to/subgroupI
```

Epochs past the end of the hypnogram become code 6 (Unknown) and are dropped by
training, instead of keeping the padded Wake labels.

To run all Phase 1 experiments on a free GPU, open
[`notebooks/run_experiments.ipynb`](notebooks/run_experiments.ipynb) in Colab
or Kaggle.

## Data layout

```text
data/isruc_subgroup1/
  1/
    input.npy    # (epochs, 6000, 8) or (epochs, 8, 6000), float32
    labels.npy   # (epochs,), ISRUC codes: 0=Wake, 1=N1, 2=N2, 3=N3, 5=REM, 6=Unknown
  2/
  ...
```

Label 6 (unknown) and any other unmapped codes are dropped with a warning and
counted in the logs.

### Data caveat

The earlier preprocessing notebook padded short recordings with all-zero signal
epochs and Wake labels. This pipeline drops trailing all-zero epochs by default;
pass `--keep-zero-epochs` if you intentionally want to keep them. Padded epochs
that contain non-zero signal but carry a padded Wake label cannot be detected
automatically, so rebuild `labels.npy` from the raw annotations
(`scripts/build_labels.py`) or regenerate the arrays (`scripts/prepare_isruc.py`)
before reporting final numbers.

## Quickstart (synthetic smoke test)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt

python scripts/make_synthetic_data.py --out-dir data/synthetic
python scripts/check_data.py --data-dir data/synthetic
python src/train.py \
  --data-dir data/synthetic \
  --output-dir results/smoke \
  --folds 3 \
  --epochs 3 \
  --batch-size 8 \
  --augment combined \
  --save-plots
```

## Real experiments

```bash
# Baseline, no augmentation
python src/train.py --data-dir data/isruc_subgroup1 --output-dir results/baseline \
  --folds 5 --epochs 40 --augment none --save-plots

# Gaussian noise + scaling + time shift + frequency shift
python src/train.py --data-dir data/isruc_subgroup1 --output-dir results/combined \
  --folds 5 --epochs 40 --augment combined --save-plots

# Class-weighted loss for imbalance
python src/train.py --data-dir data/isruc_subgroup1 --output-dir results/weighted \
  --folds 5 --epochs 40 --augment none --class-weights --save-plots

# Train a deployable final model using all subjects, with a subject-wise
# validation split for early stopping
python src/train.py --data-dir data/isruc_subgroup1 --output-dir results/final \
  --folds 5 --epochs 40 --augment none --class-weights --fit-final
```

Use the same `--seed` and `--folds` for every variant so the subject-wise folds
are identical and the comparison is fair. Quote `--data-dir` if the path contains
spaces.

## Repository layout

```text
src/data.py             subject discovery, label mapping, splits, normalization, Dataset
src/augmentations.py    shape-preserving EEG augmentations
src/models.py           compact 1D CNN
src/train.py            subject-wise cross-validation and evaluation
src/utils.py            seeding, metrics, JSON helpers
src/isruc.py            raw ISRUC readers: EDF signals, hypnograms, channel names
scripts/prepare_isruc.py     raw ISRUC subgroup I -> input.npy / labels.npy
scripts/build_labels.py      rebuild labels.npy for thesis-era arrays
scripts/summarize_results.py results table and combined confusion matrices
scripts/check_data.py   validate a folder-drop dataset
scripts/make_synthetic_data.py  generate a smoke-test dataset
notebooks/run_experiments.ipynb Colab/Kaggle notebook for the Phase 1 runs
tests/                  pytest suite
```

After the runs finish, build the results table and figure with:

```bash
python scripts/summarize_results.py "Baseline CNN=results/baseline" \
  "+ Gaussian noise=results/noise" "+ Combined augmentations=results/combined" \
  "+ Class weights=results/weighted" --figure docs/figures/confusion_matrices.png
```

## Outputs

- `fold_metrics.csv`
- `summary.json` (mean and standard deviation across held-out folds)
- `fold_{k}_report.txt` (per-class precision, recall, F1)
- `confusion_matrix_fold_{k}.png` (with `--save-plots`)
- `checkpoints/fold_{k}_best.pt`
- `checkpoints/final_model.pt` and `inference_metadata.json` (with `--fit-final`)

## Results

> **Pending.** The full ISRUC subgroup I runs have not been completed yet. This
> table will be filled only from the `summary.json` and `fold_metrics.csv` files
> those runs produce (via `scripts/summarize_results.py`). The accuracy reported
> in the original thesis came from a protocol with test leakage and is not a
> result of this repository.

| Experiment | Accuracy | Macro-F1 | Cohen's kappa | F1 N1 | F1 REM |
|---|---|---|---|---|---|
| Baseline CNN | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| + Gaussian noise | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| + Combined augmentations | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| + Class weights | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

Mean ± std over 5 subject-wise held-out folds, `--seed 42`.

## Evaluation protocol

For each outer fold:

1. Hold out a set of subjects (never individual epochs).
2. Split the remaining subjects into inner train and inner validation.
3. Fit normalization on inner train only.
4. Apply augmentations only to inner train.
5. Early-stop on inner validation macro-F1.
6. Report metrics on the held-out outer subjects once.

This is stricter than epoch-level random splits and is the minimum standard for a
sleep-staging benchmark.

## Limitations

- Research benchmark only; not a clinical or diagnostic device.
- Single dataset; cross-dataset validation (for example Sleep-EDF or SHHS) is
  future work.
- Augmentations are applied online; their strengths were not tuned per subject.
- The model is deliberately compact for reproducibility and deployment.

## Citation

If you use this code, please cite the ISRUC dataset and the thesis.

```bibtex
@article{isruc2016,
  title={ISRUC-Sleep: A comprehensive public dataset for sleep researchers},
  author={Khalighi, Sirvan and Sousa, Teresa and Santos, Jose Moutinho and Nunes, Urbano},
  journal={Computer Methods and Programs in Biomedicine},
  volume={124},
  pages={180--192},
  year={2016},
  doi={10.1016/j.cmpb.2015.10.013}
}
```

Add your thesis citation to `CITATION.cff` before publishing.

## License

Code: MIT. The ISRUC data remains under its own terms and is not redistributed
here.
