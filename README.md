# Subject-Independent Sleep Stage Classification with Sensor-Data Augmentation

[![CI](https://github.com/hamza-aiexpert/SleepStageClassification/actions/workflows/ci.yml/badge.svg)](https://github.com/hamza-aiexpert/SleepStageClassification/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
<!-- Add the Zenodo DOI badge here after the v1.0 release is archived. -->

This repository is a corrected, reproducible rebuild of my MPhil thesis
(University of the Punjab, December 2025) on sleep stage classification with
sensor-data augmentation. The task is 5-class sleep staging (Wake, N1, N2,
N3, REM) from 30-second epochs of 8-channel
polysomnography (six EEG and two EOG channels at 200 Hz) in ISRUC-Sleep
subgroup I (99 of its 100 subjects; see [Method details](#method-details)). While rebuilding the thesis code I found that its
evaluation leaked test information: epochs were split at random rather than by
subject, normalization was fitted on the full dataset, Borderline-SMOTE was
applied before splitting, and padded epochs carried Wake labels. This repository
fixes all four. Every subject is held out exactly once in subject-wise
cross-validation, and nothing fitted in training sees held-out subjects. The
experiments compare a compact 1D CNN with EEG augmentations, class-weighted
loss, a CNN + BiLSTM sequence model, leakage-free SMOTE in embedding space, and
channel ablations. **Only numbers produced by this corrected protocol are
reported here; the thesis figures are not results of this repository.**

## Contents

- [Pipeline](#pipeline)
- [Thesis vs corrected protocol](#thesis-vs-corrected-protocol)
- [Results](#results)
- [How to reproduce](#how-to-reproduce)
- [Method details](#method-details)
- [Repository layout](#repository-layout)
- [Limitations and next steps](#limitations-and-next-steps)
- [Citation](#citation)

## Pipeline

```mermaid
flowchart LR
    A["ISRUC subgroup I<br/>raw .rec (EDF) +<br/>scorer 1 hypnograms"] --> B["prepare_isruc.py<br/>8 channels, 200 Hz,<br/>30 s epochs, no padding"]
    B --> C["Subject-wise outer folds<br/>StratifiedGroupKFold, k=5"]
    C --> D["Inner subject-wise split<br/>train / validation"]
    C --> T["Held-out subjects<br/>(touched once)"]
    D --> E["Normalization fitted on<br/>inner-train subjects only"]
    E --> F["Training: augmentation,<br/>class weights, CNN or<br/>CNN + BiLSTM"]
    F --> G["Early stopping on<br/>validation macro-F1"]
    G --> H["Evaluate on held-out<br/>subjects"]
    T --> H
    H --> I["summary.json,<br/>fold_metrics.csv,<br/>confusion matrices"]
    I --> J["summarize_results.py<br/>mean ± std table, figure"]
```

## Thesis vs corrected protocol

The thesis notebooks are not part of this repository. These are the four
problems found in them and how this code handles each one.

| | Thesis notebooks | This repository | Why it matters |
|---|---|---|---|
| **Data split** | `StratifiedKFold(shuffle=True)` over individual 30 s epochs from all subjects pooled | `StratifiedGroupKFold` over **subjects**, plus an inner subject-wise split for early stopping | Neighbouring epochs of the same night are strongly correlated. With epoch-level folds, every test subject also appears in training, so the score measures recognition of known recordings rather than generalization to new people. |
| **Oversampling** | Borderline-SMOTE on the whole dataset (raw 6000×8 epochs) **before** splitting | Class-weighted loss, or SMOTE on CNN embeddings of **inner-training epochs only** (`--oversample feature-smote`) | SMOTE creates new samples by interpolating between real ones. Done before the split, training samples are built partly from epochs that later sit in the test fold, so near-copies of test data are trained on. |
| **Normalization** | Z-score with the mean and std of the full concatenated dataset | Per-channel statistics from inner-training subjects only | Statistics computed on test data are a small but real leak, and they hide the shift in amplitude between subjects that a deployed model would face. |
| **Labels** | Recordings padded to 880 epochs; padded epochs labelled Wake | Labels rebuilt from the raw scorer 1 hypnograms; nothing padded; trailing all-zero epochs dropped | Padded epochs are trivial to classify and inflate the Wake class, raising accuracy without any real staging skill. |

Each fix makes the evaluation stricter, so numbers from this repository are
expected to be lower than the thesis figures. They are, however, the numbers
that describe performance on people the model has never seen.

The rebuild also fixes augmentations that applied FFT and roll along the wrong
axis of `(6000, 8)` epochs, and replaces a fully connected layer tied to the
6000-sample input with global average pooling.

## Results

Every row comes from a full run on ISRUC subgroup I (99 subjects, 89,283
labeled epochs) and was produced by `scripts/summarize_results.py` from that
run's `summary.json`.

All rows use `--seed 42 --folds 5`, so every experiment sees exactly the same
subject-wise folds. Values are mean ± std over the 5 held-out folds.

**Augmentation and imbalance (single-epoch CNN)**

| Experiment | Accuracy | Macro-F1 | Cohen's kappa | F1 N1 | F1 REM |
|---|---|---|---|---|---|
| Baseline CNN | 0.768 ± 0.031 | 0.736 ± 0.031 | 0.699 ± 0.040 | 0.445 ± 0.036 | 0.761 ± 0.058 |
| + Gaussian noise | 0.772 ± 0.027 | 0.741 ± 0.029 | 0.704 ± 0.034 | 0.456 ± 0.045 | 0.768 ± 0.056 |
| + Combined augmentations | 0.762 ± 0.026 | 0.733 ± 0.029 | 0.692 ± 0.034 | 0.451 ± 0.058 | 0.760 ± 0.054 |
| + Class weights | 0.741 ± 0.028 | 0.722 ± 0.029 | 0.670 ± 0.036 | 0.470 ± 0.032 | 0.734 ± 0.059 |

What these four runs show, read from the per-fold files:

- Gaussian noise and combined augmentations change macro-F1 by less than
  0.01, well inside the fold-to-fold spread, so neither is clearly better
  than the baseline.
- Class weights raise N1 recall (0.39 to 0.52 in the summed confusion
  matrices) but lower Wake and N2 recall; accuracy and kappa are lower than
  the baseline in all 5 folds.
- N1 is the hardest stage in every run (F1 0.45 to 0.47); it is most often
  predicted as N2.
- Fold 3 is the weakest fold in all four runs (macro-F1 0.67 to 0.69).

![Held-out confusion matrices summed over the 5 folds](docs/figures/confusion_matrices.png)

**Research extensions**

| Experiment | Accuracy | Macro-F1 | Cohen's kappa | F1 N1 | F1 REM |
|---|---|---|---|---|---|
| CNN + BiLSTM (L=15) | 0.753 ± 0.023 | 0.721 ± 0.022 | 0.680 ± 0.030 | 0.453 ± 0.023 | 0.725 ± 0.045 |
| Feature-space SMOTE | 0.737 ± 0.018 | 0.716 ± 0.019 | 0.667 ± 0.023 | 0.456 ± 0.034 | 0.749 ± 0.043 |
| EEG channels only | 0.761 ± 0.019 | 0.728 ± 0.022 | 0.690 ± 0.026 | 0.431 ± 0.050 | 0.753 ± 0.031 |
| C4 only | 0.727 ± 0.017 | 0.674 ± 0.023 | 0.645 ± 0.021 | 0.292 ± 0.058 | 0.690 ± 0.037 |

The feature-space SMOTE run also scores two controls on the same encoder in
every fold:

| Classifier | Accuracy | Macro-F1 | Cohen's kappa |
|---|---|---|---|
| CNN end-to-end | 0.768 ± 0.031 | 0.736 ± 0.031 | 0.699 ± 0.040 |
| Head, no SMOTE | 0.775 ± 0.025 | 0.745 ± 0.031 | 0.709 ± 0.033 |
| Head + Borderline-SMOTE | 0.737 ± 0.018 | 0.716 ± 0.019 | 0.667 ± 0.023 |

What the extensions show:

- Borderline-SMOTE in feature space lowers macro-F1 compared with the same
  head without SMOTE in all 5 folds. Against the baseline CNN's confusion
  matrix it raises N1 recall (0.39 to 0.48) and N3 recall (0.82 to 0.90), but
  N2 recall falls from 0.81 to 0.58, mostly to N1 and N3.
- The head without SMOTE is above the end-to-end CNN in 4 of 5 folds, by
  0.009 macro-F1 on average.
- The CNN + BiLSTM is above the baseline in 3 folds and below it in 2, so
  15-epoch context did not give a clear gain with these settings.
- Dropping the two EOG channels costs 0.008 macro-F1 on average (above the
  baseline in 2 of 5 folds).
- A single C4 channel is below the baseline in all 5 folds, and N1 suffers
  most (F1 0.29).

![Held-out confusion matrices of the research extensions](docs/figures/confusion_matrices_extensions.png)

## How to reproduce

### On a free GPU (recommended)

The full float32 dataset is about 17 GB, so the experiments are meant for Colab
or Kaggle. Open
[`notebooks/run_experiments.ipynb`](notebooks/run_experiments.ipynb)
([open in Colab](https://colab.research.google.com/github/hamza-aiexpert/SleepStageClassification/blob/main/notebooks/run_experiments.ipynb)),
point `RAW_DIR` at the ISRUC subgroup I files, and run all cells. The notebook
converts one subject at a time to save disk space, writes results to persistent
storage, and skips finished subjects and experiments if a session restarts. Set
`RUN_PHASE2 = True` to include the research extensions.

### Locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# Tests and a synthetic smoke run (no real data needed)
pytest
python scripts/make_synthetic_data.py --out-dir data/synthetic
python src/train.py --data-dir data/synthetic --output-dir results/smoke \
  --folds 3 --epochs 3 --batch-size 8 --augment combined --save-plots
```

### Data preparation

Download ISRUC-Sleep subgroup I from the official site,
<https://sleeptight.isr.uc.pt/>. The data is not redistributed here. Then:

```bash
python scripts/prepare_isruc.py --raw-dir path/to/subgroupI --out-dir data/isruc_subgroup1 --exclude 8
python scripts/check_data.py --data-dir data/isruc_subgroup1
```

`prepare_isruc.py` reads each `<id>.rec` (an EDF file) and its scorer 1
hypnogram `<id>_1.txt`. It selects LOC, ROC, F3, C3, O1, F4, C4 and O2 by name,
checks the 200 Hz rate, cuts 30-second epochs from the start of the recording,
keeps `min(signal epochs, hypnogram lines)`, and never pads. Length mismatches
and amplifier saturation are written to `prep_report.csv`. If a recording uses
other channel names, the script stops and lists the names it found; pass
`--channel-map` to map them.

Arrays from the thesis-era preprocessing (padded to 880 epochs) can be kept;
rebuild their labels instead, which turns padded Wake labels into Unknown (code
6, dropped by training):

```bash
python scripts/build_labels.py --data-dir data/isruc_subgroup1 --raw-dir path/to/subgroupI
```

Expected layout:

```text
data/isruc_subgroup1/<id>/
  input.npy      # (epochs, 6000, 8) float32; (epochs, 8, 6000) is also accepted
  labels.npy     # ISRUC codes: 0=Wake, 1=N1, 2=N2, 3=N3, 5=REM, 6=Unknown
  channels.json  # channel order (written by prepare_isruc.py)
```

### Experiments

```bash
D=data/isruc_subgroup1
python src/train.py --data-dir $D --output-dir results/baseline --folds 5 --seed 42 --augment none --save-plots
python src/train.py --data-dir $D --output-dir results/noise    --folds 5 --seed 42 --augment noise --save-plots
python src/train.py --data-dir $D --output-dir results/combined --folds 5 --seed 42 --augment combined --save-plots
python src/train.py --data-dir $D --output-dir results/weighted --folds 5 --seed 42 --augment none --class-weights --save-plots

# Research extensions
python src/train.py --data-dir $D --output-dir results/seq_bilstm    --folds 5 --seed 42 --model seq --seq-len 15 --batch-size 8
python src/train.py --data-dir $D --output-dir results/feature_smote --folds 5 --seed 42 --oversample feature-smote --smote-kind borderline
python src/train.py --data-dir $D --output-dir results/eeg_only      --folds 5 --seed 42 --channels-subset eeg
python src/train.py --data-dir $D --output-dir results/c4_only       --folds 5 --seed 42 --channels-subset C4

# Table and figure
python scripts/summarize_results.py "Baseline CNN=results/baseline" \
  "+ Gaussian noise=results/noise" "+ Combined augmentations=results/combined" \
  "+ Class weights=results/weighted" --figure docs/figures/confusion_matrices.png
python scripts/summarize_results.py "CNN + BiLSTM (L=15)=results/seq_bilstm" \
  "Feature-space SMOTE=results/feature_smote" "EEG channels only=results/eeg_only" \
  "C4 only=results/c4_only" --figure docs/figures/confusion_matrices_extensions.png
```

Quote `--data-dir` if the path contains spaces. `summarize_results.py` refuses
to compare runs that used different seeds, folds or held-out subjects.

Each run writes `summary.json` (configuration, per-fold metrics, held-out
subjects, confusion matrices, mean ± std), `fold_metrics.csv`,
`fold_{k}_report.txt` and, with `--save-plots`, `confusion_matrix_fold_{k}.png`.
Checkpoints go to `checkpoints/` and are not committed. `--fit-final` also
trains a deployable model on all subjects and writes `inference_metadata.json`.

Each finished fold is also saved to `folds/fold_{k}.json`. If a run is
interrupted, for example by a Colab disconnect, starting the same command again
skips the finished folds and gives the same results as an uninterrupted run,
because every fold is seeded with `seed + fold`. Saved folds from different
settings or data are refused rather than mixed. `--no-resume` retrains every
fold.

## Method details

**Data.** ISRUC-Sleep subgroup I: 100 subjects with sleep disorders, full-night
PSG, two human scorers. Labels come from scorer 1. Eight channels (LOC-A2,
ROC-A1, F3-A2, C3-A2, O1-A2, F4-A1, C4-A1, O2-A1) at 200 Hz, so each 30-second
epoch is 6000 × 8 samples. Unknown-stage epochs are dropped from training and
evaluation.

**Excluded subject.** Subject 8 is left out of every experiment because its
recording has no F3 or F4 channel. All results therefore use the remaining 99
subjects with all eight channels. The notebook passes `--exclude 8` to
`scripts/prepare_isruc.py`, which records the exclusion in
`excluded_subjects.json` next to the prepared data.

**Evaluation protocol.** For each of 5 outer folds:

1. hold out about a fifth of the subjects (`StratifiedGroupKFold` by subject);
2. split the remaining subjects again into inner train and inner validation;
3. fit normalization on inner-train subjects only;
4. apply augmentation, class weights and SMOTE to inner-train data only;
5. early-stop on inner-validation macro-F1 (patience 7, at most 40 epochs);
6. evaluate the selected model once on the held-out subjects.

Each subject is tested exactly once. Every fold is seeded with `seed + fold`,
so a fold's model does not depend on earlier folds, and the same seed gives the
same folds across experiments. Metrics are accuracy, macro-F1, Cohen's kappa and
per-class F1, reported as mean ± std (population std) over folds.

**Model.** A compact 1D CNN (four convolution blocks with BatchNorm, global
average pooling, dropout; about 87k parameters for 8 channels) trained with
AdamW, learning rate 1e-3 halved on plateau, and gradient clipping.

**Augmentations** (training data only, each applied with probability 0.5):
Gaussian noise, amplitude scaling, time shift, frequency shift, time masking and
segment permutation. `combined` = noise + scaling + time shift + frequency
shift.

**Sequence model (`--model seq`).** The CNN encodes each epoch and a
bidirectional LSTM reads `--seq-len` neighbouring epochs (default 15, 7.5
minutes). Windows are built inside each subject and never cross subjects;
unscored epochs inside a window give context but no loss. At test time each
epoch is encoded once and predicted from the window that centres it as far as
the recording allows, so every labeled epoch gets exactly one prediction and
the metrics cover the same epochs as the single-epoch CNN. The model has about
352k parameters, which should be kept in mind when comparing.

**Feature-space SMOTE (`--oversample feature-smote`).** This answers the thesis
question without leakage. After the CNN is trained, a scaler, SMOTE or
Borderline-SMOTE, and a logistic-regression head are fitted on inner-training
embeddings only; held-out embeddings are only transformed and predicted. Each
fold also records the end-to-end CNN and the same head without SMOTE, so any
change can be attributed to SMOTE rather than to retraining the head.

**Channel ablation (`--channels-subset`).** `all`, `eeg`, `eog`, `eeg+eog`, or
channel names such as `C4` or `C3+C4`. Normalization is fitted on the selected
channels of training subjects only.

## Repository layout

```text
src/
  data.py              subject discovery, label mapping, splits, normalization, Dataset
  isruc.py             raw ISRUC readers: EDF signals, hypnograms, channel names
  augmentations.py     shape-preserving EEG augmentations
  models.py            compact 1D CNN and CNN + BiLSTM sequence model
  sequence.py          per-subject windows, one prediction per epoch
  oversample.py        feature-space SMOTE on training embeddings only
  train.py             subject-wise cross-validation and evaluation
  utils.py             seeding, metrics, JSON helpers
scripts/
  prepare_isruc.py     raw ISRUC subgroup I -> input.npy / labels.npy
  build_labels.py      rebuild labels.npy for thesis-era arrays
  summarize_results.py results table and combined confusion matrices
  check_data.py        validate a prepared dataset
  make_synthetic_data.py  synthetic data for tests and CI
notebooks/
  run_experiments.ipynb   Colab/Kaggle notebook for all experiments
tests/                 pytest suite (run in CI on every push)
```

## Limitations and next steps

**Limitations**

- Research code; not a clinical or diagnostic device.
- One dataset, and labels from one scorer. Agreement between the two ISRUC
  scorers would be a useful reference point but is not measured yet.
- Subgroup I subjects have sleep disorders, so results may not transfer to
  healthy sleepers or to other recording setups.
- Augmentation strengths were not tuned; they are fixed and applied online.
- The CNN is deliberately small; the sequence model is larger, so the two are
  not matched in capacity.

**Next steps**

- Cross-dataset evaluation: train on ISRUC, test on Sleep-EDF after resampling
  and channel matching.
- Compare against scorer 2 and report inter-scorer agreement.
- Tune augmentation strength on the inner validation split.
- Calibration and per-subject error analysis, especially for N1.

## Citation

If you use this code, please cite it via the repository's **"Cite this
repository"** button (generated from [`CITATION.cff`](CITATION.cff)), and cite
the ISRUC-Sleep dataset. The thesis entry is for the original work; its
reported numbers came from the leaky protocol described above and are not
results of this repository.

```bibtex
@software{hamza_sleepstage_2026,
  author  = {Hamza, Syed Muhammad},
  title   = {Optimizing Sleep Stage Classification with Deep Learning Using Sensor Data Augmentation Strategy},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/hamza-aiexpert/SleepStageClassification}
}

@mastersthesis{hamza_thesis_2025,
  author  = {Hamza, Syed Muhammad},
  title   = {Optimizing Sleep Stage Classification with Deep Learning Using Sensor Data Augmentation Strategy},
  school  = {University of the Punjab},
  type    = {MPhil thesis},
  year    = {2025},
  month   = dec
}

@article{khalighi2016isruc,
  title   = {ISRUC-Sleep: A comprehensive public dataset for sleep researchers},
  author  = {Khalighi, Sirvan and Sousa, Teresa and Santos, Jos{\'e} Moutinho and Nunes, Urbano},
  journal = {Computer Methods and Programs in Biomedicine},
  volume  = {124},
  pages   = {180--192},
  year    = {2016},
  doi     = {10.1016/j.cmpb.2015.10.013}
}
```

<!-- After the Zenodo release: add `doi = {...}` to the software entry. -->

## License

Code: MIT. The ISRUC-Sleep data remains under its own terms and is not
redistributed here.
