# EEG Spectral-Temporal Redundancy for Motor-Imagery Decoding

This repository contains code for estimating and validating task-adaptive
spatial and temporal operating points for motor-imagery EEG decoding.

The implementation evaluates three public motor-imagery datasets through
fold-local nested validation:

- Cho2017
- Lee2019_MI / OpenBMI
- Schirrmeister2017 / High-Gamma Dataset

Supported decoder families include CSP+LDA, Riemannian MDM, EEGNet, and
ATCNet. A filter-bank CSP decoder is also implemented for additional classical
decoder comparisons.

## Repository Layout

```text
run_nested_validation.py       Command-line entry point
src/eeg_redundancy/            Core package
  config.py                    Configuration and default hyperparameters
  data.py                      MOABB dataset loading and caching
  models.py                    Classical and neural EEG decoders
  training.py                  Training and evaluation helpers
  bounds.py                    Spatial and temporal operating-point estimators
  validation.py                Fold-local nested validation
  statistics.py                Equivalence-testing utilities
  reporting.py                 Markdown result reporting
docs/
  reproducibility.md           Suggested reproduction workflow
```

Generated result folders, caches, model checkpoints, and local environment files
are intentionally excluded from version control.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build appropriate for your local CPU/GPU environment before
running neural decoders. See the official PyTorch installation selector for the
correct command for your system.

## Data

Datasets are loaded through MOABB. On first use, MOABB downloads the source data
and this code writes compact dataset caches under `./data` by default.

To use a different cache root:

```bash
export EEG_DATA_ROOT=/path/to/eeg_cache
```

## Quick Smoke Test

```bash
python run_nested_validation.py \
  --dataset cho2017 \
  --decoders csp,riemann \
  --max-subjects 2 \
  --results-dir results/smoke_cho2017 \
  --clear-results
```

## Full Validation Examples

```bash
python run_nested_validation.py \
  --dataset cho2017 \
  --decoders csp,riemann,eegnet,atcnet \
  --results-dir results/cho2017_seed42 \
  --seed 42

python run_nested_validation.py \
  --dataset lee2019_mi \
  --decoders csp,riemann,eegnet,atcnet \
  --results-dir results/lee2019_mi_seed42 \
  --seed 42

python run_nested_validation.py \
  --dataset schirrmeister2017 \
  --decoders csp,riemann,eegnet,atcnet \
  --results-dir results/schirrmeister2017_seed42 \
  --seed 42
```

Each run writes:

- `exp_nested_validation.pkl`: fold-level nested-validation artifact
- `statistics_nested.pkl`: subject-level statistical summary
- `RESULTS.md`: human-readable run summary

Use `--store-predictions` when secondary metrics requiring fold-level
predictions are needed.

## Method Summary

For each subject and outer fold, the spatial and temporal operating points are
estimated only from the training partition and then applied to the held-out
partition. This prevents held-out trials from influencing channel counts,
channel subsets, or sampling-rate choices.

T1 estimates a spatial operating point from class-conditional covariance spectra
in the motor-imagery task band. T2 estimates a temporal operating point from
task-band spectral structure and a covariance-precision floor. T3 evaluates the
joint spatial-temporal operating point obtained by combining T1 and T2.
