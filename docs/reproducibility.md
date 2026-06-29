# Reproducibility Workflow

This repository is designed to rerun the fold-local validation pipeline from
public MOABB datasets.

## 1. Environment

Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install the PyTorch wheel that matches your hardware if the default `pip`
selection is not appropriate for your system.

## 2. Data Cache

Set a cache root if the default `./data` is not desired:

```bash
export EEG_DATA_ROOT=/path/to/eeg_cache
```

MOABB handles dataset downloads. The first run can take substantially longer
because the datasets must be downloaded and cached.

## 3. Smoke Test

```bash
python run_nested_validation.py \
  --dataset cho2017 \
  --decoders csp,riemann \
  --max-subjects 2 \
  --results-dir results/smoke_cho2017 \
  --clear-results
```

## 4. Main Runs

Run each dataset with the same seed and decoder list:

```bash
python run_nested_validation.py --dataset cho2017 \
  --decoders csp,riemann,eegnet,atcnet \
  --results-dir results/cho2017_seed42 --seed 42

python run_nested_validation.py --dataset lee2019_mi \
  --decoders csp,riemann,eegnet,atcnet \
  --results-dir results/lee2019_mi_seed42 --seed 42

python run_nested_validation.py --dataset schirrmeister2017 \
  --decoders csp,riemann,eegnet,atcnet \
  --results-dir results/schirrmeister2017_seed42 --seed 42
```

The result directories contain a machine-readable pickle artifact and a
human-readable `RESULTS.md` file.

## 5. Prediction Storage

Add `--store-predictions` to store fold-level predictions for secondary metrics:

```bash
python run_nested_validation.py --dataset cho2017 \
  --decoders csp,riemann,eegnet,atcnet \
  --results-dir results/cho2017_predictions_seed42 \
  --seed 42 --store-predictions
```
