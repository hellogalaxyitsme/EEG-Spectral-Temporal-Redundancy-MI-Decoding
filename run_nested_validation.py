"""Run leakage-free nested validation for MI-EEG redundancy analysis."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from eeg_redundancy import config as config_module
from eeg_redundancy.config import Config
from eeg_redundancy.data import (
    load_cho2017,
    load_lee2019_mi,
    load_schirrmeister2017,
)
from eeg_redundancy.reporting import write_nested_results_report
from eeg_redundancy.training import set_global_seed
from eeg_redundancy.validation import (
    run_leakage_free_statistics,
    run_leakage_free_validation,
)


DATASETS = ("cho2017", "lee2019_mi", "schirrmeister2017")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fold-local MI-EEG spatial/temporal redundancy validation."
    )
    parser.add_argument("--dataset", choices=DATASETS, default="cho2017")
    parser.add_argument("--decoders", default="csp,riemann,eegnet,atcnet",
                        help="Comma-separated decoder list.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--data-root", default=os.environ.get("EEG_DATA_ROOT", "./data"),
                        help="Root directory for MOABB caches.")
    parser.add_argument("--max-subjects", type=int, default=None,
                        help="Optional first-N subject subset for smoke tests.")
    parser.add_argument("--store-predictions", action="store_true",
                        help="Store held-out fold predictions for secondary metrics.")
    parser.add_argument("--clear-results", action="store_true",
                        help="Remove an existing result directory before running.")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip writing RESULTS.md.")
    return parser.parse_args()


def configure_dataset(cfg: Config, dataset: str, data_root: str) -> None:
    root = Path(data_root)
    cfg.dataset_name = dataset

    if dataset == "cho2017":
        cfg.n_subjects = 52
        cfg.n_classes = 2
        cfg.n_channels = 64
        cfg.sfreq = 250.0
        cfg.t_start = 0.0
        cfg.t_end = 3.0
        cfg.results_dir = "./results/cho2017_seed42"
        cfg.cache_dir = str(root / "cho2017")
    elif dataset == "lee2019_mi":
        cfg.n_subjects = 54
        cfg.n_classes = 2
        cfg.n_channels = 62
        cfg.sfreq = 1000.0
        cfg.t_start = 0.0
        cfg.t_end = 4.0
        cfg.results_dir = "./results/lee2019_mi_seed42"
        cfg.cache_dir = str(root / "lee2019_mi")
    elif dataset == "schirrmeister2017":
        cfg.n_subjects = 14
        cfg.n_classes = 4
        cfg.n_channels = 128
        cfg.sfreq = 500.0
        cfg.t_start = 0.0
        cfg.t_end = 4.0
        cfg.results_dir = "./results/schirrmeister2017_seed42"
        cfg.cache_dir = str(root / "schirrmeister2017")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def load_dataset(cfg: Config, dataset: str) -> dict:
    if dataset == "cho2017":
        return load_cho2017(cfg)
    if dataset == "lee2019_mi":
        return load_lee2019_mi(cfg)
    if dataset == "schirrmeister2017":
        return load_schirrmeister2017(cfg)
    raise ValueError(f"Unsupported dataset: {dataset}")


def limit_subjects(data: dict, max_subjects: int | None) -> dict:
    if max_subjects is None:
        return data
    if max_subjects < 1:
        raise ValueError("--max-subjects must be >= 1")
    return dict(list(data.items())[:max_subjects])


def main() -> None:
    args = parse_args()
    cfg = Config()
    cfg.seed = args.seed
    cfg.store_predictions = args.store_predictions
    configure_dataset(cfg, args.dataset, args.data_root)
    if args.results_dir:
        cfg.results_dir = args.results_dir

    config_module.DECODERS[:] = [
        item.strip() for item in args.decoders.split(",") if item.strip()
    ]
    set_global_seed(cfg.seed)

    results_dir = Path(cfg.results_dir)
    if args.clear_results and results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {args.dataset}")
    print(f"Decoders: {config_module.DECODERS}")
    print(f"Device: {cfg.device}")
    start = time.time()

    data = limit_subjects(load_dataset(cfg, args.dataset), args.max_subjects)
    if not data:
        raise RuntimeError("No subjects were loaded.")
    first = next(iter(data.values()))
    cfg.n_channels = first["n_channels"]
    cfg.n_samples = first["n_samples"]

    result = run_leakage_free_validation(data, cfg)
    stats = run_leakage_free_statistics(result, cfg)
    if not args.no_report:
        write_nested_results_report(result, stats, cfg)
    print(f"Completed in {(time.time() - start) / 60.0:.1f} minutes.")


if __name__ == "__main__":
    main()
