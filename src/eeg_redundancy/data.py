"""Data loading — MOABB datasets.

Current validation centers on Cho2017. Each dataset is cached as a pickle after
first download.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import numpy as np

from .config import Config


def _atomic_pickle_dump(obj: Dict, path: Path) -> None:
    """Write a cache atomically so interrupted jobs do not leave corrupt files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    tmp.replace(path)


def _load_one_subject(dataset_obj, paradigm_obj, subj: int,
                      label_map: Dict[str, int], max_channels: int) -> Dict:
    X, y, _ = paradigm_obj.get_data(dataset=dataset_obj, subjects=[subj])
    labels = [label if label in label_map else str(label) for label in y]
    unknown = sorted({label for label in labels if label not in label_map})
    if unknown:
        raise ValueError(
            f"unmapped labels {unknown}; known={sorted(label_map)}")
    y_int = np.array([label_map[label] for label in labels], dtype=np.int64)
    X = X[:, :max_channels, :].astype(np.float32)
    return dict(X=X, y=y_int, n_trials=len(y_int),
                n_channels=X.shape[1], n_samples=X.shape[2])


def _load_moabb(dataset_obj, paradigm_obj, cfg: Config,
                cache_name: str, label_map: Dict[str, int],
                max_channels: int) -> Dict:
    """Generic MOABB loader with caching. Works for MI, SSVEP, etc."""
    cache_path = Path(cfg.cache_dir) / cache_name
    expected_subjects = list(dataset_obj.subject_list[:cfg.n_subjects])

    if cache_path.exists():
        print(f"Loading cached {cache_name}…")
        with open(cache_path, "rb") as f:
            all_data = pickle.load(f)
        print(f"  Loaded {len(all_data)} cached subjects from {cache_path}")

        missing = [s for s in expected_subjects if s not in all_data]
        extra = [s for s in all_data if s not in expected_subjects]
        if extra:
            print(f"  Note: cache has extra subjects outside configured set: "
                  f"{extra}")
        if not missing:
            return {s: all_data[s] for s in expected_subjects}

        print(f"  Cache is incomplete; missing subjects: {missing}")
        failures: Dict[int, str] = {}
        for subj in missing:
            try:
                all_data[subj] = _load_one_subject(
                    dataset_obj, paradigm_obj, subj, label_map, max_channels)
                v = all_data[subj]
                print(f"  Subj {subj}: {v['X'].shape}  "
                      f"({v['n_trials']} trials)")
            except Exception as e:
                failures[subj] = str(e)
                print(f"  Subj {subj}: FAILED — {e}")

        still_missing = [s for s in expected_subjects if s not in all_data]
        if still_missing:
            details = "; ".join(
                f"{s}: {failures.get(s, 'not loaded')}" for s in still_missing)
            raise RuntimeError(
                f"{cache_name} is incomplete. Missing subjects "
                f"{still_missing}. Repair the dataset download/cache before "
                f"running validation. Details: {details}")

        _atomic_pickle_dump(
            {s: all_data[s] for s in expected_subjects}, cache_path)
        print(f"  Repaired complete cache at {cache_path}")
        return {s: all_data[s] for s in expected_subjects}

    print(f"Downloading {cache_name} via MOABB (first run)…")
    all_data: Dict = {}
    failures: Dict[int, str] = {}
    for subj in expected_subjects:
        try:
            all_data[subj] = _load_one_subject(
                dataset_obj, paradigm_obj, subj, label_map, max_channels)
            v = all_data[subj]
            print(f"  Subj {subj}: {v['X'].shape}  "
                  f"({v['n_trials']} trials)")
        except Exception as e:
            failures[subj] = str(e)
            print(f"  Subj {subj}: FAILED — {e}")

    missing = [s for s in expected_subjects if s not in all_data]
    if missing:
        details = "; ".join(f"{s}: {failures.get(s, 'not loaded')}"
                            for s in missing)
        raise RuntimeError(
            f"Refusing to write incomplete {cache_name}. Missing subjects "
            f"{missing}. Details: {details}")

    _atomic_pickle_dump(all_data, cache_path)
    return all_data


def load_cho2017(cfg: Config) -> Dict:
    """Cho2017 — 52 subjects, 64 channels, binary MI (left/right hand).

    Cho et al., GigaScience, 2017.
    """
    from moabb.datasets import Cho2017 as Cho2017Dataset
    from moabb.paradigms import MotorImagery

    dataset  = Cho2017Dataset()
    paradigm = MotorImagery(
        n_classes=2, fmin=0.5, fmax=100., tmin=0., tmax=3.,
        resample=cfg.sfreq)
    label_map = {"left_hand": 0, "right_hand": 1}
    return _load_moabb(dataset, paradigm, cfg,
                       "cho2017_pooled.pkl", label_map, 64)


def load_lee2019_mi(cfg: Config) -> Dict:
    """Lee2019_MI / OpenBMI — 54 subjects, 62 EEG channels, binary MI."""
    from moabb.datasets import Lee2019_MI
    from moabb.paradigms import MotorImagery

    dataset = Lee2019_MI()
    paradigm = MotorImagery(
        n_classes=2, fmin=0.5, fmax=100., tmin=cfg.t_start,
        tmax=cfg.t_end, resample=cfg.sfreq)
    label_map = {"left_hand": 0, "right_hand": 1}
    return _load_moabb(dataset, paradigm, cfg,
                       "lee2019_mi_pooled.pkl", label_map, 62)


def load_schirrmeister2017(cfg: Config) -> Dict:
    """Schirrmeister2017 / High-Gamma Dataset — 128-channel, 4-class MI."""
    from moabb.datasets import Schirrmeister2017
    from moabb.paradigms import MotorImagery

    dataset = Schirrmeister2017()
    paradigm = MotorImagery(
        n_classes=4, fmin=0.5, fmax=100., tmin=cfg.t_start,
        tmax=cfg.t_end, resample=cfg.sfreq)
    label_map = {"left_hand": 0, "right_hand": 1, "feet": 2, "rest": 3}
    return _load_moabb(dataset, paradigm, cfg,
                       "schirrmeister2017_pooled.pkl", label_map, 128)
