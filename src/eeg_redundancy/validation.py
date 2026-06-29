"""Leakage-free bound validation harness.

This module is the public evaluation path. For each subject and outer
fold, bound quantities are estimated from the training split only, then tested
on the held-out split.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .config import Config, DECODERS
from .statistics import _verdict
from .bounds import compute_spatial_saturation, compute_temporal_saturation
from .training import evaluate_train_test


def _subject_ids(data: Dict) -> List:
    return list(data.keys())


def _subject_seed_id(subj) -> int:
    """Return a deterministic integer seed component for a subject ID."""
    try:
        return int(subj)
    except (TypeError, ValueError):
        text = str(subj)
        return sum((i + 1) * ord(ch) for i, ch in enumerate(text))


def _folds_for(y: np.ndarray, cfg: Config) -> StratifiedKFold:
    _, counts = np.unique(y, return_counts=True)
    n_folds = max(2, min(cfg.n_folds, int(counts.min())))
    return StratifiedKFold(
        n_splits=n_folds, shuffle=True, random_state=cfg.seed)


def _eval(decoder: str, X_train: np.ndarray, y_train: np.ndarray,
          X_test: np.ndarray, y_test: np.ndarray, cfg: Config,
          n_epochs: int, fold_seed: int, channels=None,
          fs=None, return_predictions: bool = False):
    return evaluate_train_test(
        X_train, y_train, X_test, y_test, decoder, cfg, n_epochs,
        channel_indices=channels, resample_rate=fs, seed=fold_seed,
        return_predictions=return_predictions)


def _eval_timed(decoder: str, X_train: np.ndarray, y_train: np.ndarray,
                X_test: np.ndarray, y_test: np.ndarray, cfg: Config,
                n_epochs: int, fold_seed: int, channels=None,
                fs=None, return_predictions: bool = False):
    """Evaluate one configuration and return accuracy, time, and predictions."""
    t0 = time.perf_counter()
    if return_predictions:
        acc, y_pred = _eval(
            decoder, X_train, y_train, X_test, y_test, cfg, n_epochs,
            fold_seed, channels=channels, fs=fs, return_predictions=True)
        record = {
            "y_true": np.asarray(y_test, dtype=int),
            "y_pred": np.asarray(y_pred, dtype=int),
        }
    else:
        acc = _eval(
            decoder, X_train, y_train, X_test, y_test, cfg, n_epochs,
            fold_seed, channels=channels, fs=fs)
        record = None
    return acc, float(time.perf_counter() - t0), record


def _atomic_pickle_dump(obj: Dict, path: Path) -> None:
    """Atomically write a pickle checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    tmp.replace(path)


def _new_results(data: Dict, cfg: Config) -> Dict:
    return {
        "seed": cfg.seed,
        "complete": False,
        "checkpoint_version": 2,
        "metadata": {
            "dataset": getattr(cfg, "dataset_name", "unknown"),
            "n_subjects_loaded": len(data),
            "n_subjects_configured": cfg.n_subjects,
            "subject_ids": _subject_ids(data),
            "n_channels": cfg.n_channels,
            "n_samples": cfg.n_samples,
            "n_classes": cfg.n_classes,
            "sfreq": cfg.sfreq,
            "t_start": cfg.t_start,
            "t_end": cfg.t_end,
            "decoders": list(DECODERS),
        },
        "comparison_policy": {
            "t1": "full_channels_minus_r_star",
            "t2": "full_sampling_minus_fs_star",
            "unified": "Pi_full_minus_Pi_star",
        },
        "fold_bounds": {},
        "t1": {},
        "t2": {},
        "unified": {},
        "timing": {},
        "predictions": {} if cfg.store_predictions else {},
    }


def _ensure_subject_results(results: Dict, subj, store_predictions: bool = False) -> None:
    results.setdefault("timing", {})
    results["fold_bounds"].setdefault(subj, [])
    results["t1"].setdefault(subj, {})
    results["t2"].setdefault(subj, {})
    results["unified"].setdefault(subj, {})
    results["timing"].setdefault(subj, [])
    if store_predictions:
        results.setdefault("predictions", {})
        results["predictions"].setdefault(subj, {})
    for dec in DECODERS:
        results["t1"][subj].setdefault(dec, {})
        results["t1"][subj][dec].setdefault("r", [])
        results["t1"][subj][dec].setdefault("full", [])
        results["t2"][subj].setdefault(dec, {})
        results["t2"][subj][dec].setdefault("fs", [])
        results["t2"][subj][dec].setdefault("full", [])
        results["unified"][subj].setdefault(dec, {})
        results["unified"][subj][dec].setdefault("Pi_min", [])
        results["unified"][subj][dec].setdefault("Pi*", [])
        results["unified"][subj][dec].setdefault("Pi_full", [])
        if store_predictions:
            results["predictions"][subj].setdefault(dec, {})
            for key in (
                "full_reference", "t1_r_star", "t2_fs_star",
                "unified_Pi_min", "unified_Pistar", "unified_Pi_full",
            ):
                results["predictions"][subj][dec].setdefault(key, [])


def _fold_complete(results: Dict, subj, fold_idx: int,
                   store_predictions: bool = False) -> bool:
    """Return True when all configured decoder outputs exist for a fold."""
    if len(results["fold_bounds"].get(subj, [])) <= fold_idx:
        return False
    for dec in DECODERS:
        if len(results["t1"][subj][dec].get("r", [])) <= fold_idx:
            return False
        if len(results["t1"][subj][dec].get("full", [])) <= fold_idx:
            return False
        if len(results["t2"][subj][dec].get("fs", [])) <= fold_idx:
            return False
        if len(results["t2"][subj][dec].get("full", [])) <= fold_idx:
            return False
        for key in ("Pi_min", "Pi*", "Pi_full"):
            if len(results["unified"][subj][dec].get(key, [])) <= fold_idx:
                return False
        if store_predictions:
            preds = results.get("predictions", {}).get(subj, {}).get(dec, {})
            for key in (
                "full_reference", "t1_r_star", "t2_fs_star",
                "unified_Pi_min", "unified_Pistar", "unified_Pi_full",
            ):
                if len(preds.get(key, [])) <= fold_idx:
                    return False
    return True


def _store_fold_prediction(results: Dict, subj, dec: str, key: str,
                           fold_idx: int, record: dict[str, Any] | None
                           ) -> None:
    """Store held-out predictions for one fold/configuration."""
    if record is None:
        return
    preds = results.setdefault("predictions", {}).setdefault(
        subj, {}).setdefault(dec, {}).setdefault(key, [])
    item = {
        "fold": fold_idx,
        "y_true": np.asarray(record["y_true"], dtype=int),
        "y_pred": np.asarray(record["y_pred"], dtype=int),
    }
    if len(preds) == fold_idx:
        preds.append(item)
    elif len(preds) > fold_idx:
        preds[fold_idx] = item
    else:
        raise RuntimeError(
            f"Prediction checkpoint gap before subject {subj} "
            f"fold {fold_idx + 1} for {dec}:{key}")


def _store_fold_timing(results: Dict, subj, fold_idx: int,
                       fold_timing: Dict) -> None:
    results.setdefault("timing", {})
    results["timing"].setdefault(subj, [])
    timings = results["timing"][subj]
    if len(timings) == fold_idx:
        timings.append(fold_timing)
    elif len(timings) > fold_idx:
        timings[fold_idx] = fold_timing
    else:
        raise RuntimeError(
            f"Timing checkpoint gap before subject {subj} fold {fold_idx + 1}")


def run_leakage_free_validation(data: Dict, cfg: Config) -> Dict:
    """Run nested/fold-local validation for T1, T2, and unified saturation."""
    validation_t0 = time.perf_counter()
    cache = Path(cfg.results_dir) / "exp_nested_validation.pkl"
    current_subject_ids = _subject_ids(data)
    if cache.exists():
        with open(cache, "rb") as f:
            results = pickle.load(f)
        if cfg.store_predictions and not results.get("predictions"):
            raise RuntimeError(
                f"{cache} exists but does not contain fold-level predictions. "
                "Run with --clear-results or use a new --results-dir when "
                "enabling --store-predictions.")
        if results.get("complete"):
            meta = results.get("metadata", {})
            cached_n = meta.get("n_subjects_loaded")
            cached_subject_ids = meta.get("subject_ids")
            subject_mismatch = (
                cached_n != len(data)
                or (cached_subject_ids is not None
                    and cached_subject_ids != current_subject_ids)
            )
            if subject_mismatch:
                raise RuntimeError(
                    f"Completed nested validation at {cache} was generated "
                    f"for a different subject cohort. Cached n={cached_n}, "
                    f"current n={len(data)}, cached subjects="
                    f"{cached_subject_ids}, current subjects="
                    f"{current_subject_ids}. Use --clear-results or a new "
                    f"results directory before rerunning validation.")
            print(f"Loading completed nested validation from {cache}")
            return results
        print(f"Resuming nested validation checkpoint from {cache}")
        results.setdefault("complete", False)
        results.setdefault("checkpoint_version", 1)
        results.setdefault("metadata", {})
        if cfg.store_predictions:
            results.setdefault("predictions", {})
        results["metadata"].update({
            "dataset": getattr(cfg, "dataset_name", "unknown"),
            "n_subjects_loaded": len(data),
            "n_subjects_configured": cfg.n_subjects,
            "subject_ids": current_subject_ids,
            "n_channels": cfg.n_channels,
            "n_samples": cfg.n_samples,
            "n_classes": cfg.n_classes,
            "sfreq": cfg.sfreq,
            "t_start": cfg.t_start,
            "t_end": cfg.t_end,
            "decoders": list(DECODERS),
        })
    else:
        results = _new_results(data, cfg)

    print("=" * 65)
    print("LEAKAGE-FREE NESTED VALIDATION")
    print("=" * 65)
    print(f"Seed: {cfg.seed}")
    T_epoch = cfg.t_end - cfg.t_start

    for si, subj in enumerate(data):
        print(f"\n-- Subj {subj} ({si + 1}/{len(data)}) --")
        X, y = data[subj]["X"], data[subj]["y"]
        C = X.shape[1]
        full_channels = np.arange(C)
        skf = _folds_for(y, cfg)

        _ensure_subject_results(
            results, subj, store_predictions=cfg.store_predictions)
        subject_seed_id = _subject_seed_id(subj)

        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
            if _fold_complete(
                    results, subj, fold_idx,
                    store_predictions=cfg.store_predictions):
                print(f"  fold {fold_idx + 1}: checkpoint complete; skipping")
                continue

            fold_t0 = time.time()
            X_tr, X_te = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]

            sat = compute_spatial_saturation(
                X_tr, y_tr, sfreq=cfg.sfreq,
                n_perm=cfg.n_perm_spatial)
            temp = compute_temporal_saturation(
                X_tr, y_tr, cfg.sfreq,
                fmax_analysis=cfg.spectral_fmax,
                btask_fmin=cfg.btask_fmin,
                btask_fmax=cfg.btask_fmax,
                T_epoch=T_epoch)

            r_eff = int(sat["r_star_effective"])
            ranking = sat["channel_ranking"]
            fs_star = float(min(temp["fs_star"], cfg.sfreq))
            pi_min_ch = max(2, r_eff // 4)
            pi_min_fs = float(max(25., fs_star / 2.))
            compute_ratio = float(r_eff * fs_star / (C * cfg.sfreq) * 100.)

            fold_bounds = {
                "fold": fold_idx,
                "r_star": int(sat["r_star"]),
                "r_star_PA": int(sat["r_star_PA"]),
                "r_star_rel": int(sat["r_star_rel"]),
                "r_star_PR": int(sat["r_star_PR"]),
                "r_star_effective": r_eff,
                "B_task": float(temp["B_task"]),
                "fs_nyquist": float(temp["fs_nyquist"]),
                "fs_cov": float(temp["fs_cov"]),
                "fs_star": fs_star,
                "compute_ratio_pct": compute_ratio,
            }
            if len(results["fold_bounds"][subj]) == fold_idx:
                results["fold_bounds"][subj].append(fold_bounds)
            elif len(results["fold_bounds"][subj]) > fold_idx:
                results["fold_bounds"][subj][fold_idx] = fold_bounds
            else:
                raise RuntimeError(
                    f"Checkpoint gap before subject {subj} fold {fold_idx + 1}")
            print(f"  fold {fold_idx + 1}: r*_eff={r_eff}, "
                  f"fs*={fs_star:.1f}Hz, compute={compute_ratio:.1f}%")

            r_channels = ranking[:r_eff]
            unified_cfgs = {
                "Pi_min": (ranking[:pi_min_ch], pi_min_fs),
                "Pi*": (ranking[:r_eff], fs_star),
                "Pi_full": (full_channels, cfg.sfreq),
            }
            fold_timing = {"fold": fold_idx, "decoders": {}}

            for dec_idx, dec in enumerate(DECODERS):
                base_seed = (
                    cfg.seed + 10000 * subject_seed_id
                    + 100 * fold_idx + dec_idx)
                fold_timing["decoders"].setdefault(dec, {})

                # Shared full-input reference for T1 and T2.
                full_ref, sec, pred = _eval_timed(
                    dec, X_tr, y_tr, X_te, y_te, cfg, cfg.sweep_epochs,
                    base_seed + 5, channels=full_channels, fs=cfg.sfreq,
                    return_predictions=cfg.store_predictions)
                fold_timing["decoders"][dec]["full_reference"] = sec
                results["t1"][subj][dec]["full"].append(full_ref)
                results["t2"][subj][dec]["full"].append(full_ref)
                _store_fold_prediction(
                    results, subj, dec, "full_reference", fold_idx, pred)

                # T1: r* channels vs all available channels.
                acc, sec, pred = _eval_timed(
                    dec, X_tr, y_tr, X_te, y_te, cfg, cfg.sweep_epochs,
                    base_seed + 1, channels=r_channels, fs=cfg.sfreq,
                    return_predictions=cfg.store_predictions)
                fold_timing["decoders"][dec]["t1_r_star"] = sec
                results["t1"][subj][dec]["r"].append(acc)
                _store_fold_prediction(
                    results, subj, dec, "t1_r_star", fold_idx, pred)

                # T2: fs* vs all available temporal samples.
                acc, sec, pred = _eval_timed(
                    dec, X_tr, y_tr, X_te, y_te, cfg, cfg.sweep_epochs,
                    base_seed + 3, channels=full_channels, fs=fs_star,
                    return_predictions=cfg.store_predictions)
                fold_timing["decoders"][dec]["t2_fs_star"] = sec
                results["t2"][subj][dec]["fs"].append(acc)
                _store_fold_prediction(
                    results, subj, dec, "t2_fs_star", fold_idx, pred)

                # Unified: Pi_min, Pi*, Pi_full.
                seed_offsets = {"Pi_min": 10, "Pi*": 20, "Pi_full": 30}
                for cfg_name, (ch, fs) in unified_cfgs.items():
                    acc, sec, pred = _eval_timed(
                        dec, X_tr, y_tr, X_te, y_te, cfg, cfg.final_epochs,
                        base_seed + seed_offsets[cfg_name],
                        channels=ch, fs=fs,
                        return_predictions=cfg.store_predictions)
                    phase = f"unified_{cfg_name.replace('*', 'star')}"
                    fold_timing["decoders"][dec][phase] = sec
                    results["unified"][subj][dec][cfg_name].append(acc)
                    pred_key = f"unified_{cfg_name.replace('*', 'star')}"
                    _store_fold_prediction(
                        results, subj, dec, pred_key, fold_idx, pred)

            print(f"    done in {time.time() - fold_t0:.1f}s")
            _store_fold_timing(results, subj, fold_idx, fold_timing)
            _atomic_pickle_dump(results, cache)
            print(f"    checkpoint saved to {cache}")

    results["complete"] = True
    results.setdefault("runtime", {})
    results["runtime"]["validation_wall_minutes_last_segment"] = float(
        (time.perf_counter() - validation_t0) / 60.)
    _atomic_pickle_dump(results, cache)
    return results


def _subject_means(values: Dict, subj, dec: str, key: str) -> float | None:
    arr = np.array(values[subj][dec].get(key, []), dtype=float)
    return float(arr.mean()) if len(arr) else None


def run_leakage_free_statistics(res: Dict, cfg: Config) -> Dict:
    """Compute bound verdicts from leakage-free validation output."""
    print("=" * 65)
    print("LEAKAGE-FREE STATISTICAL ANALYSIS")
    print("=" * 65)

    out: Dict = {
        "seed": res["seed"],
        "metadata": res.get("metadata", {}),
        "comparison_policy": res.get("comparison_policy", {}),
    }
    bounds = [b for subj_bounds in res["fold_bounds"].values()
              for b in subj_bounds]
    r_effs = np.array([b["r_star_effective"] for b in bounds], dtype=float)
    fss = np.array([b["fs_star"] for b in bounds], dtype=float)
    ratios = np.array([b["compute_ratio_pct"] for b in bounds], dtype=float)
    print(f"r*_effective: {r_effs.mean():.1f}+/-{r_effs.std():.1f}")
    print(f"fs*:          {fss.mean():.1f}+/-{fss.std():.1f} Hz")
    print(f"compute:      {ratios.mean():.1f}+/-{ratios.std():.1f}%")
    out["bounds"] = {
        "r_star_effective": r_effs,
        "fs_star": fss,
        "compute_ratio_pct": ratios,
    }

    print("\n--- T1 Spatial ---")
    for dec in DECODERS:
        deltas = []
        for subj in res["t1"]:
            a_r = _subject_means(res["t1"], subj, dec, "r")
            a_full = _subject_means(res["t1"], subj, dec, "full")
            if a_full is None and "t2" in res and subj in res["t2"]:
                a_full = _subject_means(res["t2"], subj, dec, "full")
            if a_r is not None and a_full is not None:
                deltas.append(a_full - a_r)
        if len(deltas) >= 3:
            sv = _verdict(np.array(deltas), cfg.equivalence_delta)
            print(f'  {dec:10s}: Delta(full,r*)={sv["mean_delta"]:+.4f} '
                  f'n={sv["n"]} TOST={sv["p_tost"]:.4f} '
                  f'>> {sv["verdict"]}')
            out[f"spatial_full_vs_r_{dec}"] = {
                **sv, "deltas": np.array(deltas)}

    print("\n--- T2 Temporal ---")
    for dec in DECODERS:
        deltas = []
        for subj in res["t2"]:
            a_fs = _subject_means(res["t2"], subj, dec, "fs")
            a_full = _subject_means(res["t2"], subj, dec, "full")
            if a_fs is not None and a_full is not None:
                deltas.append(a_full - a_fs)
        if len(deltas) >= 3:
            sv = _verdict(np.array(deltas), cfg.equivalence_delta)
            print(f'  {dec:10s}: Delta(full,fs*)={sv["mean_delta"]:+.4f} '
                  f'n={sv["n"]} TOST={sv["p_tost"]:.4f} '
                  f'>> {sv["verdict"]}')
            out[f"temporal_full_vs_fs_{dec}"] = {
                **sv, "deltas": np.array(deltas)}

    print("\n--- Unified Saturation ---")
    for dec in DECODERS:
        opts, fulls, mins = [], [], []
        for subj in res["unified"]:
            a_opt = _subject_means(res["unified"], subj, dec, "Pi*")
            a_full = _subject_means(res["unified"], subj, dec, "Pi_full")
            a_min = _subject_means(res["unified"], subj, dec, "Pi_min")
            if a_opt is None or a_full is None or a_min is None:
                continue
            opts.append(a_opt)
            fulls.append(a_full)
            mins.append(a_min)
        opts = np.array(opts)
        fulls = np.array(fulls)
        mins = np.array(mins)
        diff = fulls - opts
        ret = opts / np.maximum(fulls, 1e-6) * 100.
        sv = _verdict(diff, cfg.equivalence_delta)
        print(f'  {dec:10s}: Pi_min={mins.mean():.3f} '
              f'Pi*={opts.mean():.3f} Pi_full={fulls.mean():.3f} '
              f'Ret={ret.mean():.1f}% >> {sv["verdict"]}')
        out[f"unified_{dec}"] = {
            "mins": mins, "opt": opts, "full": fulls,
            "retention": ret, **sv, "deltas": diff}

    with open(Path(cfg.results_dir) / "statistics_nested.pkl", "wb") as f:
        pickle.dump(out, f, protocol=4)
    return out
