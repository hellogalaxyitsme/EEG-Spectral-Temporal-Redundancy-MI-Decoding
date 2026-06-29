"""Spectral-covariance operating-point estimators for motor-imagery EEG."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal, stats


# -----------------------------------------------------------------------------
# Shared helper
# -----------------------------------------------------------------------------
def _bandpass(X: np.ndarray, flo: float, fhi: float,
              sfreq: float) -> np.ndarray:
    """Butterworth bandpass that gracefully degrades for short epochs."""
    nyq = sfreq / 2.
    lo, hi = flo / nyq, min(fhi / nyq, 0.99)
    if lo >= hi:
        return X.astype(np.float64)
    n = X.shape[-1]; order = 4
    while order >= 1 and 6 * order >= n:
        order -= 1
    if order == 0:
        return X.astype(np.float64)
    b, a = signal.butter(order, [lo, hi], btype="band")
    return signal.filtfilt(b, a, X.astype(np.float64), axis=-1)


# =============================================================================
# T1 spatial bound — Spatial Saturation
# =============================================================================
def _class_cond_covs(Xf: np.ndarray, y: np.ndarray) -> Dict:
    _, n_ch, n_samp = Xf.shape
    covs: Dict = {}
    for c in np.unique(y):
        Xc = Xf[y == c]
        cc = [(xi - xi.mean(1, keepdims=True)) @
              (xi - xi.mean(1, keepdims=True)).T / n_samp
              for xi in Xc if np.isfinite(xi).all()]
        covs[c] = np.mean(cc, 0) if cc else np.eye(n_ch)
    return covs


def _discriminative_spectrum(class_covs: Dict, priors: np.ndarray,
                             classes: np.ndarray, cov_mix: np.ndarray,
                             n_ch: int, reg: float):
    C_reg = cov_mix + reg * np.eye(n_ch)
    ev, evc = np.linalg.eigh(C_reg)
    W = evc * (1. / np.sqrt(np.maximum(ev, 1e-12)))         # whitening cols
    mass = np.zeros(n_ch)
    for j in range(n_ch):
        wj = W[:, j]
        mass[j] = -0.5 * sum(
            priors[i] * np.log2(max(wj @ class_covs[c] @ wj, 1e-12))
            for i, c in enumerate(classes))
    return mass, W


def compute_spatial_saturation(X: np.ndarray, y: np.ndarray,
                                fmin: float = 8., fmax: float = 30.,
                                sfreq: float = 250., n_perm: int = 200,
                                alpha: float = 0.05) -> Dict:
    """Estimate the T1 spatial operating point.

    The returned dictionary contains parallel-analysis, cumulative-mass, and
    participation-ratio channel-count estimates.
    """
    Xf   = _bandpass(X, fmin, fmax, sfreq)
    _, n_ch, _ = Xf.shape
    classes    = np.unique(y)
    priors     = np.array([np.mean(y == c) for c in classes])

    class_covs = _class_cond_covs(Xf, y)
    cov_mix    = sum(priors[i] * class_covs[c]
                     for i, c in enumerate(classes))
    reg        = 1e-4 * np.trace(cov_mix) / n_ch

    mass, W_white = _discriminative_spectrum(
        class_covs, priors, classes, cov_mix, n_ch, reg)
    sort_idx = np.argsort(mass)[::-1]
    mass_sorted = mass[sort_idx]

    # Parallel-analysis null distribution
    rng         = np.random.RandomState(42)
    null_sorted = np.zeros((n_perm, n_ch))
    for p in range(n_perm):
        yp = rng.permutation(y)
        cc = _class_cond_covs(Xf, yp)
        cm = sum(priors[i] * cc[c] for i, c in enumerate(classes))
        mass_p, _ = _discriminative_spectrum(cc, priors, classes, cm, n_ch, reg)
        null_sorted[p] = np.sort(mass_p)[::-1]

    pa_thresh = np.percentile(null_sorted, 100 * (1 - alpha), axis=0)
    r_PA = int(np.sum(mass_sorted > pa_thresh))

    # 95% cumulative discriminative-mass criterion.
    cum = np.cumsum(mass_sorted)
    tot = cum[-1]
    r_rel = (int(np.argmax(cum / tot >= 0.95)) + 1) if tot > 1e-10 else n_ch

    r_star = max(max(r_PA, len(classes) - 1), 1)
    r_star = min(r_star, n_ch)

    # Channel ranking: contribution to the top discriminative directions.
    W_disc  = W_white[:, sort_idx[:r_star]]
    ch_rank = np.argsort(np.sum(W_disc ** 2, 1))[::-1]

    # Participation ratio: a compact effective dimensionality estimate.
    # PR = (Σ λ_i)² / Σ λ_i²  — counts how many directions carry "most" of
    # the discriminative mass without a binary cutoff.
    mass_pos = mass_sorted[mass_sorted > 0]
    r_pr = (int(np.round(mass_pos.sum() ** 2 / (mass_pos ** 2).sum()))
                 if len(mass_pos) > 0 and (mass_pos ** 2).sum() > 1e-20
                 else n_ch)
    r_pr      = max(min(r_pr, n_ch), len(classes) - 1)

    # ── Class-aware two-tier bound ─────────────────────────────────────────
    # K>=4 (multi-class): use r*_rel (95% cumulative mass) — conservative but
    #   safe for DL models with spatial convolutions.
    # K=2 (binary): use r*_PR (participation ratio).
    # Floor: at least K-1 directions (minimum for class separation).
    K = len(classes)
    if K >= 4:
        r_star_effective = r_rel
    else:
        r_star_effective = r_pr
    r_star_effective = max(r_star_effective, K - 1)

    # Channel ranking uses r*_effective for selectivity
    W_disc  = W_white[:, sort_idx[:max(r_star_effective, 1)]]
    ch_rank = np.argsort(np.sum(W_disc ** 2, 1))[::-1]

    return dict(r_star=r_star, r_star_PA=r_PA, r_star_rel=r_rel,
                r_star_PR=r_pr, r_star_effective=r_star_effective,
                discriminative_mass=mass_sorted, pa_threshold=pa_thresh,
                channel_ranking=ch_rank)


# =============================================================================
# T2 temporal bound — Temporal Saturation
# =============================================================================
def compute_temporal_saturation(X: np.ndarray, y: np.ndarray,
                                 sfreq: float,
                                 fmax_analysis: float = 45.,
                                 btask_fmin: float = 4.,
                                 btask_fmax: float = 35.,
                                 T_epoch: float = 2.) -> Dict:
    """Estimate the T2 temporal operating point.

    f_s* = 2 × (B_task + 2/T_epoch)  — Nyquist + spectral-leakage correction.
    """
    n_trials, n_ch, n_samp = X.shape
    nperseg  = min(256, n_samp)
    noverlap = nperseg // 2
    classes  = np.unique(y)

    trial_psds = []
    for xi in X:
        f, p = signal.welch(xi, fs=sfreq, nperseg=nperseg,
                            noverlap=noverlap, axis=-1)
        trial_psds.append(p.mean(0))
    trial_psds = np.array(trial_psds)                       # (N, n_freqs)

    freq_mask = f <= fmax_analysis
    freqs_r   = f[freq_mask]
    psds_r    = trial_psds[:, freq_mask]

    # Noise floor estimate from 35–45 Hz
    noise_mask = (freqs_r >= 35.) & (freqs_r <= 45.)
    noise_var  = float(np.median(psds_r[:, noise_mask])
                       if noise_mask.sum() >= 3
                       else np.percentile(psds_r, 5))
    noise_var  = max(noise_var, 1e-15)

    # Class-mean PSDs → discriminative spectrum D(f)
    cls_psds = np.array([psds_r[y == c].mean(0) for c in classes])
    mean_psd = cls_psds.mean(0)
    D_tilde  = cls_psds.var(0) / np.maximum((mean_psd + noise_var) ** 2,
                                             1e-30)
    df       = float(freqs_r[1] - freqs_r[0]) if len(freqs_r) > 1 else 1.

    # Primary B_task: 99th-percentile cumulative energy in the task band.
    mi_mask = (freqs_r >= btask_fmin) & (freqs_r <= btask_fmax)
    D_mi    = D_tilde.copy()
    D_mi[~mi_mask] = 0.
    total = np.sum(D_mi) * df
    if total > 1e-12:
        cum_D = np.cumsum(D_mi) * df / total
        B_task_energy = float(freqs_r[min(np.searchsorted(cum_D, 0.99),
                                          len(freqs_r) - 1)])
    else:
        B_task_energy = btask_fmin

    # Secondary: Bonferroni-corrected per-frequency F-test
    n_bins  = max(1, mi_mask.sum())
    alpha_b = 0.05 / n_bins
    f_stats = np.zeros(len(freqs_r))
    p_vals  = np.ones(len(freqs_r))
    for fi in range(len(freqs_r)):
        groups = [psds_r[y == c, fi] for c in classes]
        if all(len(g) > 1 for g in groups):
            try:
                fv, pv      = stats.f_oneway(*groups)
                f_stats[fi] = fv if np.isfinite(fv) else 0.
                p_vals[fi]  = pv if np.isfinite(pv) else 1.
            except Exception:
                pass
    sig_mi  = (p_vals < alpha_b) & mi_mask
    B_ftest = (float(freqs_r[np.where(sig_mi)[0][-1]])
               if sig_mi.any() else 0.)

    B_task      = float(np.clip(max(B_task_energy, B_ftest),
                                btask_fmin, btask_fmax))
    B_effective = B_task + 2. / T_epoch
    fs_nyquist  = 2. * B_effective

    # Covariance-precision bound: covariance-based decoders (CSP, Riemann)
    # need O(C) samples per epoch for reliable C×C covariance estimation.
    # Class-conditional covariance in CSP uses N_c × T time points for
    # a C×C matrix. Reliable estimation requires ~7C/T_epoch Hz to keep
    # the effective sample-to-dimension ratio above ~10.
    cov_factor  = 7.0
    fs_cov      = cov_factor * n_ch / T_epoch

    fs_star = min(max(fs_nyquist, fs_cov), sfreq)

    return dict(freqs=freqs_r,
                D_tilde=D_tilde / max(D_tilde.max(), 1e-12),
                B_task=B_task, B_task_ftest=B_ftest,
                B_effective=B_effective,
                fs_nyquist=fs_nyquist, fs_cov=fs_cov,
                fs_star=fs_star)
