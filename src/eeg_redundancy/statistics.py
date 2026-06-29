"""Statistical utilities for equivalence and non-inferiority analyses."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats


def _tost(deltas: np.ndarray, delta: float = 0.03) -> float:
    """Return the maximum p-value from two one-sided equivalence tests."""
    n = len(deltas)
    mu = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / np.sqrt(n))
    if se < 1e-12:
        return 0.0 if abs(mu) < delta else 1.0
    t_upper = (mu - delta) / se
    t_lower = (mu + delta) / se
    return max(stats.t.cdf(t_upper, df=n - 1),
               1.0 - stats.t.cdf(t_lower, df=n - 1))


def _bootstrap_ci(deltas: np.ndarray, n_boot: int = 5000,
                  ci: float = 0.95) -> Tuple[float, float]:
    """Bootstrap confidence interval for the mean paired delta."""
    rng = np.random.RandomState(0)
    means = np.array([
        rng.choice(deltas, len(deltas), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = (1.0 - ci) / 2.0
    return tuple(np.percentile(means, [100 * alpha, 100 * (1 - alpha)]))


def _verdict(deltas: np.ndarray, delta: float = 0.03,
             alpha: float = 0.05) -> Dict:
    """Summarize paired full-minus-reduced deltas under TOST.

    A positive delta means the full-input condition performed better. A
    negative delta means the reduced-input condition performed better.
    """
    deltas = np.asarray(deltas, dtype=float)
    mu = float(np.mean(deltas))
    p_tost = _tost(deltas, delta)
    t_value, p_two_sided = stats.ttest_1samp(deltas, 0.0)
    p_full_superior = p_two_sided / 2.0 if t_value > 0 else 1.0
    ci = _bootstrap_ci(deltas)
    cohens_d = mu / (np.std(deltas, ddof=1) + 1e-12)

    if p_tost < alpha:
        verdict = "CORROBORATED"
    elif mu > delta and p_full_superior < alpha:
        verdict = "FALSIFIED"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "verdict": verdict,
        "mean_delta": mu,
        "std_delta": float(np.std(deltas, ddof=1)),
        "p_tost": float(p_tost),
        "p_std": float(p_two_sided),
        "cohens_d": float(cohens_d),
        "ci_95": ci,
        "n": int(len(deltas)),
    }
