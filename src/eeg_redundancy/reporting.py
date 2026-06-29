"""Markdown reporting for leakage-free nested validation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np

from .config import Config


def _fmt_float(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _fmt_signed(value: float, digits: int = 4) -> str:
    return f"{float(value):+.{digits}f}"


def _summary(values: Iterable[float]) -> tuple[float, float, float, float, float]:
    arr = np.asarray(list(values), dtype=float)
    return (
        float(arr.mean()),
        float(arr.std()),
        float(np.median(arr)),
        float(arr.min()),
        float(arr.max()),
    )


def _metric(stats: Dict, key: str) -> Dict | None:
    value = stats.get(key)
    return value if isinstance(value, dict) else None


def _timing_summary(res: Dict) -> list[tuple[str, str, float]]:
    timing = res.get("timing", {})
    if not isinstance(timing, dict):
        return []
    buckets: dict[tuple[str, str], list[float]] = {}
    for subj_folds in timing.values():
        if not isinstance(subj_folds, list):
            continue
        for fold in subj_folds:
            if not isinstance(fold, dict):
                continue
            for dec, phases in fold.get("decoders", {}).items():
                if not isinstance(phases, dict):
                    continue
                for phase, sec in phases.items():
                    buckets.setdefault((str(dec), str(phase)), []).append(
                        float(sec))
    return [
        (dec, phase, float(np.mean(values)))
        for (dec, phase), values in sorted(buckets.items())
        if values
    ]


def write_nested_results_report(res: Dict, stats: Dict, cfg: Config) -> Path:
    """Write RESULTS.md for the leakage-free validation pipeline."""
    out_path = Path(cfg.results_dir) / "RESULTS.md"
    meta = res.get("metadata", {})
    dataset = meta.get("dataset", getattr(cfg, "dataset_name", "unknown"))
    decoders = meta.get("decoders") or list({
        key.rsplit("_", 1)[-1] for key in stats if key.startswith("unified_")
    })
    decoders = list(decoders)

    bounds = [b for subj_bounds in res["fold_bounds"].values()
              for b in subj_bounds]
    r_mean, r_std, r_med, r_min, r_max = _summary(
        b["r_star_effective"] for b in bounds)
    fs_mean, fs_std, fs_med, fs_min, fs_max = _summary(
        b["fs_star"] for b in bounds)
    cr_mean, cr_std, cr_med, cr_min, cr_max = _summary(
        b["compute_ratio_pct"] for b in bounds)

    lines: list[str] = [
        f"# {dataset} Nested Validation Results",
        "",
        f"**Dataset:** `{dataset}`",
        f"**Subjects loaded:** {meta.get('n_subjects_loaded', len(res['fold_bounds']))}",
        f"**Configured subjects:** {meta.get('n_subjects_configured', cfg.n_subjects)}",
        f"**Input:** {meta.get('n_channels', cfg.n_channels)} channels, "
        f"{meta.get('sfreq', cfg.sfreq):.0f} Hz, "
        f"{meta.get('t_end', cfg.t_end) - meta.get('t_start', cfg.t_start):.1f} s epochs",
        f"**Classes:** {meta.get('n_classes', cfg.n_classes)}",
        f"**Decoders:** {', '.join(decoders)}",
        f"**Seed:** {res.get('seed', cfg.seed)}",
        f"**Outer folds:** {sum(len(v) for v in res['fold_bounds'].values())}",
        f"**Equivalence margin:** +/-{cfg.equivalence_delta:.2f} accuracy",
        "",
        "## Estimated Operating Points",
        "",
        "| Quantity | Mean | Std | Median | Min | Max |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `r*_effective` | {_fmt_float(r_mean, 2)} ch | "
        f"{_fmt_float(r_std, 2)} | {_fmt_float(r_med, 2)} | "
        f"{_fmt_float(r_min, 0)} | {_fmt_float(r_max, 0)} |",
        f"| `fs*` | {_fmt_float(fs_mean, 2)} Hz | "
        f"{_fmt_float(fs_std, 2)} | {_fmt_float(fs_med, 2)} | "
        f"{_fmt_float(fs_min, 2)} | {_fmt_float(fs_max, 2)} |",
        f"| Input compute ratio | {_fmt_float(cr_mean, 2)}% | "
        f"{_fmt_float(cr_std, 2)} | {_fmt_float(cr_med, 2)} | "
        f"{_fmt_float(cr_min, 2)} | {_fmt_float(cr_max, 2)} |",
        "",
        "## T1 Spatial Saturation",
        "",
        "Comparison: full-channel input versus the bound-derived `r*` "
        "channel configuration. Delta is `full - r*`.",
        "",
        "| Decoder | Verdict | n | Delta | Std | TOST p | Cohen's d | 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for dec in decoders:
        sv = _metric(stats, f"spatial_full_vs_r_{dec}")
        if not sv:
            continue
        ci = sv["ci_95"]
        lines.append(
            f"| {dec} | {sv['verdict']} | {sv['n']} | "
            f"{_fmt_signed(sv['mean_delta'])} | "
            f"{_fmt_float(sv['std_delta'], 4)} | "
            f"{sv['p_tost']:.4g} | {_fmt_signed(sv['cohens_d'], 2)} | "
            f"[{_fmt_signed(ci[0])}, {_fmt_signed(ci[1])}] |")

    lines.extend([
        "",
        "## T2 Temporal Saturation",
        "",
        "Comparison: full available sampling rate versus the estimated `fs*`.",
        "",
        "| Decoder | Verdict | n | Delta | Std | TOST p | Cohen's d | 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for dec in decoders:
        sv = _metric(stats, f"temporal_full_vs_fs_{dec}")
        if not sv:
            continue
        ci = sv["ci_95"]
        lines.append(
            f"| {dec} | {sv['verdict']} | {sv['n']} | "
            f"{_fmt_signed(sv['mean_delta'])} | "
            f"{_fmt_float(sv['std_delta'], 4)} | "
            f"{sv['p_tost']:.4g} | {_fmt_signed(sv['cohens_d'], 2)} | "
            f"[{_fmt_signed(ci[0])}, {_fmt_signed(ci[1])}] |")

    lines.extend([
        "",
        "## T3 Unified Saturation",
        "",
        "Comparison: full input versus the joint reduced configuration "
        "`Pi*`. Delta is `Pi_full - Pi*`.",
        "",
        "| Decoder | Verdict | Pi_min | Pi* | Pi_full | Retention | Delta | TOST p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for dec in decoders:
        sv = _metric(stats, f"unified_{dec}")
        if not sv:
            continue
        lines.append(
            f"| {dec} | {sv['verdict']} | "
            f"{np.mean(sv['mins']):.3f} | {np.mean(sv['opt']):.3f} | "
            f"{np.mean(sv['full']):.3f} | {np.mean(sv['retention']):.1f}% | "
            f"{_fmt_signed(sv['mean_delta'])} | {sv['p_tost']:.4g} |")

    timing_rows = _timing_summary(res)
    if timing_rows:
        lines.extend([
            "",
            "## Runtime Instrumentation",
            "",
            "Mean wall time per subject-fold evaluation call. These values are "
            "recorded in `exp_nested_validation.pkl` under `timing`.",
            "",
            "| Decoder | Phase | Mean seconds |",
            "|---|---:|---:|",
        ])
        for dec, phase, seconds in timing_rows:
            lines.append(f"| {dec} | {phase} | {seconds:.2f} |")

    lines.extend([
        "",
        "## Summary",
        "",
        "This report was generated from the leakage-free nested artifact "
        "`exp_nested_validation.pkl` and `statistics_nested.pkl`. The bound "
        "quantities are estimated inside each training fold before held-out "
        "fold evaluation.",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out_path
