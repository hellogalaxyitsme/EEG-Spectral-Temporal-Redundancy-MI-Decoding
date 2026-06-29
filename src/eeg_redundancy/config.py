"""Configuration for motor-imagery EEG redundancy analyses."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import List

import torch

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Supported decoder identifiers. The command-line runner can select any subset.
DECODERS: List[str] = ["csp", "riemann", "eegnet", "atcnet"]


@dataclass
class Config:
    # Dataset defaults: Cho2017.
    n_subjects:   int   = 52
    sfreq:        float = 250.0
    n_channels:   int   = 64
    n_classes:    int   = 2
    t_start:      float = 0.0
    t_end:        float = 3.0

    # Populated after reading the first subject.
    n_samples:    int   = 0

    # T1 spatial bound.
    spatial_channel_counts: List[int] = field(
        default_factory=lambda: [4, 8, 16, 24, 32, 48, 64])
    n_perm_spatial: int = 50    # 50 perms is sufficient for PA at p=0.05 (n_ch)

    # T2 temporal bound.
    temporal_rates: List[float] = field(
        default_factory=lambda: [20., 40., 60., 100., 150., 250.])
    btask_fmin:    float = 4.0
    btask_fmax:    float = 35.0
    spectral_fmax: float = 45.0

    # Training.
    seed:        int   = 42
    n_folds:      int   = 5
    batch_size:   int   = 128
    sweep_epochs: int   = 75
    final_epochs: int   = 120
    lr:           float = 1e-3
    weight_decay: float = 1e-4
    patience:     int   = 15
    use_amp:      bool  = True

    # Statistics.
    equivalence_delta: float = 0.03
    n_bootstrap:       int   = 5000
    store_predictions: bool  = False

    # Hardware.
    device: str = "auto"

    # Paths.
    cache_dir:   str = "./cho2017_cache"
    results_dir: str = "./cho2017_results_v3"

    def __post_init__(self) -> None:
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")  # TF32 ~10-20% faster
        if self.device != "cuda":
            self.use_amp = False
