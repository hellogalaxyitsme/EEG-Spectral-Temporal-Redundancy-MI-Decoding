"""Training loop + cross-validation engine.

`evaluate_cv` is the single entry point used by every experiment. It applies
the adaptive-fold rule automatically.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from .config import Config
from .models import CSPDecoder, FBCSPDecoder, RiemannianMDM, get_model


def set_global_seed(seed: int) -> None:
    """Set RNG seeds for single-seed reproducible validation runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _normalise(X_tr: np.ndarray, X_te: np.ndarray):
    """Per-channel z-score normalisation fitted on training split only."""
    mu  = X_tr.mean(axis=(0, 2), keepdims=True)
    std = X_tr.std(axis=(0, 2),  keepdims=True) + 1e-8
    return (X_tr - mu) / std, (X_te - mu) / std


def train_dl(model: nn.Module, X_tr: np.ndarray, y_tr: np.ndarray,
             X_val: np.ndarray, y_val: np.ndarray,
             n_epochs: int, cfg: Config, seed: Optional[int] = None,
             return_predictions: bool = False):
    """Train any DL model with AdamW + cosine LR + early stopping.

    GPU optimisations (v2):
    - AMP mixed-precision (fp16 forward/backward, fp32 params) — ~1.5-2× on Ampere
    - Non-blocking CUDA transfers
    - cudnn.benchmark set globally in Config.__post_init__
    """
    dev = torch.device(cfg.device)
    if seed is not None:
        set_global_seed(seed)
    model.to(dev)
    X_tr, X_val = _normalise(X_tr, X_val)

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    dl = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
        batch_size=cfg.batch_size, shuffle=True, num_workers=0,
        pin_memory=(cfg.device == "cuda"), drop_last=False,
        generator=generator)
    opt   = torch.optim.AdamW(model.parameters(),
                              lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    crit  = nn.CrossEntropyLoss()
    Xv_t  = torch.FloatTensor(X_val).to(dev, non_blocking=True)
    yv_t  = torch.LongTensor(y_val).to(dev, non_blocking=True)

    # AMP scaler (no-op when use_amp=False / CPU)
    use_amp = cfg.use_amp and cfg.device == "cuda"
    scaler  = torch.amp.GradScaler(enabled=use_amp)

    best_acc, patience_cnt, best_state = 0., 0, None
    for _ in range(n_epochs):
        model.train()
        for xb, yb in dl:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=cfg.device, enabled=use_amp):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
        sched.step()
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=cfg.device,
                                                  enabled=use_amp):
            acc = (model(Xv_t).argmax(1) == yv_t).float().mean().item()
        if acc > best_acc:
            best_acc, patience_cnt = acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    preds_np = None
    if return_predictions:
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=cfg.device,
                                                  enabled=use_amp):
            preds_np = model(Xv_t).argmax(1).detach().cpu().numpy()
        best_acc = float(accuracy_score(y_val, preds_np))
    # Free GPU memory between evaluations to prevent fragmentation
    del dl, opt, sched, crit, Xv_t, yv_t, scaler
    if cfg.device == "cuda":
        torch.cuda.empty_cache()
    if return_predictions:
        return best_acc, preds_np
    return best_acc


def evaluate_train_test(X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        decoder: str, cfg: Config,
                        n_epochs: int,
                        channel_indices: Optional[np.ndarray] = None,
                        resample_rate: Optional[float] = None,
                        seed: Optional[int] = None,
                        return_predictions: bool = False):
    """Evaluate one explicit train/test split without inner CV."""
    if seed is not None:
        set_global_seed(seed)

    X_tr = X_train[:, channel_indices, :] if channel_indices is not None else X_train
    X_te = X_test[:, channel_indices, :] if channel_indices is not None else X_test

    if resample_rate is not None and resample_rate != cfg.sfreq:
        ratio = resample_rate / cfg.sfreq
        new_T = max(4, int(X_tr.shape[2] * ratio))
        X_tr = _resample_X(X_tr, new_T)
        X_te = _resample_X(X_te, new_T)
        sfreq_use = resample_rate
    else:
        sfreq_use = cfg.sfreq

    n_ch, n_T = X_tr.shape[1], X_tr.shape[2]
    if decoder == "csp":
        fmax_u = min(30., sfreq_use / 2. - 1.)
        fmin_u = min(8., max(2., fmax_u - 22.))
        csp = CSPDecoder(n_components=min(3, max(1, n_ch // 2)),
                         fmin=fmin_u, fmax=fmax_u, sfreq=sfreq_use)
        csp.fit(X_tr, y_train)
        if csp._failed:
            if return_predictions:
                y_pred = np.full_like(y_test, fill_value=np.unique(y_train)[0])
                return float(accuracy_score(y_test, y_pred)), y_pred
            return 1. / cfg.n_classes
        y_pred = csp.predict(X_te)
        acc = float(accuracy_score(y_test, y_pred))
        if return_predictions:
            return acc, y_pred
        return acc
    if decoder == "fbcsp":
        fbcsp = FBCSPDecoder(
            n_components=min(2, max(1, n_ch // 2)), sfreq=sfreq_use)
        fbcsp.fit(X_tr, y_train)
        if fbcsp._failed:
            if return_predictions:
                y_pred = np.full_like(y_test, fill_value=np.unique(y_train)[0])
                return float(accuracy_score(y_test, y_pred)), y_pred
            return 1. / cfg.n_classes
        y_pred = fbcsp.predict(X_te)
        acc = float(accuracy_score(y_test, y_pred))
        if return_predictions:
            return acc, y_pred
        return acc
    if decoder == "riemann":
        fmax_u = min(30., sfreq_use / 2. - 1.)
        fmin_u = min(8., max(2., fmax_u - 22.))
        mdm = RiemannianMDM(fmin=fmin_u, fmax=fmax_u, sfreq=sfreq_use)
        mdm.fit(X_tr, y_train)
        if mdm._failed:
            if return_predictions:
                y_pred = np.full_like(y_test, fill_value=np.unique(y_train)[0])
                return float(accuracy_score(y_test, y_pred)), y_pred
            return 1. / cfg.n_classes
        y_pred = mdm.predict(X_te)
        acc = float(accuracy_score(y_test, y_pred))
        if return_predictions:
            return acc, y_pred
        return acc

    model = get_model(decoder, n_ch, n_T, cfg.n_classes, sfreq_use)
    return train_dl(model, X_tr, y_train, X_te, y_test,
                    n_epochs, cfg, seed=seed,
                    return_predictions=return_predictions)


def _resample_X(X: np.ndarray, new_T: int) -> np.ndarray:
    """Resample X (N, C, T) → (N, C, new_T) using scipy (FFT-based)."""
    return signal.resample(X, new_T, axis=-1).astype(np.float32)


def evaluate_cv(X: np.ndarray, y: np.ndarray,
                decoder: str, cfg: Config,
                n_epochs: int,
                channel_indices: Optional[np.ndarray] = None,
                resample_rate: Optional[float] = None) -> np.ndarray:
    """Stratified K-fold CV for any decoder (csp/eegnet/atcnet/tsception).

    Number of folds is clipped to ``min(cfg.n_folds, smallest_class_count)``.
    """
    # ── channel selection ───────────────────────────────────────────────────
    X_use = X[:, channel_indices, :] if channel_indices is not None else X

    # ── temporal resampling ─────────────────────────────────────────────────
    if resample_rate is not None and resample_rate != cfg.sfreq:
        ratio = resample_rate / cfg.sfreq
        new_T = max(4, int(X_use.shape[2] * ratio))
        X_use = _resample_X(X_use, new_T)
        sfreq_use = resample_rate
    else:
        sfreq_use = cfg.sfreq

    n_ch, n_T = X_use.shape[1], X_use.shape[2]
    _, cc      = np.unique(y, return_counts=True)
    n_folds    = max(2, min(cfg.n_folds, int(cc.min())))   # FIX 2
    skf        = StratifiedKFold(n_splits=n_folds, shuffle=True,
                                 random_state=42)
    accs       = []

    for tr_idx, te_idx in skf.split(X_use, y):
        X_tr, X_te = X_use[tr_idx], X_use[te_idx]
        y_tr, y_te = y[tr_idx],     y[te_idx]

        if decoder == "csp":
            fmax_u = min(30., sfreq_use / 2. - 1.)
            fmin_u = min(8.,  max(2., fmax_u - 22.))
            csp = CSPDecoder(n_components=min(3, max(1, n_ch // 2)),
                             fmin=fmin_u, fmax=fmax_u, sfreq=sfreq_use)
            csp.fit(X_tr, y_tr)
            if csp._failed:
                accs.append(1. / cfg.n_classes)
                continue
            accs.append(accuracy_score(y_te, csp.predict(X_te)))
        elif decoder == "fbcsp":
            fbcsp = FBCSPDecoder(
                n_components=min(2, max(1, n_ch // 2)), sfreq=sfreq_use)
            fbcsp.fit(X_tr, y_tr)
            if fbcsp._failed:
                accs.append(1. / cfg.n_classes)
                continue
            accs.append(accuracy_score(y_te, fbcsp.predict(X_te)))
        elif decoder == "riemann":
            fmax_u = min(30., sfreq_use / 2. - 1.)
            fmin_u = min(8.,  max(2., fmax_u - 22.))
            mdm = RiemannianMDM(fmin=fmin_u, fmax=fmax_u, sfreq=sfreq_use)
            mdm.fit(X_tr, y_tr)
            if mdm._failed:
                accs.append(1. / cfg.n_classes)
                continue
            accs.append(accuracy_score(y_te, mdm.predict(X_te)))
        else:
            model = get_model(decoder, n_ch, n_T, cfg.n_classes, sfreq_use)
            accs.append(train_dl(model, X_tr, y_tr, X_te, y_te,
                                 n_epochs, cfg))

    return np.array(accs)
