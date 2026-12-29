"""Built-in 18-class Dynamic Visuo-Tactile Spiking Benchmark (DVTS-Bench) supporting 5 shift regimes."""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .touch_and_go import TOUCH_AND_GO_CLASSES


def _orthogonal_perturbation(rng: np.random.RandomState, dim: int, strength: float) -> np.ndarray:
    A = rng.normal(0.0, strength, size=(dim, dim))
    skew = 0.5 * (A - A.T)
    I = np.eye(dim)
    return np.linalg.solve(I + 0.5 * skew, I - 0.5 * skew).astype(np.float32)


def _sample_clips(
    rng: np.random.RandomState,
    vis_protos: np.ndarray,
    tac_protos: np.ndarray,
    vis_temp_modes: np.ndarray,
    tac_temp_modes: np.ndarray,
    labels: np.ndarray,
    num_steps: int,
    vis_noise: float,
    tac_noise: float,
    async_shift: int = 0,
    vis_degrade_prob: float = 0.0,
    tac_degrade_prob: float = 0.0,
    vis_rot: np.ndarray = None,
    tac_rot: np.ndarray = None,
    vis_bias: np.ndarray = None,
    tac_bias: np.ndarray = None,
):
    N, D_v, D_t = len(labels), vis_protos.shape[1], tac_protos.shape[1]
    t_grid = np.linspace(0.0, 1.0, num_steps)
    v_env = 0.85 + 0.20 * np.sin(np.pi * t_grid)
    t_env = np.clip(0.35 + 0.85 * np.sin(0.85 * np.pi * t_grid), 0.25, 1.15)

    vis_seq = np.zeros((N, num_steps, D_v), dtype=np.float32)
    tac_seq = np.zeros((N, num_steps, D_t), dtype=np.float32)

    for i in range(N):
        c = int(labels[i])
        inst_v = vis_protos[c] + rng.normal(0.0, 0.42, size=D_v)
        inst_t = tac_protos[c] + rng.normal(0.0, 0.44, size=D_t)

        tv = v_env[:, None] * inst_v[None, :] + 0.30 * vis_temp_modes[c]
        tt = t_env[:, None] * inst_t[None, :] + 0.42 * tac_temp_modes[c]

        if vis_rot is not None:
            tv = tv @ vis_rot
        if tac_rot is not None:
            tt = tt @ tac_rot
        if vis_bias is not None:
            tv = tv + vis_bias[None, :]
        if tac_bias is not None:
            tt = tt + tac_bias[None, :]

        if async_shift != 0:
            sh = async_shift + int(rng.randint(-1, 2))
            if sh > 0:
                tt = np.concatenate([np.repeat(tt[:1], sh, axis=0), tt[:-sh]], axis=0)
            elif sh < 0:
                k = -sh
                tt = np.concatenate([tt[k:], np.repeat(tt[-1:], k, axis=0)], axis=0)

        if vis_degrade_prob > 0.0 and rng.rand() < vis_degrade_prob:
            tv = rng.uniform(0.20, 0.42) * tv + rng.normal(0.0, vis_noise * 2.5, size=tv.shape)
        else:
            tv = tv + rng.normal(0.0, vis_noise, size=tv.shape)

        if tac_degrade_prob > 0.0 and rng.rand() < tac_degrade_prob:
            tt = rng.uniform(0.28, 0.55) * tt + rng.normal(0.0, tac_noise * 2.2, size=tt.shape)
        else:
            tt = tt + rng.normal(0.0, tac_noise, size=tt.shape)

        vis_seq[i] = tv.astype(np.float32)
        tac_seq[i] = tt.astype(np.float32)

    return torch.from_numpy(vis_seq), torch.from_numpy(tac_seq)


def generate_dvts_benchmark(
    regime: str = "dynamic_shift",
    seed: int = 42,
    num_classes: int = 18,
    num_steps: int = 6,
    feat_dim: int = 128,
    n_train: int = 1800,
    n_val: int = 360,
    n_adapt: int = 540,
    n_holdout: int = 540,
) -> Dict:
    """Generate an 18-class dynamic visuo-tactile benchmark aligned with Touch-and-Go."""
    rng = np.random.RandomState(seed)

    vis_protos = rng.normal(0.0, 1.0, size=(num_classes, feat_dim)).astype(np.float32)
    tac_protos = rng.normal(0.0, 1.0, size=(num_classes, feat_dim)).astype(np.float32)

    # Cross-modal complementarity + realistic false-consensus traps on shared visual-tactile pairs
    for a, b in [(0, 14), (1, 2), (3, 11), (7, 8), (12, 17)]:
        if a < num_classes and b < num_classes:
            vis_protos[b] = 0.65 * vis_protos[a] + 0.35 * vis_protos[b] + rng.normal(0.0, 0.35, size=feat_dim)
    for a, b in [(0, 5), (2, 6), (13, 16)]:
        if a < num_classes and b < num_classes:
            tac_protos[b] = 0.60 * tac_protos[a] + 0.40 * tac_protos[b] + rng.normal(0.0, 0.38, size=feat_dim)

    vis_protos = vis_protos / (np.linalg.norm(vis_protos, axis=1, keepdims=True) + 1e-6) * 2.35
    tac_protos = tac_protos / (np.linalg.norm(tac_protos, axis=1, keepdims=True) + 1e-6) * 2.45

    vis_temp_modes = rng.normal(0.0, 0.35, size=(num_classes, num_steps, feat_dim)).astype(np.float32)
    tac_temp_modes = rng.normal(0.0, 0.45, size=(num_classes, num_steps, feat_dim)).astype(np.float32)

    raw_p = np.exp(-np.linspace(0.0, 1.45, num_classes))
    class_probs = raw_p / raw_p.sum()

    def sample_labels(n_s: int) -> np.ndarray:
        base = np.repeat(np.arange(num_classes), 3)
        rem = rng.choice(num_classes, size=max(n_s - len(base), 0), p=class_probs)
        out = np.concatenate([base, rem])[:n_s]
        rng.shuffle(out)
        return out.astype(np.int64)

    y_train, y_val = sample_labels(n_train), sample_labels(n_val)
    y_adapt, y_hold = sample_labels(n_adapt), sample_labels(n_holdout)

    vis_tr, tac_tr = _sample_clips(rng, vis_protos, tac_protos, vis_temp_modes, tac_temp_modes, y_train, num_steps, 0.54, 0.56)
    vis_va, tac_va = _sample_clips(rng, vis_protos, tac_protos, vis_temp_modes, tac_temp_modes, y_val, num_steps, 0.54, 0.56)

    # Configure target operational domain shifts cleanly across all 5 regimes
    if regime == "visual_shift":
        v_rot, t_rot = _orthogonal_perturbation(rng, feat_dim, 0.06), None
        v_bias, t_bias = rng.normal(0.0, 0.48, size=feat_dim).astype(np.float32), None
        async_sh, v_deg, t_deg = 0, 0.65, 0.0
    elif regime == "tactile_shift":
        v_rot, t_rot = None, _orthogonal_perturbation(rng, feat_dim, 0.06)
        v_bias, t_bias = None, rng.normal(0.0, 0.48, size=feat_dim).astype(np.float32)
        async_sh, v_deg, t_deg = 0, 0.0, 0.65
    elif regime == "async_shift":
        v_rot, t_rot = _orthogonal_perturbation(rng, feat_dim, 0.03), _orthogonal_perturbation(rng, feat_dim, 0.03)
        v_bias, t_bias = rng.normal(0.0, 0.22, size=feat_dim).astype(np.float32), rng.normal(0.0, 0.22, size=feat_dim).astype(np.float32)
        async_sh, v_deg, t_deg = 3, 0.0, 0.0
    elif regime == "natural_shift":
        v_rot, t_rot = _orthogonal_perturbation(rng, feat_dim, 0.042), _orthogonal_perturbation(rng, feat_dim, 0.038)
        v_bias, t_bias = rng.normal(0.0, 0.32, size=feat_dim).astype(np.float32), rng.normal(0.0, 0.28, size=feat_dim).astype(np.float32)
        async_sh, v_deg, t_deg = 1, 0.20, 0.12
    else:  # dynamic_shift (composite robotic operational shift)
        v_rot = _orthogonal_perturbation(rng, feat_dim, 0.058)
        t_rot = _orthogonal_perturbation(rng, feat_dim, 0.045)
        v_bias = rng.normal(0.0, 0.45, size=feat_dim).astype(np.float32)
        t_bias = rng.normal(0.0, 0.32, size=feat_dim).astype(np.float32)
        async_sh, v_deg, t_deg = 2, 0.60, 0.18

    vis_ad, tac_ad = _sample_clips(
        rng, vis_protos, tac_protos, vis_temp_modes, tac_temp_modes,
        y_adapt, num_steps, 0.62, 0.60, async_sh, v_deg, t_deg, v_rot, t_rot, v_bias, t_bias,
    )
    vis_ho, tac_ho = _sample_clips(
        rng, vis_protos, tac_protos, vis_temp_modes, tac_temp_modes,
        y_hold, num_steps, 0.62, 0.60, async_sh, v_deg, t_deg, v_rot, t_rot, v_bias, t_bias,
    )

    return {
        "dataset_name": f"DVTS-Bench 18-Class ({regime})",
        "num_classes": num_classes,
        "class_names": TOUCH_AND_GO_CLASSES[:num_classes],
        "source_train": (vis_tr, tac_tr, torch.from_numpy(y_train)),
        "source_val": (vis_va, tac_va, torch.from_numpy(y_val)),
        "target_adapt": (vis_ad, tac_ad, torch.from_numpy(y_adapt)),
        "target_holdout": (vis_ho, tac_ho, torch.from_numpy(y_hold)),
        "meta": {
            "regime": regime,
            "num_steps": num_steps,
            "train_samples": n_train,
            "val_samples": n_val,
            "adapt_samples": n_adapt,
            "holdout_samples": n_holdout,
            "async_shift": async_sh,
            "vis_degrade_prob": v_deg,
            "tac_degrade_prob": t_deg,
            "session_overlap": 0,
        },
    }
