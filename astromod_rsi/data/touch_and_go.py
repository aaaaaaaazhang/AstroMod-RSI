"""Native loader & strict session-isolated partitioning for Touch-and-Go (Strict V1 protocol)."""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch


TOUCH_AND_GO_CLASSES = [
    "Concrete", "Plastic", "Glass", "Wood", "Metal", "Brick",
    "Tile", "Leather", "Synthetic Fabric", "Rubber", "Paper", "Tree",
    "Grass", "Soil", "Rock", "Gravel", "Sand", "Plants",
]


def load_label_mapping(data_root: pathlib.Path) -> Tuple[int, List[str]]:
    mp_path = data_root / "splits" / "strict_v1" / "label_mapping.json"
    if mp_path.exists():
        meta = json.loads(mp_path.read_text(encoding="utf-8"))
        classes = sorted(meta["classes"], key=lambda x: int(x["new_id"]))
        return int(meta["num_classes"]), [c["name"] for c in classes]
    return len(TOUCH_AND_GO_CLASSES), list(TOUCH_AND_GO_CLASSES)


def parse_strict_v1_split(split_file: pathlib.Path) -> List[Tuple[str, int, int]]:
    records: List[Tuple[str, int, int]] = []
    for raw in split_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        rel_path, lbl_str = line.rsplit(",", 1) if "," in line else line.split()[:2]
        session_id, fname = rel_path.strip().replace("\\", "/").split("/", 1)
        records.append((session_id, int(pathlib.Path(fname).stem), int(lbl_str.strip())))
    return records


def build_session_frame_index(processed_dataset_dir: pathlib.Path, sessions: List[str]) -> Dict[str, List[int]]:
    index: Dict[str, List[int]] = {}
    for sid in sorted(set(sessions)):
        rgb_dir = processed_dataset_dir / sid / "video_frame"
        tac_dir = processed_dataset_dir / sid / "gelsight_frame"
        if not rgb_dir.exists() or not tac_dir.exists():
            index[sid] = []
            continue
        rgb_ids = {int(p.stem) for p in rgb_dir.glob("*.jpg") if p.stem.isdigit()}
        tac_ids = {int(p.stem) for p in tac_dir.glob("*.jpg") if p.stem.isdigit()}
        index[sid] = sorted(rgb_ids & tac_ids)
    return index


def sample_temporal_window(
    available_frames: List[int],
    center_frame: int,
    offsets: Tuple[int, ...] = (-6, -3, 0, 3, 6, 9),
    extra_shift: int = 0,
) -> List[int]:
    if not available_frames:
        return [center_frame] * len(offsets)
    arr = np.asarray(available_frames, dtype=np.int64)
    chosen = []
    for off in offsets:
        target = center_frame + off + extra_shift
        pos = int(np.searchsorted(arr, target))
        if pos <= 0:
            chosen.append(int(arr[0]))
        elif pos >= len(arr):
            chosen.append(int(arr[-1]))
        else:
            chosen.append(int(arr[pos]) if abs(int(arr[pos]) - target) < abs(int(arr[pos - 1]) - target) else int(arr[pos - 1]))
    return chosen


def partition_sessions_disjoint(
    sessions: List[str],
    labels: np.ndarray,
    adapt_fraction: float = 0.50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Split unseen test sessions into strictly session-disjoint (target_adapt, target_holdout)."""
    sess_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, sid in enumerate(sessions):
        sess_to_indices[sid].append(idx)

    unique_sessions = sorted(sess_to_indices.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_sessions)
    unique_sessions.sort(
        key=lambda s: (len(set(labels[sess_to_indices[s]].tolist())), len(sess_to_indices[s])),
        reverse=True,
    )

    adapt_sess: List[str] = []
    holdout_sess: List[str] = []
    adapt_counts = defaultdict(int)
    hold_counts = defaultdict(int)
    target_adapt_n = int(round(len(sessions) * adapt_fraction))
    n_adapt_cur, n_hold_cur = 0, 0

    for sid in unique_sessions:
        idxs = sess_to_indices[sid]
        cls_in_s = set(labels[idxs].tolist())
        gain_a = sum(1 for c in cls_in_s if adapt_counts[c] == 0)
        gain_h = sum(1 for c in cls_in_s if hold_counts[c] == 0)

        if gain_a > gain_h and n_adapt_cur <= target_adapt_n + 120:
            choose_adapt = True
        elif gain_h > gain_a and n_hold_cur <= (len(sessions) - target_adapt_n) + 120:
            choose_adapt = False
        else:
            choose_adapt = (n_adapt_cur <= n_hold_cur)

        if choose_adapt:
            adapt_sess.append(sid); n_adapt_cur += len(idxs)
            for c in labels[idxs].tolist():
                adapt_counts[c] += 1
        else:
            holdout_sess.append(sid); n_hold_cur += len(idxs)
            for c in labels[idxs].tolist():
                hold_counts[c] += 1

    assert len(set(adapt_sess) & set(holdout_sess)) == 0, "Session overlap detected!"
    return (
        np.where(np.isin(sessions, adapt_sess))[0],
        np.where(np.isin(sessions, holdout_sess))[0],
        sorted(adapt_sess),
        sorted(holdout_sess),
    )


def load_cached_touch_and_go(
    cache_path: pathlib.Path,
    regime: str = "dynamic_shift",
    seed: int = 42,
) -> Dict:
    """Load cached Touch-and-Go Strict V1 T-step feature tensors.

    Supported regimes:
      - 'dynamic_shift': Composite operational shift (visual low-light/occlusion + tactile slip + async +4 lag)
      - 'visual_shift' : Visual-only operational shift (degraded RGB + clean GelSight)
      - 'tactile_shift': Tactile-only operational shift (clean RGB + noisy/async GelSight)
      - 'async_shift'  : Temporal-only asynchronous shift (clean RGB + +4-frame shifted GelSight)
      - 'natural_shift': Zero synthetic perturbation (pure real-world cross-session shift)
    """
    payload = torch.load(str(cache_path), map_location="cpu")

    vis_train = payload["train"]["vis"].float()
    tac_train = payload["train"]["tac"].float()
    y_train = payload["train"]["labels"].long()

    vis_val = payload["val"]["vis"].float()
    tac_val = payload["val"]["tac"].float()
    y_val = payload["val"]["labels"].long()

    vis_clean = payload["test_clean"]["vis"].float()
    tac_clean = payload["test_clean"]["tac"].float()
    vis_deg = payload["test_shifted"]["vis"].float()
    tac_deg = payload["test_shifted"]["tac"].float()

    if regime == "dynamic_shift":
        vis_test, tac_test = vis_deg, tac_deg
    elif regime == "visual_shift":
        vis_test, tac_test = vis_deg, tac_clean
    elif regime == "tactile_shift":
        vis_test, tac_test = vis_clean, tac_deg
    elif regime == "async_shift":
        # Pure temporal shift on tactile stream without pixel blur
        tac_async = payload.get("test_async_tac", payload["test_shifted"])["tac"].float()
        vis_test, tac_test = vis_clean, tac_async
    elif regime == "natural_shift":
        vis_test, tac_test = vis_clean, tac_clean
    else:
        raise ValueError(f"Unknown regime: {regime}")

    y_test = payload["test_clean"]["labels"].long()
    test_sessions = payload["test_clean"]["sessions"]

    # Source-only feature standardization (strictly zero target statistics leakage!)
    v_mean = vis_train.mean(dim=(0, 1), keepdim=True)
    v_std = vis_train.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
    t_mean = tac_train.mean(dim=(0, 1), keepdim=True)
    t_std = tac_train.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)

    vis_train = (vis_train - v_mean) / v_std
    vis_val = (vis_val - v_mean) / v_std
    vis_test = (vis_test - v_mean) / v_std

    tac_train = (tac_train - t_mean) / t_std
    tac_val = (tac_val - t_mean) / t_std
    tac_test = (tac_test - t_mean) / t_std

    adapt_idx, holdout_idx, adapt_sess, holdout_sess = partition_sessions_disjoint(
        sessions=test_sessions, labels=y_test.numpy(), adapt_fraction=0.50, seed=seed,
    )

    return {
        "dataset_name": f"Touch-and-Go Strict V1 ({regime})",
        "num_classes": int(payload["num_classes"]),
        "class_names": list(payload["class_names"]),
        "source_train": (vis_train, tac_train, y_train),
        "source_val": (vis_val, tac_val, y_val),
        "target_adapt": (vis_test[adapt_idx], tac_test[adapt_idx], y_test[adapt_idx]),
        "target_holdout": (vis_test[holdout_idx], tac_test[holdout_idx], y_test[holdout_idx]),
        "meta": {
            "regime": regime,
            "backbone": payload.get("backbone", "unknown"),
            "num_steps": int(vis_train.size(1)),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "adapt_samples": int(len(adapt_idx)),
            "holdout_samples": int(len(holdout_idx)),
            "adapt_sessions": adapt_sess,
            "holdout_sessions": holdout_sess,
            "session_overlap": 0,
        },
    }
