"""10-second pre-flight check for Touch-and-Go Strict V1 dataset and GPU environment."""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from astromod_rsi.data.touch_and_go import (
    build_session_frame_index,
    load_label_mapping,
    parse_strict_v1_split,
    sample_temporal_window,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight check for Touch-and-Go Strict V1")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/Touch-and-Go",
        help="Root path of Touch-and-Go dataset",
    )
    args = parser.parse_args()
    data_root = pathlib.Path(args.data_dir)
    split_dir = data_root / "splits" / "strict_v1"
    proc_dir = data_root / "processed" / "dataset"

    print(f"[Check] Data root: {data_root} (exists={data_root.exists()})")
    print(f"[Check] PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"[Check] GPU 0: {torch.cuda.get_device_name(0)}")

    num_classes, class_names = load_label_mapping(data_root)
    print(f"[Check] Classes ({num_classes}): {', '.join(class_names)}")

    all_sessions = []
    split_records = {}
    for name in ("train", "val", "test"):
        fp = split_dir / f"{name}.txt"
        assert fp.exists(), f"Missing split file: {fp}"
        recs = parse_strict_v1_split(fp)
        split_records[name] = recs
        sids = sorted({r[0] for r in recs})
        all_sessions.extend(sids)
        lbls = sorted({r[2] for r in recs})
        print(f"  - {name:5s}: {len(recs):4d} samples | {len(sids):2d} sessions | label range [{min(lbls)}, {max(lbls)}]")

    # Verify zero session leakage across splits
    s_tr = {r[0] for r in split_records["train"]}
    s_va = {r[0] for r in split_records["val"]}
    s_te = {r[0] for r in split_records["test"]}
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, "Session overlap!"
    print("[Check] Session isolation verified: ZERO overlap across train/val/test.")

    # Spot-check frame existence & temporal window sampling
    frame_index = build_session_frame_index(proc_dir, all_sessions)
    missing_sess = [s for s, fr in frame_index.items() if len(fr) == 0]
    print(f"[Check] Indexed {len(frame_index)} unique sessions | empty/missing: {len(missing_sess)}")

    sample_sid, sample_f, sample_y = split_records["test"][0]
    win = sample_temporal_window(frame_index[sample_sid], sample_f)
    rgb_ok = all((proc_dir / sample_sid / "video_frame" / f"{f:010d}.jpg").exists() for f in win)
    tac_ok = all((proc_dir / sample_sid / "gelsight_frame" / f"{f:010d}.jpg").exists() for f in win)
    print(f"[Check] Sample clip ({sample_sid}, center={sample_f}, y={sample_y}) -> frames={win}, rgb_ok={rgb_ok}, tac_ok={tac_ok}")
    assert rgb_ok and tac_ok, "Sample clip frames missing!"
    print("[SUCCESS] Touch-and-Go Strict V1 pre-flight check PASSED!")


if __name__ == "__main__":
    main()
