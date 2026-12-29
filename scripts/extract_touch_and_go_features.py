"""Multi-frame (T=6) RGB + GelSight feature extractor for Touch-and-Go Strict V1.

Extracts temporally aligned visual and tactile feature sequences around each labeled touch event:
  - `train`, `val`, `test_clean`: clean synchronized T-step dynamic interaction clips
  - `test_shifted`: realistic robotic manipulation operational shift in PIXEL & FRAME space
      * Visual stream (60% of test samples): low-light gamma darkening + blur/sensor noise
      * Tactile stream: real asynchronous frame offset (+4 frames) + mild slip blur (20%)

Supports ImageNet-pretrained ResNet-18 (with automatic offline fallback to a lightweight
source-domain CNN trained strictly on `train.txt` so it works even on air-gapped servers).
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

from astromod_rsi.data.touch_and_go import (
    build_session_frame_index,
    load_label_mapping,
    parse_strict_v1_split,
    sample_temporal_window,
)
from astromod_rsi.utils.seed import select_device, set_global_seed


OFFSETS_T6 = (-6, -3, 0, 3, 6, 9)


class LightweightSourceCNN(nn.Module):
    """Offline fallback encoder (512-dim output) trained strictly on source train.txt if no internet."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _img_to_tensor(img: Image.Image, size: int = 128) -> torch.Tensor:
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _degrade_rgb_pil(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    """Realistic robotic low-light / motion blur / partial occlusion degradation in pixel space."""
    img = img.convert("RGB")
    # Darken illumination (simulating poor ambient light / robot arm shadow)
    brightness = float(rng.uniform(0.22, 0.42))
    img = ImageEnhance.Brightness(img).enhance(brightness)
    contrast = float(rng.uniform(0.55, 0.80))
    img = ImageEnhance.Contrast(img).enhance(contrast)
    # Motion blur
    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(1.6, 2.8))))
    # Mild sensor read noise + partial hand/gripper occlusion block
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + rng.normal(0.0, 18.0, size=arr.shape)
    H, W, _ = arr.shape
    oh, ow = int(H * rng.uniform(0.25, 0.42)), int(W * rng.uniform(0.25, 0.42))
    y0 = int(rng.randint(0, max(H - oh, 1)))
    x0 = int(rng.randint(0, max(W - ow, 1)))
    arr[y0 : y0 + oh, x0 : x0 + ow, :] = rng.uniform(5.0, 25.0)
    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _degrade_tac_pil(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    """Mild tactile slip motion blur / elastomer illumination drift."""
    img = img.convert("RGB")
    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.6, 1.3))))
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 6.0, size=np.asarray(img).shape)
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))


class TouchAndGoClipDataset(Dataset):
    """Loads T-frame synchronized or operationally shifted RGB + GelSight clips."""

    def __init__(
        self,
        proc_dir: pathlib.Path,
        records: List[Tuple[str, int, int]],
        frame_index: Dict[str, List[int]],
        img_size: int = 128,
        offsets: Tuple[int, ...] = OFFSETS_T6,
        apply_dynamic_shift: bool = False,
        async_tac_shift: int = 4,
        vis_degrade_prob: float = 0.60,
        tac_degrade_prob: float = 0.20,
        seed: int = 2026,
    ) -> None:
        self.proc_dir = proc_dir
        self.records = records
        self.frame_index = frame_index
        self.img_size = img_size
        self.offsets = offsets
        self.apply_dynamic_shift = apply_dynamic_shift
        self.async_tac_shift = async_tac_shift
        self.vis_degrade_prob = vis_degrade_prob
        self.tac_degrade_prob = tac_degrade_prob
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        sid, center_f, label = self.records[idx]
        avail = self.frame_index.get(sid, [])
        rng = np.random.RandomState(self.seed + idx * 131)

        vis_frames = sample_temporal_window(avail, center_f, offsets=self.offsets, extra_shift=0)
        tac_shift = self.async_tac_shift if self.apply_dynamic_shift else 0
        tac_frames = sample_temporal_window(avail, center_f, offsets=self.offsets, extra_shift=tac_shift)

        degrade_vis = self.apply_dynamic_shift and (rng.rand() < self.vis_degrade_prob)
        degrade_tac = self.apply_dynamic_shift and (rng.rand() < self.tac_degrade_prob)

        vis_tensors = []
        tac_tensors = []
        for vf, tf in zip(vis_frames, tac_frames):
            vp = self.proc_dir / sid / "video_frame" / f"{vf:010d}.jpg"
            tp = self.proc_dir / sid / "gelsight_frame" / f"{tf:010d}.jpg"
            with Image.open(vp) as im_v:
                im_v = _degrade_rgb_pil(im_v, rng) if degrade_vis else im_v.convert("RGB")
                vis_tensors.append(_img_to_tensor(im_v, size=self.img_size))
            with Image.open(tp) as im_t:
                im_t = _degrade_tac_pil(im_t, rng) if degrade_tac else im_t.convert("RGB")
                tac_tensors.append(_img_to_tensor(im_t, size=self.img_size))

        return (
            torch.stack(vis_tensors, dim=0),  # [T, 3, H, W]
            torch.stack(tac_tensors, dim=0),  # [T, 3, H, W]
            label,
            sid,
        )


def build_feature_backbones(
    backbone_mode: str,
    device: torch.device,
    proc_dir: pathlib.Path,
    train_records: List[Tuple[str, int, int]],
    frame_index: Dict[str, List[int]],
    num_classes: int,
    img_size: int,
) -> Tuple[nn.Module, nn.Module, str]:
    """Build (vis_encoder, tac_encoder) using pretrained ResNet-18 or offline source CNN."""
    if backbone_mode == "resnet18":
        try:
            import torchvision.models as models

            print("[Backbone] Loading torchvision ResNet-18 ImageNet pretrained weights...")
            try:
                weights = models.ResNet18_Weights.DEFAULT
                net_v = models.resnet18(weights=weights)
                net_t = models.resnet18(weights=weights)
            except Exception:
                net_v = models.resnet18(pretrained=True)
                net_t = models.resnet18(pretrained=True)
            net_v.fc = nn.Identity()
            net_t.fc = nn.Identity()
            net_v.eval().to(device)
            net_t.eval().to(device)
            return net_v, net_t, "resnet18_imagenet"
        except Exception as exc:
            print(f"[Warn] Could not load ImageNet ResNet-18 ({exc}). Falling back to offline source_cnn!")

    # Offline fallback: train a compact dual-branch CNN strictly on source center frames
    print("[Backbone] Training lightweight offline source CNN strictly on train.txt (zero target leakage)...")
    enc_v = LightweightSourceCNN(out_dim=256).to(device)
    enc_t = LightweightSourceCNN(out_dim=256).to(device)
    head_v = nn.Linear(256, num_classes).to(device)
    head_t = nn.Linear(256, num_classes).to(device)

    ds_single = TouchAndGoClipDataset(
        proc_dir, train_records, frame_index, img_size=img_size, offsets=(0,), apply_dynamic_shift=False
    )
    loader = DataLoader(ds_single, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(
        list(enc_v.parameters()) + list(enc_t.parameters()) + list(head_v.parameters()) + list(head_t.parameters()),
        lr=1.5e-3,
        weight_decay=1e-4,
    )
    for ep in range(8):
        enc_v.train()
        enc_t.train()
        total_loss = 0.0
        for bv, bt, by, _ in loader:
            bv = bv[:, 0].to(device)
            bt = bt[:, 0].to(device)
            by = by.to(device)
            loss = F.cross_entropy(head_v(enc_v(bv)), by) + F.cross_entropy(head_t(enc_t(bt)), by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        print(f"  [Offline CNN] Epoch {ep + 1}/8 | loss={total_loss / max(len(loader), 1):.4f}")

    enc_v.eval()
    enc_t.eval()
    return enc_v, enc_t, "source_cnn_offline"


@torch.no_grad()
def extract_split_features(
    enc_v: nn.Module,
    enc_t: nn.Module,
    dataset: TouchAndGoClipDataset,
    device: torch.device,
    batch_size: int = 48,
    num_workers: int = 6,
    tag: str = "",
) -> Dict:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    vis_list, tac_list, lbl_list, sess_list = [], [], [], []
    t0 = time.time()
    for step, (bv, bt, by, sids) in enumerate(loader):
        B, T, C, H, W = bv.shape
        fv = enc_v(bv.view(B * T, C, H, W).to(device, non_blocking=True)).view(B, T, -1).cpu().half()
        ft = enc_t(bt.view(B * T, C, H, W).to(device, non_blocking=True)).view(B, T, -1).cpu().half()
        vis_list.append(fv)
        tac_list.append(ft)
        lbl_list.append(by.long())
        sess_list.extend(list(sids))
        if (step + 1) % 20 == 0 or (step + 1) == len(loader):
            print(f"  [{tag}] batch {step + 1}/{len(loader)} ({time.time() - t0:.1f}s)")

    return {
        "vis": torch.cat(vis_list, dim=0),
        "tac": torch.cat(tac_list, dim=0),
        "labels": torch.cat(lbl_list, dim=0),
        "sessions": sess_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract multi-frame T=6 Touch-and-Go Strict V1 features")
    parser.add_argument("--data-dir", type=str, default="./data/Touch-and-Go")
    parser.add_argument("--out-cache", type=str, default=str(ROOT / "cache" / "touch_and_go_strict_v1_T6.pt"))
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "source_cnn"])
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    set_global_seed(args.seed)
    device = select_device(args.device)
    data_root = pathlib.Path(args.data_dir)
    split_dir = data_root / "splits" / "strict_v1"
    proc_dir = data_root / "processed" / "dataset"

    num_classes, class_names = load_label_mapping(data_root)
    tr_rec = parse_strict_v1_split(split_dir / "train.txt")
    va_rec = parse_strict_v1_split(split_dir / "val.txt")
    te_rec = parse_strict_v1_split(split_dir / "test.txt")

    all_sessions = sorted({r[0] for r in tr_rec + va_rec + te_rec})
    print(f"[Extract] Indexing paired frames across {len(all_sessions)} sessions...")
    frame_index = build_session_frame_index(proc_dir, all_sessions)

    enc_v, enc_t, backbone_name = build_feature_backbones(
        args.backbone, device, proc_dir, tr_rec, frame_index, num_classes, args.img_size
    )

    ds_train = TouchAndGoClipDataset(proc_dir, tr_rec, frame_index, img_size=args.img_size, apply_dynamic_shift=False)
    ds_val = TouchAndGoClipDataset(proc_dir, va_rec, frame_index, img_size=args.img_size, apply_dynamic_shift=False)
    ds_test_clean = TouchAndGoClipDataset(proc_dir, te_rec, frame_index, img_size=args.img_size, apply_dynamic_shift=False)
    ds_test_shifted = TouchAndGoClipDataset(
        proc_dir, te_rec, frame_index, img_size=args.img_size,
        apply_dynamic_shift=True, async_tac_shift=4, vis_degrade_prob=0.60, tac_degrade_prob=0.20, seed=args.seed,
    )
    ds_test_async = TouchAndGoClipDataset(
        proc_dir, te_rec, frame_index, img_size=args.img_size,
        apply_dynamic_shift=True, async_tac_shift=4, vis_degrade_prob=0.0, tac_degrade_prob=0.0, seed=args.seed,
    )

    test_async_full = extract_split_features(
        enc_v, enc_t, ds_test_async, device, args.batch_size, args.num_workers, "test_async_tac"
    )

    payload = {
        "protocol": "Touch-and-Go Strict V1",
        "backbone": backbone_name,
        "num_classes": num_classes,
        "class_names": class_names,
        "offsets": OFFSETS_T6,
        "train": extract_split_features(enc_v, enc_t, ds_train, device, args.batch_size, args.num_workers, "train"),
        "val": extract_split_features(enc_v, enc_t, ds_val, device, args.batch_size, args.num_workers, "val"),
        "test_clean": extract_split_features(enc_v, enc_t, ds_test_clean, device, args.batch_size, args.num_workers, "test_clean"),
        "test_shifted": extract_split_features(enc_v, enc_t, ds_test_shifted, device, args.batch_size, args.num_workers, "test_shifted"),
        "test_async_tac": {"tac": test_async_full["tac"]},
    }

    out_path = pathlib.Path(args.out_cache)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[SUCCESS] Cached Touch-and-Go T=6 features to {out_path} ({size_mb:.1f} MB, backbone={backbone_name})")


if __name__ == "__main__":
    main()
