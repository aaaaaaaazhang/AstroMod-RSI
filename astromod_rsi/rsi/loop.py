"""Core source-training and 7-method orthogonal RSI experiment engine (testing H1, H2, H3, H4).

Causal Factorial Matrix:
  - static_snn           (Baseline-0): Frozen source model theta_0 (no RSI)
  - naive_self_train     (Baseline-1): Unfiltered argmax pseudo-label recursion (tests collapse hypothesis)
  - compute_matched_tta  (Baseline-2): Equal-compute multi-view ensemble without weight updates
  - ablation_cm_only     (Ablation-A): Cross-modal reliability ONLY (tests H1)
  - ablation_astro_only  (Ablation-B): Astrocyte slow-state gate + frozen-teacher anchor ONLY (tests H2)
  - ablation_cm_astro    (Ablation-C): Cross-modal reliability + Astrocyte gate/anchor, FIXED outer cfg (H3 base)
  - astromod_rsi         (Full / Ours): All 3 layers coupled with 6-signal outer RSI meta-regulator (tests H3 & H4)
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from astromod_rsi.models.vt_snn import AsyncVisuoTactileSNN
from astromod_rsi.rsi.meta_regulator import AstroMetaRegulator, MetaConfig
from astromod_rsi.rsi.verifier import (
    CrossModalReliabilityVerifier,
    apply_temporal_jitter,
    js_divergence,
)


ALL_METHODS = [
    "static_snn",
    "naive_self_train",
    "compute_matched_tta",
    "ablation_cm_only",
    "ablation_astro_only",
    "ablation_cm_astro",
    "astromod_rsi",
]


def _make_loader(
    vis: torch.Tensor,
    tac: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int = 64,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(TensorDataset(vis, tac, labels), batch_size=batch_size, shuffle=shuffle, drop_last=False)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Error High-Confidence Rate (conf > 0.85 & wrong)."""
    confs = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    correct = (preds == labels).astype(np.float64)

    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(labels)
    for b in range(n_bins):
        mask = (confs > bins[b]) & (confs <= bins[b + 1]) if b > 0 else (confs >= bins[b]) & (confs <= bins[b + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / max(n, 1)) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))

    err_mask = (preds != labels)
    if err_mask.any():
        err_high_conf = float((confs[err_mask] > 0.85).mean())
    else:
        err_high_conf = 0.0
    return float(ece), err_high_conf


def _macro_f1(preds: np.ndarray, labels: np.ndarray) -> float:
    classes_present = np.unique(labels)
    f1s = []
    for c in classes_present:
        tp = float(np.sum((preds == c) & (labels == c)))
        fp = float(np.sum((preds == c) & (labels != c)))
        fn = float(np.sum((preds != c) & (labels == c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def evaluate_split(
    model: AsyncVisuoTactileSNN,
    vis: torch.Tensor,
    tac: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    frozen_teacher: Optional[AsyncVisuoTactileSNN] = None,
    batch_size: int = 128,
    multi_view_tta: bool = False,
) -> Dict[str, float]:
    """Comprehensive evaluation across recognition, calibration, collapse, conflict, and SNN homeostasis."""
    model.eval()
    if frozen_teacher is not None:
        frozen_teacher.eval()
    loader = _make_loader(vis, tac, labels, batch_size=batch_size, shuffle=False)

    all_probs, all_preds, all_labels = [], [], []
    all_pred_v, all_pred_t = [], []
    all_ent_v, all_ent_t, all_ent_f = [], [], []
    all_js, all_gv, all_gt, all_anchor_kl = [], [], [], []
    rates, rate_vars = [], []

    for bv, bt, by in loader:
        bv, bt = bv.to(device), bt.to(device)
        out = model(bv, bt, update_astrocyte=False)
        probs = F.softmax(out["logits_fuse"], dim=-1)
        pv = F.softmax(out["logits_v"], dim=-1)
        pt = F.softmax(out["logits_t"], dim=-1)

        if multi_view_tta:
            o1 = model(apply_temporal_jitter(bv, 1), apply_temporal_jitter(bt, -1), update_astrocyte=False)
            o2 = model(apply_temporal_jitter(bv, -1), apply_temporal_jitter(bt, 1), update_astrocyte=False)
            probs = (probs + F.softmax(o1["logits_fuse"], dim=-1) + F.softmax(o2["logits_fuse"], dim=-1)) / 3.0

        if frozen_teacher is not None:
            out0 = frozen_teacher(bv, bt, update_astrocyte=False)
            p0 = F.softmax(out0["logits_fuse"], dim=-1).clamp_min(1e-7)
            kl0 = (p0 * torch.log(p0 / probs.clamp_min(1e-7))).sum(dim=-1)
            all_anchor_kl.append(kl0.cpu())

        all_probs.append(probs.cpu())
        all_preds.append(probs.argmax(dim=-1).cpu())
        all_pred_v.append(pv.argmax(dim=-1).cpu())
        all_pred_t.append(pt.argmax(dim=-1).cpu())
        all_labels.append(by.cpu())
        all_ent_v.append(out["pred_ent_v"].cpu())
        all_ent_t.append(out["pred_ent_t"].cpu())
        all_ent_f.append(out["pred_ent_fuse"].cpu())
        all_js.append(js_divergence(pv, pt).cpu())
        all_gv.append(out["mod_weights"][:, 0].cpu())
        all_gt.append(out["mod_weights"][:, 1].cpu())
        rates.append(float(out["mean_rate"].item()))
        rate_vars.append(float(out["rate_var"].item()))

    probs_np = torch.cat(all_probs, dim=0).numpy()
    preds_np = torch.cat(all_preds, dim=0).numpy()
    pred_v_np = torch.cat(all_pred_v, dim=0).numpy()
    pred_t_np = torch.cat(all_pred_t, dim=0).numpy()
    labels_np = torch.cat(all_labels, dim=0).numpy()

    acc = float((preds_np == labels_np).mean())
    macro_f1 = _macro_f1(preds_np, labels_np)
    ece, err_high_conf = compute_ece(probs_np, labels_np)

    # Prediction Collapse metrics (comparing both entropy AND KL vs. source prior)
    mean_p = np.clip(probs_np.mean(axis=0), 1e-8, 1.0)
    num_c = probs_np.shape[-1]
    marg_ent = float(-(mean_p * np.log(mean_p)).sum() / math.log(num_c))

    src_prior = np.clip(model.source_class_prior.detach().cpu().numpy(), 1e-8, 1.0)
    prior_kl = float((mean_p * np.log(mean_p / src_prior)).sum())

    pred_counts = np.bincount(preds_np, minlength=num_c).astype(np.float64)
    max_class_share = float(pred_counts.max() / max(len(preds_np), 1))
    active_classes = int(np.sum(pred_counts > 0))

    # Cross-modal conflict & False Consensus diagnostic (post-hoc audit!)
    modal_conflict_rate = float((pred_v_np != pred_t_np).mean())
    consensus_mask = (pred_v_np == pred_t_np)
    false_consensus_rate = float(((pred_v_np == pred_t_np) & (pred_v_np != labels_np)).mean())
    consensus_error_given_agree = (
        float((pred_v_np[consensus_mask] != labels_np[consensus_mask]).mean())
        if consensus_mask.any() else 0.0
    )

    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "ece": ece,
        "err_high_conf_rate": err_high_conf,
        "marginal_entropy": marg_ent,
        "prior_kl": prior_kl,
        "max_class_share": max_class_share,
        "active_classes": active_classes,
        "mean_pred_ent_v": float(torch.cat(all_ent_v).mean().item()),
        "mean_pred_ent_t": float(torch.cat(all_ent_t).mean().item()),
        "mean_pred_ent_fuse": float(torch.cat(all_ent_f).mean().item()),
        "mean_js_div": float(torch.cat(all_js).mean().item()),
        "modal_conflict_rate": modal_conflict_rate,
        "false_consensus_rate": false_consensus_rate,
        "consensus_error_given_agree": consensus_error_given_agree,
        "mod_weight_v": float(torch.cat(all_gv).mean().item()),
        "mod_weight_t": float(torch.cat(all_gt).mean().item()),
        "mean_firing_rate": float(np.mean(rates)),
        "firing_rate_var": float(np.mean(rate_vars)),
        "anchor_kl": float(torch.cat(all_anchor_kl).mean().item()) if all_anchor_kl else 0.0,
    }


def train_source_model(
    vis_train: torch.Tensor,
    tac_train: torch.Tensor,
    y_train: torch.Tensor,
    vis_val: torch.Tensor,
    tac_val: torch.Tensor,
    y_val: torch.Tensor,
    num_classes: int,
    device: torch.device,
    hidden_dim: int = 256,
    epochs: int = 26,
    batch_size: int = 64,
    lr: float = 1.2e-3,
) -> Tuple[AsyncVisuoTactileSNN, Dict[str, float]]:
    """Train source-domain Visuo-Tactile SNN (theta_0) and store source class prior buffer."""
    model = AsyncVisuoTactileSNN(
        vis_dim=vis_train.size(-1),
        tac_dim=tac_train.size(-1),
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        enable_astrocyte=True,
        enable_neuromodulation=True,
    ).to(device)
    model.set_source_class_prior(y_train)

    counts = torch.bincount(y_train, minlength=num_classes).float().clamp_min(1.0)
    cls_weights = (counts.sum() / (num_classes * counts)).pow(0.35)
    cls_weights = (cls_weights / cls_weights.mean()).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)
    loader = _make_loader(vis_train, tac_train, y_train, batch_size=batch_size, shuffle=True)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        model.train()
        for bv, bt, by in loader:
            bv, bt, by = bv.to(device), bt.to(device), by.to(device)
            if ep >= 2:
                drop_v = (torch.rand(bv.size(0), 1, 1, device=device) < 0.12).float()
                drop_t = (torch.rand(bt.size(0), 1, 1, device=device) < 0.12).float()
                drop_t = drop_t * (1.0 - drop_v * drop_t)
                bv_in, bt_in = bv * (1.0 - drop_v), bt * (1.0 - drop_t)
            else:
                bv_in, bt_in = bv, bt

            out = model(bv_in, bt_in, update_astrocyte=True)
            loss = (
                F.cross_entropy(out["logits_fuse"], by, weight=cls_weights, label_smoothing=0.05)
                + 0.45 * F.cross_entropy(out["logits_v"], by, weight=cls_weights, label_smoothing=0.05)
                + 0.45 * F.cross_entropy(out["logits_t"], by, weight=cls_weights, label_smoothing=0.05)
                + 0.25 * out["homeo_loss"]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

        scheduler.step()
        vm = evaluate_split(model, vis_val, tac_val, y_val, device)
        score = 0.6 * vm["acc"] + 0.4 * vm["macro_f1"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, evaluate_split(model, vis_val, tac_val, y_val, device)


def _param_rel_drift(prev_params: Dict[str, torch.Tensor], curr_params: List[Tuple[str, nn.Parameter]], base_norm: float) -> float:
    sq = 0.0
    for name, p in curr_params:
        sq += float((p.detach() - prev_params[name]).pow(2).sum().item())
    return math.sqrt(sq) / max(base_norm, 1e-6)


def _collect_case_study_snapshot(
    model: AsyncVisuoTactileSNN,
    vis: torch.Tensor,
    tac: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()
    with torch.no_grad():
        out = model(vis.to(device), tac.to(device), update_astrocyte=False)
        probs = F.softmax(out["logits_fuse"], dim=-1).cpu().numpy()
        return {
            "preds": probs.argmax(axis=-1),
            "confs": probs.max(axis=-1),
            "labels": labels.cpu().numpy(),
            "pred_ent_v": out["pred_ent_v"].cpu().numpy(),
            "pred_ent_t": out["pred_ent_t"].cpu().numpy(),
            "mod_v": out["mod_weights"][:, 0].cpu().numpy(),
            "mod_t": out["mod_weights"][:, 1].cpu().numpy(),
            "spk_v_prof": out["spk_v"].mean(dim=-1).cpu().numpy(),
            "spk_t_prof": out["spk_t"].mean(dim=-1).cpu().numpy(),
            "spk_f_prof": out["spk_f"].mean(dim=-1).cpu().numpy(),
        }


def run_rsi_method(
    method: str,
    base_model: AsyncVisuoTactileSNN,
    splits: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_classes: int,
    device: torch.device,
    rounds: int = 8,
    inner_epochs: int = 3,
    batch_size: int = 64,
    capture_case_study: bool = False,
) -> Dict:
    """Execute one method from the 7-group causal matrix (strictly source-free during deployment!)."""
    assert method in ALL_METHODS, f"Unknown method: {method}"

    # Frozen reference teacher theta_0 for strictly source-free functional anchor KL(P_0 || P_r)
    frozen_teacher = copy.deepcopy(base_model).to(device).eval()
    for p in frozen_teacher.parameters():
        p.requires_grad_(False)

    model = copy.deepcopy(base_model).to(device)

    # Clean orthogonal factorial flags testing H1 (CM), H2 (Astro+Anchor), H3 (Outer Meta), H4 (Full)
    use_cm_reliability = method in ("ablation_cm_only", "ablation_cm_astro", "astromod_rsi")
    use_astro_anchor = method in ("ablation_astro_only", "ablation_cm_astro", "astromod_rsi")
    use_outer_meta = method in ("astromod_rsi",)
    use_tta_eval = (method == "compute_matched_tta")

    # IMPORTANT: Preserve identical Round-0 forward architecture across ALL 7 methods!
    # Causal ablations toggle ONLY online RSI adaptation mechanisms (CM reliability, Astrocyte/Anchor
    # updates, and Outer Meta-Regulator) so every group starts from the EXACT same Round-0 baseline.
    update_scope = "full" if method == "naive_self_train" else "fusion_adapter"
    adapt_named_params = model.get_adaptable_parameters(scope=update_scope)
    adapt_param_list = [p for _, p in adapt_named_params]
    base_param_norm = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in adapt_param_list))

    vis_ret, tac_ret, y_ret = splits["source_val"]
    vis_adp, tac_adp, y_adp = splits["target_adapt"]
    vis_hld, tac_hld, y_hld = splits["target_holdout"]

    def eval_all(r_idx: int, extra: Optional[Dict] = None) -> Dict:
        m_adp = evaluate_split(model, vis_adp, tac_adp, y_adp, device, frozen_teacher=frozen_teacher, multi_view_tta=use_tta_eval)
        m_hld = evaluate_split(model, vis_hld, tac_hld, y_hld, device, frozen_teacher=frozen_teacher, multi_view_tta=use_tta_eval)
        m_ret = evaluate_split(model, vis_ret, tac_ret, y_ret, device, frozen_teacher=frozen_teacher, multi_view_tta=use_tta_eval)
        rec = {
            "round": r_idx,
            "adapt": m_adp,
            "holdout": m_hld,
            "source_retention": m_ret,
        }
        if extra:
            rec.update(extra)
        return rec

    round_logs: List[Dict] = [
        eval_all(0, {
            "accept_ratio": 0.0,
            "pseudo_precision": 0.0,
            "param_drift_norm": 0.0,
            "astro_gate_mean": model.get_global_astrocyte_gate(),
            "rolled_back": False,
        })
    ]

    case_before = None
    if capture_case_study:
        case_before = _collect_case_study_snapshot(model, vis_hld[:256], tac_hld[:256], y_hld[:256], device)

    if method in ("static_snn", "compute_matched_tta"):
        for r in range(1, rounds + 1):
            copied = copy.deepcopy(round_logs[0])
            copied["round"] = r
            round_logs.append(copied)
        return {"method": method, "rounds": round_logs, "meta_history": [], "case_study": None}

    verifier = CrossModalReliabilityVerifier(num_classes=num_classes)

    # Strictly aligned initial configs across the 2x2x2 causal factorial matrix.
    # Note: cm_align_weight=0.0 deliberately preserves statistical independence between visual and
    # tactile unimodal observers (preventing False Consensus amplification discovered in our audit!).
    if method == "naive_self_train":
        init_cfg = MetaConfig(
            rel_threshold=0.50, lr=1.4e-3,
            anchor_kl_weight=0.0, prior_reg_weight=0.0, homeo_weight=0.0, cm_align_weight=0.0,
        )
    elif method == "ablation_cm_only":
        init_cfg = MetaConfig(
            rel_threshold=0.46, lr=1.05e-3,
            anchor_kl_weight=0.0, prior_reg_weight=0.05, homeo_weight=0.0, cm_align_weight=0.0,
        )
    elif method == "ablation_astro_only":
        init_cfg = MetaConfig(
            rel_threshold=0.50, lr=1.05e-3,
            anchor_kl_weight=0.45, prior_reg_weight=0.0, homeo_weight=0.40, cm_align_weight=0.0,
        )
    else:
        # EXACT SAME Round-1 init_cfg for ablation_cm_astro (fixed) & astromod_rsi (adaptive outer meta)
        # so H3 isolates the pure causal effect of the 6-signal outer meta-regulator with zero confounders!
        init_cfg = MetaConfig(
            rel_threshold=0.46, lr=1.05e-3,
            anchor_kl_weight=0.45, prior_reg_weight=0.05, homeo_weight=0.40, cm_align_weight=0.0,
        )

    meta_reg = AstroMetaRegulator(initial_cfg=init_cfg, target_rate=0.25, enabled=use_outer_meta)
    meta_reg.prev_js_div = round_logs[0]["adapt"]["mean_js_div"]
    meta_reg.prev_prior_kl = round_logs[0]["adapt"]["prior_kl"]

    vis_adp_dev = vis_adp.to(device)
    tac_adp_dev = tac_adp.to(device)
    src_prior_dev = model.source_class_prior.to(device).clamp_min(1e-6)

    for r in range(1, rounds + 1):
        prev_state = copy.deepcopy(model.state_dict())
        prev_adapt_snap = {n: p.detach().clone() for n, p in adapt_named_params}

        if use_outer_meta and model.enable_neuromodulation:
            model.set_modality_prior(meta_reg.cfg.prior_v, meta_reg.cfg.prior_t)

        # --- Layer 1: Multi-Dimensional Cross-Modal Reliability Estimation (Zero Labels!) ---
        ver = verifier.evaluate_reliability(
            model=model,
            vis_seq=vis_adp_dev,
            tac_seq=tac_adp_dev,
            reliability_threshold=meta_reg.cfg.rel_threshold,
            source_prior=model.source_class_prior,
            use_cross_modal_reliability=use_cm_reliability,
            use_prior_quota=use_cm_reliability,
        )

        sel_mask = ver["selected_mask"]
        sel_idx = torch.where(sel_mask)[0]
        accept_ratio = float(sel_mask.float().mean().item())
        mean_temp_cons = float(ver["temp_cons"].mean().item())

        # Post-hoc audit ONLY (never seen by model/meta-regulator!)
        pseudo_prec = (
            float((ver["pseudo_labels"][sel_idx].cpu() == y_adp[sel_idx.cpu()]).float().mean().item())
            if sel_idx.numel() > 0 else 0.0
        )

        # --- Layer 2: Astrocyte-Gated Self-Update with Source-Free Functional Anchor ---
        astro_gate_r = model.get_global_astrocyte_gate() if use_astro_anchor else 1.0
        # Coupled effective learning rate: eta_eff = eta_r * g_astro(r)
        eff_lr = meta_reg.cfg.lr * astro_gate_r

        if sel_idx.numel() > 0:
            optimizer = torch.optim.AdamW(adapt_param_list, lr=eff_lr, weight_decay=1e-4)
            sel_v = vis_adp_dev[sel_idx]
            sel_t = tac_adp_dev[sel_idx]
            sel_y = ver["pseudo_labels"][sel_idx]
            sel_q = ver["soft_targets"][sel_idx]
            sel_w = ver["sample_weights"][sel_idx]
            n_sel = sel_idx.numel()

            for _ in range(inner_epochs):
                model.train()
                perm = torch.randperm(n_sel, device=device)
                for start in range(0, n_sel, batch_size):
                    mb = perm[start : start + batch_size]
                    bv, bt = sel_v[mb], sel_t[mb]
                    by, bq, bw = sel_y[mb], sel_q[mb], sel_w[mb]

                    out = model(bv, bt, update_astrocyte=use_astro_anchor)

                    if method == "naive_self_train":
                        loss = F.cross_entropy(out["logits_fuse"], by)
                    elif method == "ablation_astro_only":
                        # Pure H2 test: standard argmax pseudo-label CE + Astrocyte homeostasis + Frozen-Teacher Anchor
                        loss = F.cross_entropy(out["logits_fuse"], by, label_smoothing=0.05)
                        with torch.no_grad():
                            p_anchor = F.softmax(
                                frozen_teacher(bv, bt, update_astrocyte=False)["logits_fuse"], dim=-1
                            ).clamp_min(1e-6)
                        log_p_cur = F.log_softmax(out["logits_fuse"], dim=-1)
                        loss_anchor = (p_anchor * (torch.log(p_anchor) - log_p_cur)).sum(dim=-1).mean()
                        loss = (
                            loss
                            + meta_reg.cfg.homeo_weight * out["homeo_loss"]
                            + meta_reg.cfg.anchor_kl_weight * loss_anchor
                        )
                    else:
                        # 1. Calibrated reliability-weighted distillation (prevents both entropy diffusion and overconfidence)
                        ce_hard = F.cross_entropy(out["logits_fuse"], by, reduction="none", label_smoothing=0.05)
                        ce_soft = -(bq * F.log_softmax(out["logits_fuse"], dim=-1)).sum(dim=-1)
                        loss_distill = ((0.50 * ce_hard + 0.50 * ce_soft) * bw).sum() / bw.sum().clamp_min(1e-6)
                        loss = loss_distill

                        # 2. Cross-modal branch alignment toward reliability-weighted consensus q
                        if use_cm_reliability and meta_reg.cfg.cm_align_weight > 0:
                            loss_cm = 0.5 * (
                                -(bq * F.log_softmax(out["logits_v"], dim=-1)).sum(dim=-1).mean()
                                + -(bq * F.log_softmax(out["logits_t"], dim=-1)).sum(dim=-1).mean()
                            )
                            loss = loss + meta_reg.cfg.cm_align_weight * loss_cm

                        # 3. Prior-aligned anti-prediction-collapse regularizer KL(p_bar || p_src)
                        if meta_reg.cfg.prior_reg_weight > 0:
                            p_bar = F.softmax(out["logits_fuse"], dim=-1).mean(dim=0).clamp_min(1e-6)
                            loss_prior = (p_bar * torch.log(p_bar / src_prior_dev)).sum()
                            loss = loss + meta_reg.cfg.prior_reg_weight * loss_prior

                        # 4. Astrocyte firing-rate homeostasis + strictly source-free frozen-teacher anchor
                        if use_astro_anchor:
                            with torch.no_grad():
                                p_anchor = F.softmax(
                                    frozen_teacher(bv, bt, update_astrocyte=False)["logits_fuse"], dim=-1
                                ).clamp_min(1e-6)
                            log_p_cur = F.log_softmax(out["logits_fuse"], dim=-1)
                            loss_anchor = (p_anchor * (torch.log(p_anchor) - log_p_cur)).sum(dim=-1).mean()
                            loss = (
                                loss
                                + meta_reg.cfg.homeo_weight * out["homeo_loss"]
                                + meta_reg.cfg.anchor_kl_weight * loss_anchor
                            )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()

                    if use_astro_anchor:
                        for node in model.get_astrocyte_nodes():
                            if node.raw_beta.grad is not None:
                                node.raw_beta.grad.mul_(node.get_channel_stability_gate())

                    torch.nn.utils.clip_grad_norm_(adapt_param_list, max_norm=2.5)
                    optimizer.step()

        # --- Layer 3: 6-Signal Outer Meta-Regulator & Unsupervised Rollback Gate ---
        param_drift = _param_rel_drift(prev_adapt_snap, adapt_named_params, base_param_norm)
        post_adp = evaluate_split(model, vis_adp, tac_adp, y_adp, device, frozen_teacher=frozen_teacher)

        need_rb, rb_reason = meta_reg.check_safety_gate(
            round_idx=r,
            prior_kl=post_adp["prior_kl"],
            max_class_share=post_adp["max_class_share"],
            mean_firing_rate=post_adp["mean_firing_rate"],
            firing_rate_var=post_adp["firing_rate_var"],
            anchor_kl=post_adp["anchor_kl"],
        )
        if need_rb:
            model.load_state_dict(prev_state)
            param_drift = 0.0
            post_adp = evaluate_split(model, vis_adp, tac_adp, y_adp, device, frozen_teacher=frozen_teacher)

        meta_rec = meta_reg.step(
            round_idx=r,
            mean_js_div=post_adp["mean_js_div"],
            mean_temp_cons=mean_temp_cons,
            prior_kl=post_adp["prior_kl"],
            max_class_share=post_adp["max_class_share"],
            mean_pred_ent_v=post_adp["mean_pred_ent_v"],
            mean_pred_ent_t=post_adp["mean_pred_ent_t"],
            accept_ratio=accept_ratio,
            mean_firing_rate=post_adp["mean_firing_rate"],
            firing_rate_var=post_adp["firing_rate_var"],
            param_drift_norm=param_drift,
            anchor_kl=post_adp["anchor_kl"],
            astro_gate_mean=astro_gate_r,
            rolled_back=need_rb,
            gate_reason=rb_reason,
        )

        rec = eval_all(r, {
            "accept_ratio": accept_ratio,
            "pseudo_precision": pseudo_prec,
            "mean_temp_cons": mean_temp_cons,
            "param_drift_norm": param_drift,
            "astro_gate_mean": astro_gate_r,
            "rolled_back": need_rb,
            "gate_reason": rb_reason,
            "meta_cfg": meta_rec["next_cfg"],
        })
        round_logs.append(rec)

    case_study = None
    if capture_case_study and case_before is not None:
        case_after = _collect_case_study_snapshot(model, vis_hld[:256], tac_hld[:256], y_hld[:256], device)
        flipped = np.where(
            (case_before["preds"] != case_before["labels"])
            & (case_after["preds"] == case_after["labels"])
        )[0]
        idx0 = int(flipped[0]) if len(flipped) > 0 else 0
        case_study = {
            "sample_index": idx0,
            "num_flipped_correct": int(len(flipped)),
            "true_label": int(case_before["labels"][idx0]),
            "before": {
                "pred": int(case_before["preds"][idx0]),
                "conf": float(case_before["confs"][idx0]),
                "pred_ent_v": float(case_before["pred_ent_v"][idx0]),
                "pred_ent_t": float(case_before["pred_ent_t"][idx0]),
                "mod_v": float(case_before["mod_v"][idx0]),
                "mod_t": float(case_before["mod_t"][idx0]),
                "spk_v_prof": case_before["spk_v_prof"][idx0].tolist(),
                "spk_t_prof": case_before["spk_t_prof"][idx0].tolist(),
                "spk_f_prof": case_before["spk_f_prof"][idx0].tolist(),
            },
            "after": {
                "pred": int(case_after["preds"][idx0]),
                "conf": float(case_after["confs"][idx0]),
                "pred_ent_v": float(case_after["pred_ent_v"][idx0]),
                "pred_ent_t": float(case_after["pred_ent_t"][idx0]),
                "mod_v": float(case_after["mod_v"][idx0]),
                "mod_t": float(case_after["mod_t"][idx0]),
                "spk_v_prof": case_after["spk_v_prof"][idx0].tolist(),
                "spk_t_prof": case_after["spk_t_prof"][idx0].tolist(),
                "spk_f_prof": case_after["spk_f_prof"][idx0].tolist(),
            },
        }

    return {
        "method": method,
        "rounds": round_logs,
        "meta_history": meta_reg.history,
        "case_study": case_study,
    }
