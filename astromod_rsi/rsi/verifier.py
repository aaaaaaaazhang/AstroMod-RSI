"""Multi-dimensional cross-modal reliability estimation (inspired by TTRL, MM-TTA, and Latte).

Explicitly avoids equating raw visual-tactile consensus with ground-truth correctness:
  1. Computes independent per-modality 3D unlabeled reliability R_m = f(C_m, A_m, T_m):
       - C_m = 1 - H(P_m) / log(C)                 [classification predictive certainty]
       - A_m = 1 - JS(P_m || P_m_jitter)           [cross-view temporal jitter stability]
       - T_m = 1 - JS(P_m_early || P_m_late)       [early-contact vs. late-press/slide consistency]
  2. Builds reliability-weighted soft consensus pseudo-targets:
       q = Normalize(R_v * P_v + R_t * P_t + 0.5 * (R_v + R_t) * P_fuse)
  3. Skips sample updates when BOTH modalities are unreliable OR when both have comparable
     reliability yet severely conflict (high JS divergence), mitigating False Consensus.
  4. Applies a source-prior-aware class quota (NOT uniform!) to prevent Prediction Collapse
     without distorting natural long-tailed class distributions (e.g., Touch-and-Go).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalized Jensen-Shannon divergence in [0, 1] per sample [B]."""
    p_c = p.clamp_min(eps)
    q_c = q.clamp_min(eps)
    m = 0.5 * (p_c + q_c)
    kl_pm = (p_c * torch.log(p_c / m)).sum(dim=-1)
    kl_qm = (q_c * torch.log(q_c / m)).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm) / 0.69314718).clamp(0.0, 1.0)


def apply_temporal_jitter(x_seq: torch.Tensor, shift: int = 1) -> torch.Tensor:
    """Construct a shifted temporal view by rolling and clamping boundary frames."""
    if shift == 0 or x_seq.size(1) <= 1:
        return x_seq
    if shift > 0:
        pad = x_seq[:, :1, :].expand(-1, shift, -1)
        return torch.cat([pad, x_seq[:, :-shift, :]], dim=1)
    k = -shift
    pad = x_seq[:, -1:, :].expand(-1, k, -1)
    return torch.cat([x_seq[:, k:, :], pad], dim=1)


class CrossModalReliabilityVerifier:
    """Source-free multi-dimensional cross-modal reliability estimator & pseudo-label gate."""

    def __init__(
        self,
        num_classes: int,
        conflict_js_thresh: float = 0.48,
        asymmetry_gap: float = 0.16,
        prior_cap_mult: float = 2.2,
        min_per_class_cap: int = 5,
    ) -> None:
        self.num_classes = num_classes
        self.conflict_js_thresh = conflict_js_thresh
        self.asymmetry_gap = asymmetry_gap
        self.prior_cap_mult = prior_cap_mult
        self.min_per_class_cap = min_per_class_cap

    @torch.no_grad()
    def evaluate_reliability(
        self,
        model,
        vis_seq: torch.Tensor,
        tac_seq: torch.Tensor,
        reliability_threshold: float,
        source_prior: torch.Tensor,
        use_cross_modal_reliability: bool = True,
        use_prior_quota: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Compute per-modality reliability R_v, R_t and select reliable pseudo-targets."""
        model.eval()
        out = model(vis_seq, tac_seq, update_astrocyte=False)

        # Jittered temporal view for cross-view augmentation stability A_m
        vis_jit = apply_temporal_jitter(vis_seq, shift=1)
        tac_jit = apply_temporal_jitter(tac_seq, shift=-1)
        out_jit = model(vis_jit, tac_jit, update_astrocyte=False)

        p_v = F.softmax(out["logits_v"], dim=-1)
        p_t = F.softmax(out["logits_t"], dim=-1)
        p_f = F.softmax(out["logits_fuse"], dim=-1)

        p_v_jit = F.softmax(out_jit["logits_v"], dim=-1)
        p_t_jit = F.softmax(out_jit["logits_t"], dim=-1)
        p_f_jit = F.softmax(out_jit["logits_fuse"], dim=-1)

        p_v_e = F.softmax(out["logits_v_early"], dim=-1)
        p_v_l = F.softmax(out["logits_v_late"], dim=-1)
        p_t_e = F.softmax(out["logits_t_early"], dim=-1)
        p_t_l = F.softmax(out["logits_t_late"], dim=-1)
        p_f_e = F.softmax(out["logits_early"], dim=-1)
        p_f_l = F.softmax(out["logits_late"], dim=-1)

        # 1. Classification predictive certainty C_m = 1 - H(P_m) / log(C) for m in {v, t, f}
        C_v = (1.0 - out["pred_ent_v"]).clamp(0.0, 1.0)
        C_t = (1.0 - out["pred_ent_t"]).clamp(0.0, 1.0)
        C_f = (1.0 - out["pred_ent_fuse"]).clamp(0.0, 1.0)

        # 2. Cross-view jitter stability A_m = 1 - JS(P_m || P_m_jit)
        A_v = (1.0 - js_divergence(p_v, p_v_jit)).clamp(0.0, 1.0)
        A_t = (1.0 - js_divergence(p_t, p_t_jit)).clamp(0.0, 1.0)
        A_f = (1.0 - js_divergence(p_f, p_f_jit)).clamp(0.0, 1.0)

        # 3. Early-vs-late temporal interaction window consistency T_m
        T_v = (1.0 - js_divergence(p_v_e, p_v_l)).clamp(0.0, 1.0)
        T_t = (1.0 - js_divergence(p_t_e, p_t_l)).clamp(0.0, 1.0)
        T_f = (1.0 - js_divergence(p_f_e, p_f_l)).clamp(0.0, 1.0)

        # Unified multiplicative 3D reliability R_m = C_m * sqrt(A_m * T_m) in [0, 1] for all 3 streams.
        R_v = (C_v * torch.sqrt((A_v * T_v).clamp_min(1e-8))).clamp(0.0, 1.0)
        R_t = (C_t * torch.sqrt((A_t * T_t).clamp_min(1e-8))).clamp(0.0, 1.0)
        R_f = (C_f * torch.sqrt((A_f * T_f).clamp_min(1e-8))).clamp(0.0, 1.0)

        # Cross-modal divergence & conflict indicators
        cm_js = js_divergence(p_v, p_t)
        pred_v = p_v.argmax(dim=-1)
        pred_t = p_t.argmax(dim=-1)
        modal_conflict = (pred_v != pred_t).float()
        mean_temp_cons = 0.5 * (T_v + T_t)

        if use_cross_modal_reliability:
            # Unified squared-reliability soft fusion across unimodal + fused streams:
            #   - When modalities complement each other cleanly, R_f^2 dominates (no unimodal dilution)
            #   - When one modality degrades and hurts fusion, the intact unimodal R_m^2 rescues q
            p_f_avg = 0.65 * p_f + 0.35 * p_f_jit
            w_v = R_v.pow(2) + 1e-4
            w_t = R_t.pow(2) + 1e-4
            w_f = 2.0 * R_f.pow(2) + 1e-4
            raw_q = (
                w_v.unsqueeze(-1) * p_v
                + w_t.unsqueeze(-1) * p_t
                + w_f.unsqueeze(-1) * p_f_avg
            )
            q_tilde = raw_q / raw_q.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            # Measure calibrated confidence BEFORE temperature sharpening so rel_score has clean dynamic range
            q_tilde_conf, q_pred = q_tilde.max(dim=-1)
            q_sharp = q_tilde.clamp_min(1e-8).pow(1.0 / 0.65)
            q_soft = q_sharp / q_sharp.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            # Symmetric strong conflict rejection:
            # If both modalities have comparable reliability yet strongly disagree -> reject!
            comparable_rel = (R_v - R_t).abs() < self.asymmetry_gap
            severe_conflict = comparable_rel & (cm_js > self.conflict_js_thresh)

            # Sample reliability weight C_i in [0, 1]
            best_stream_rel = torch.maximum(R_f, torch.maximum(R_v, R_t))
            base_rel = 0.50 * best_stream_rel + 0.50 * q_tilde_conf
            conflict_penalty = torch.where(comparable_rel, 1.0 - 0.55 * cm_js, torch.ones_like(cm_js))
            rel_score = (base_rel * conflict_penalty).clamp(0.0, 1.0)

            selected = (rel_score >= reliability_threshold) & (~severe_conflict)
        else:
            # Standard fused argmax confidence (used by Naive Self-Train & Astro-Only Ablation-B)
            q_soft = p_f
            q_conf, q_pred = p_f.max(dim=-1)
            rel_score = q_conf
            selected = rel_score >= reliability_threshold

        # Safety floor ONLY when threshold is momentarily above all samples (skip if max score is noise)
        min_keep = max(8, int(0.05 * rel_score.numel()))
        if selected.sum().item() < min_keep and rel_score.max().item() > 0.35:
            k_min = min(max(12, int(0.08 * rel_score.numel())), rel_score.numel())
            topk_idx = torch.topk(rel_score, k=k_min).indices
            selected = torch.zeros_like(selected, dtype=torch.bool)
            selected[topk_idx] = True

        # Source-prior-aware per-class quota (prevents abnormal Prediction Collapse without forcing uniformity!)
        if use_prior_quota and selected.any():
            n_sel = int(selected.sum().item())
            prior_cpu = source_prior.detach().cpu()
            balanced_mask = torch.zeros_like(selected, dtype=torch.bool)
            for c in range(self.num_classes):
                c_idx = torch.where(selected & (q_pred == c))[0]
                if c_idx.numel() == 0:
                    continue
                cap = max(
                    self.min_per_class_cap,
                    int(round(self.prior_cap_mult * max(n_sel, 40) * float(prior_cpu[c].item()))),
                )
                if c_idx.numel() > cap:
                    keep = c_idx[torch.topk(rel_score[c_idx], k=cap).indices]
                    balanced_mask[keep] = True
                else:
                    balanced_mask[c_idx] = True
            selected = balanced_mask

        sample_weights = (rel_score * selected.float()).clamp(0.0, 1.0)

        return {
            "pseudo_labels": q_pred,
            "soft_targets": q_soft,
            "selected_mask": selected,
            "rel_score": rel_score,
            "sample_weights": sample_weights,
            "R_v": R_v,
            "R_t": R_t,
            "pred_v": pred_v,
            "pred_t": pred_t,
            "cm_js": cm_js,
            "modal_conflict": modal_conflict,
            "temp_cons": mean_temp_cons,
            "pred_ent_v": out["pred_ent_v"],
            "pred_ent_t": out["pred_ent_t"],
            "pred_ent_fuse": out["pred_ent_fuse"],
            "mod_weights": out["mod_weights"],
        }
