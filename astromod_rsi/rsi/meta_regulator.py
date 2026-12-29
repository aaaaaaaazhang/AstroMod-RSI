"""6-Signal Outer-Loop Unsupervised Meta-Regulator (Weak Level-2 Rule-Based RSI Controller).

Inspired by SEAL's outer strategy control (implemented here as an auditable rule-based controller
without reinforcement learning). Observes strictly unlabeled macroscopic telemetry after each round:
  1. Cross-modal JS divergence D_JS(P_v || P_t)
  2. Temporal interaction consistency T_cons
  3. Prediction Collapse metrics relative to source prior: KL(p_bar || p_src) & max_class_share
  4. SNN firing-rate homeostasis: mean firing rate & channel firing-rate variance
  5. Parameter update drift norm ||theta_r - theta_{r-1}|| / ||theta_0||
  6. Functional drift from frozen source teacher: KL(P_{theta_0}(x) || P_{theta_r}(x))
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple


@dataclass
class MetaConfig:
    """Mutable outer-layer RSI strategy state H_r."""

    rel_threshold: float = 0.56
    lr: float = 6.0e-4
    prior_v: float = 0.50
    prior_t: float = 0.50
    anchor_kl_weight: float = 0.40
    prior_reg_weight: float = 0.30
    homeo_weight: float = 0.30
    cm_align_weight: float = 0.25


class AstroMetaRegulator:
    """6-signal unsupervised outer meta-controller with accept / tighten / rollback decisions."""

    def __init__(
        self,
        initial_cfg: MetaConfig,
        target_rate: float = 0.25,
        max_prior_kl: float = 0.65,
        max_anchor_kl: float = 1.45,
        max_class_share_limit: float = 0.45,
        enabled: bool = True,
    ) -> None:
        self.cfg = MetaConfig(**asdict(initial_cfg))
        self.target_rate = target_rate
        self.max_prior_kl = max_prior_kl
        self.max_anchor_kl = max_anchor_kl
        self.max_class_share_limit = max_class_share_limit
        self.enabled = enabled

        self.prev_js_div: float = 1.0
        self.prev_prior_kl: float = 0.0
        self.history: List[Dict] = []

    def check_safety_gate(
        self,
        round_idx: int,
        prior_kl: float,
        max_class_share: float,
        mean_firing_rate: float,
        firing_rate_var: float,
        anchor_kl: float,
    ) -> Tuple[bool, str]:
        """Accept or rollback an inner update using strictly unlabeled stability invariants."""
        if not self.enabled or round_idx == 0:
            return False, "accept"

        if prior_kl > self.max_prior_kl or max_class_share > self.max_class_share_limit:
            return True, f"prediction_collapse(prior_kl={prior_kl:.3f}, max_share={max_class_share:.2f})"
        if mean_firing_rate < 0.05 or mean_firing_rate > 0.58 or firing_rate_var > 0.14:
            return True, f"firing_rate_drift(mean={mean_firing_rate:.3f}, var={firing_rate_var:.3f})"
        if anchor_kl > self.max_anchor_kl:
            return True, f"teacher_drift(anchor_kl={anchor_kl:.3f})"
        return False, "accept"

    def step(
        self,
        round_idx: int,
        mean_js_div: float,
        mean_temp_cons: float,
        prior_kl: float,
        max_class_share: float,
        mean_pred_ent_v: float,
        mean_pred_ent_t: float,
        accept_ratio: float,
        mean_firing_rate: float,
        firing_rate_var: float,
        param_drift_norm: float,
        anchor_kl: float,
        astro_gate_mean: float,
        rolled_back: bool = False,
        gate_reason: str = "accept",
    ) -> Dict:
        """Update next-round strategy H_r -> H_{r+1} from 6-dimensional unlabeled telemetry."""
        actions: List[str] = []

        if self.enabled:
            kl_spike = (prior_kl - self.prev_prior_kl) > 0.12
            if rolled_back or kl_spike or anchor_kl > 0.85 * self.max_anchor_kl:
                # Defensive tightening: slow down lr, strengthen frozen-teacher & prior regularization
                self.cfg.lr = max(self.cfg.lr * 0.65, 1.2e-4)
                self.cfg.rel_threshold = min(self.cfg.rel_threshold + 0.04, 0.72)
                self.cfg.anchor_kl_weight = min(self.cfg.anchor_kl_weight * 1.40, 1.8)
                self.cfg.prior_reg_weight = min(self.cfg.prior_reg_weight * 1.35, 1.2)
                actions.append("defensive_tighten")
            else:
                # Self-paced curriculum threshold control calibrated to multiplicative R_m scale:
                # Gradually expand coverage into boundary samples while cross-modal stability holds
                js_healthy = (mean_js_div <= self.prev_js_div + 0.025)
                if accept_ratio < 0.85 and js_healthy and prior_kl < 0.14 and mean_temp_cons >= 0.70:
                    self.cfg.rel_threshold = max(self.cfg.rel_threshold - 0.025, 0.34)
                    actions.append("curriculum_relax")
                elif accept_ratio > 0.92 or mean_temp_cons < 0.60:
                    self.cfg.rel_threshold = min(self.cfg.rel_threshold + 0.03, 0.68)
                    actions.append("tighten_threshold")

                # Damp learning rate if parameter step norm was large; otherwise gentle cosine decay
                if param_drift_norm > 0.08:
                    self.cfg.lr = max(self.cfg.lr * 0.80, 1.8e-4)
                    actions.append("damp_param_drift")
                else:
                    self.cfg.lr = max(self.cfg.lr * 0.93, 2.0e-4)

            # Gentle global modality prior nudge (bounded in [0.38, 0.62] to avoid overriding per-sample gating!)
            ent_gap = mean_pred_ent_v - mean_pred_ent_t  # >0 => visual more uncertain than tactile
            if abs(ent_gap) > 0.05:
                target_t = min(max(0.50 + 0.40 * ent_gap, 0.38), 0.62)
                target_v = 1.0 - target_t
                self.cfg.prior_v = 0.65 * self.cfg.prior_v + 0.35 * target_v
                self.cfg.prior_t = 1.0 - self.cfg.prior_v
                actions.append(f"prior(v={self.cfg.prior_v:.2f},t={self.cfg.prior_t:.2f})")

            # Firing-rate homeostasis stress response (mean drift OR excessive channel variance)
            if abs(mean_firing_rate - self.target_rate) > 0.07 or firing_rate_var > 0.07:
                self.cfg.homeo_weight = min(self.cfg.homeo_weight * 1.35, 1.5)
                actions.append("boost_homeostasis")

        if not rolled_back:
            self.prev_js_div = mean_js_div
            self.prev_prior_kl = prior_kl

        record = {
            "round": round_idx,
            "rolled_back": rolled_back,
            "gate_reason": gate_reason,
            "actions": actions,
            "telemetry": {
                "mean_js_div": round(mean_js_div, 4),
                "mean_temp_cons": round(mean_temp_cons, 4),
                "prior_kl": round(prior_kl, 4),
                "max_class_share": round(max_class_share, 4),
                "mean_pred_ent_v": round(mean_pred_ent_v, 4),
                "mean_pred_ent_t": round(mean_pred_ent_t, 4),
                "accept_ratio": round(accept_ratio, 4),
                "mean_firing_rate": round(mean_firing_rate, 4),
                "firing_rate_var": round(firing_rate_var, 4),
                "param_drift_norm": round(param_drift_norm, 4),
                "anchor_kl": round(anchor_kl, 4),
                "astro_gate_mean": round(astro_gate_mean, 4),
            },
            "next_cfg": asdict(self.cfg),
        }
        self.history.append(record)
        return record
