"""Multi-timescale LIF neuron with Astrocyte slow-state activity-change detection & homeostatic gating.

Notes on biological scope:
  Inspired by Astrocyte-Gated Multi-Timescale Plasticity (AGMP, Frontiers in Neuroscience, Jan 2026),
  this module implements an AstroMod variant suited for PyTorch surrogate-gradient BPTT:
    1. Fast neuronal dynamics (tau_m): learnable per-channel membrane decay beta_i + ATan surrogate.
    2. Slow astrocytic state (tau_a >> tau_m): tracks moving-average neural activity load phi_t:
         a_t = lambda_a * a_{t-1} + (1 - lambda_a) * phi_t
    3. Dual astrocytic regulation:
         (a) Firing-rate homeostasis: adaptive threshold V_th_i = V_0 + kappa_th * clip(a_ch_i - r*, -0.45, 0.45)
         (b) Activity-change plasticity gate: g_t = sigmoid(k_g * (|phi_t - a_t| - kappa_g))
             -> Suppresses drift in stable regimes; opens plasticity upon distribution shifts;
                gradually closes again as the slow state assimilates the new operational regime.
  Note: This is an AGMP-inspired gated surrogate-gradient mechanism (not a full biological e-prop
  four-factor eligibility-trace training algorithm).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


class ATanSurrogate(torch.autograd.Function):
    """Smooth arctangent surrogate gradient for Heaviside spike emission."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = 1.0 + (math.pi / 2.0 * alpha * x).pow(2)
        grad = (alpha / 2.0) / denom
        return grad_output * grad, None


def atan_spike(x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    return ATanSurrogate.apply(x, alpha)


class AstroLIFNode(nn.Module):
    """Multi-timescale LIF layer coupled with a slow-timescale astrocytic homeostatic & change gate."""

    def __init__(
        self,
        num_channels: int,
        init_beta: float = 0.75,
        v_threshold: float = 1.0,
        target_rate: float = 0.25,
        lambda_a: float = 0.96,
        astro_kappa_th: float = 0.42,
        gate_slope: float = 16.0,
        gate_center: float = 0.025,
        surrogate_alpha: float = 2.0,
        enable_astrocyte: bool = True,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.v_threshold = v_threshold
        self.target_rate = target_rate
        self.lambda_a = lambda_a
        self.astro_kappa_th = astro_kappa_th
        self.gate_slope = gate_slope
        self.gate_center = gate_center
        self.surrogate_alpha = surrogate_alpha
        self.enable_astrocyte = enable_astrocyte

        init_beta_c = min(max(init_beta, 0.05), 0.98)
        init_logit = math.log(init_beta_c / (1.0 - init_beta_c))
        self.raw_beta = nn.Parameter(torch.full((num_channels,), init_logit))

        # Slow-timescale astrocytic state per channel (firing rate) and scalar activity load a_t
        self.register_buffer("astro_rate_state", torch.full((num_channels,), target_rate))
        self.register_buffer("astro_load_state", torch.tensor(target_rate))
        self.register_buffer("last_activity_load", torch.tensor(target_rate))
        self.register_buffer("last_plasticity_gate", torch.tensor(0.5))

    def get_beta(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_beta).clamp(0.15, 0.97)

    def get_adaptive_threshold(self) -> torch.Tensor:
        if not self.enable_astrocyte:
            return torch.full_like(self.astro_rate_state, self.v_threshold)
        deviation = (self.astro_rate_state - self.target_rate).clamp(-0.45, 0.45)
        return (self.v_threshold + self.astro_kappa_th * deviation).clamp(0.45, 1.85)

    def compute_plasticity_gate(self) -> float:
        """Activity-change detection gate g_t = sigmoid(k_g * (|phi_t - a_t| - kappa_g)) in [0.25, 1.0]."""
        if not self.enable_astrocyte:
            return 1.0
        delta = float((self.last_activity_load - self.astro_load_state).abs().item())
        raw_g = 1.0 / (1.0 + math.exp(-self.gate_slope * (delta - self.gate_center)))
        # Bounded floor ensures non-zero adaptation while suppressing unnecessary drift when stable
        return float(0.25 + 0.75 * raw_g)

    def get_channel_stability_gate(self, sensitivity: float = 3.5) -> torch.Tensor:
        """Per-channel damping for neurons deviating far from homeostatic firing band."""
        if not self.enable_astrocyte:
            return torch.ones_like(self.astro_rate_state)
        diff = self.astro_rate_state - self.target_rate
        return torch.exp(-sensitivity * diff.pow(2)).clamp(0.20, 1.0)

    def forward(
        self,
        x_seq: torch.Tensor,
        update_astrocyte: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run multi-step LIF dynamics on x_seq [B, T, C]."""
        B, T, C = x_seq.shape
        beta = self.get_beta().view(1, C)
        v_th = self.get_adaptive_threshold().view(1, C)

        mem = torch.zeros(B, C, device=x_seq.device, dtype=x_seq.dtype)
        spike_list = []
        mem_abs_acc = torch.tensor(0.0, device=x_seq.device, dtype=x_seq.dtype)

        for t in range(T):
            mem = beta * mem + x_seq[:, t, :]
            mem_abs_acc = mem_abs_acc + mem.abs().mean()
            spk = atan_spike(mem - v_th, self.surrogate_alpha)
            mem = mem - spk * v_th
            spike_list.append(spk)

        spikes = torch.stack(spike_list, dim=1)  # [B, T, C]
        channel_rate = spikes.mean(dim=(0, 1))   # [C]
        mean_rate = channel_rate.mean()
        rate_var = channel_rate.var(unbiased=False)

        # Neural activity load phi_t combining spike rate and normalized membrane load
        mem_load = (mem_abs_acc / max(T, 1) / self.v_threshold).clamp(0.0, 2.0)
        activity_load = 0.75 * mean_rate + 0.25 * (0.5 * mem_load)

        with torch.no_grad():
            self.last_activity_load.copy_(activity_load.detach())
            g_val = self.compute_plasticity_gate()
            self.last_plasticity_gate.fill_(g_val)
            if update_astrocyte and self.training and self.enable_astrocyte:
                self.astro_rate_state.mul_(self.lambda_a).add_(
                    (1.0 - self.lambda_a) * channel_rate.detach()
                )
                self.astro_load_state.mul_(self.lambda_a).add_(
                    (1.0 - self.lambda_a) * activity_load.detach()
                )

        # Homeostatic loss: targets healthy mean rate AND penalizes extreme channel variance (dead/saturated)
        homeo_loss = (channel_rate - self.target_rate).pow(2).mean()
        stats = {
            "mean_rate": mean_rate,
            "rate_var": rate_var,
            "channel_rate": channel_rate,
            "homeo_loss": homeo_loss,
            "state_dev": (self.astro_rate_state - self.target_rate).abs().mean(),
            "plasticity_gate": self.last_plasticity_gate.clone(),
        }
        return spikes, stats
