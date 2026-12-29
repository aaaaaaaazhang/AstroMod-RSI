"""Asynchronous Visuo-Tactile SNN with Lightweight Residual Adapters, Astrocyte Homeostasis & Reliability Fusion."""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lif_astrocyte import AstroLIFNode


def classification_entropy(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalized classification predictive entropy H(p) / log(C) in [0, 1].

    Explicitly measures classification uncertainty (distinct from SNN spike firing rate/variance).
    """
    probs = F.softmax(logits, dim=-1)
    ent = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
    max_ent = torch.log(torch.tensor(float(logits.size(-1)), device=logits.device, dtype=logits.dtype))
    return (ent / max_ent.clamp_min(eps)).clamp(0.0, 1.0)


class ResidualAdapter(nn.Module):
    """Lightweight bottleneck residual adapter updated during online test-time RSI."""

    def __init__(self, dim: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim)
        # Zero-init output projection ensures smooth identity start at Round 0
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(self.norm(x))))


class TemporalAlignEncoder(nn.Module):
    """Asynchronous temporal spiking encoder with frozen base projection + adaptable residual path."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        init_beta: float = 0.78,
        target_rate: float = 0.25,
        dropout: float = 0.15,
        enable_astrocyte: bool = True,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.temp_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=True
        )
        self.norm_pre_lif = nn.LayerNorm(hidden_dim)
        # Input-side lightweight adapter (zero-init) corrects domain shift BEFORE first LIF quantization
        self.pre_adapter = ResidualAdapter(hidden_dim, bottleneck=64)
        self.lif1 = AstroLIFNode(
            num_channels=hidden_dim,
            init_beta=init_beta,
            target_rate=target_rate,
            enable_astrocyte=enable_astrocyte,
        )
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        # Second-stage lightweight residual adapter before output spiking layer
        self.adapter = ResidualAdapter(hidden_dim, bottleneck=64)
        self.lif2 = AstroLIFNode(
            num_channels=hidden_dim,
            init_beta=min(init_beta + 0.08, 0.92),
            target_rate=target_rate,
            enable_astrocyte=enable_astrocyte,
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        update_astrocyte: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.proj(x_seq)
        h_conv = self.temp_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pre_adapter(self.norm_pre_lif(h + 0.5 * h_conv))

        spk1, st1 = self.lif1(h, update_astrocyte=update_astrocyte)
        h2 = self.adapter(self.norm2(self.fc2(spk1) + 0.25 * h))
        spk2, st2 = self.lif2(h2, update_astrocyte=update_astrocyte)

        stats = {
            "mean_rate": 0.5 * (st1["mean_rate"] + st2["mean_rate"]),
            "rate_var": 0.5 * (st1["rate_var"] + st2["rate_var"]),
            "homeo_loss": 0.5 * (st1["homeo_loss"] + st2["homeo_loss"]),
            "state_dev": 0.5 * (st1["state_dev"] + st2["state_dev"]),
            "plasticity_gate": 0.5 * (st1["plasticity_gate"] + st2["plasticity_gate"]),
        }
        return spk2, stats


class AsyncVisuoTactileSNN(nn.Module):
    """Dual-stream Visuo-Tactile SNN with Astrocyte Homeostasis, Neuromodulation Gating, and 3 Heads.

    Exposes:
      - Unimodal spiking readouts (`logits_v`, `logits_t`) + early/late temporal sub-window logits
        (`logits_v_early`, `logits_v_late`, `logits_t_early`, `logits_t_late`) for 3D reliability estimation.
      - Multimodal reliability-gated spiking readout (`logits_fuse`).
      - Source class prior buffer (`source_class_prior`) stored during source training so deployment-time
        anti-collapse monitoring remains strictly source-free (zero stored source samples).
    """

    def __init__(
        self,
        vis_dim: int,
        tac_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        target_rate: float = 0.25,
        dropout: float = 0.15,
        enable_astrocyte: bool = True,
        enable_neuromodulation: bool = True,
        entropy_gain: float = 3.5,
    ) -> None:
        super().__init__()
        self.vis_dim = vis_dim
        self.tac_dim = tac_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.enable_astrocyte = enable_astrocyte
        self.enable_neuromodulation = enable_neuromodulation
        self.entropy_gain = entropy_gain

        self.vis_encoder = TemporalAlignEncoder(
            in_dim=vis_dim, hidden_dim=hidden_dim, init_beta=0.80,
            target_rate=target_rate, dropout=dropout, enable_astrocyte=enable_astrocyte,
        )
        self.tac_encoder = TemporalAlignEncoder(
            in_dim=tac_dim, hidden_dim=hidden_dim, init_beta=0.68,
            target_rate=target_rate, dropout=dropout, enable_astrocyte=enable_astrocyte,
        )

        self.head_v = nn.Linear(hidden_dim, num_classes)
        self.head_t = nn.Linear(hidden_dim, num_classes)

        # Neuromodulatory cross-modal reliability gate network
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

        self.fuse_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.fuse_adapter = ResidualAdapter(hidden_dim, bottleneck=64)
        self.fuse_lif = AstroLIFNode(
            num_channels=hidden_dim, init_beta=0.75, target_rate=target_rate,
            enable_astrocyte=enable_astrocyte,
        )
        self.head_fuse = nn.Linear(hidden_dim, num_classes)

        # Outer-controller modality trust priors and source class prior (source-free deployment metadata)
        self.register_buffer("modality_prior", torch.tensor([0.5, 0.5]))
        self.register_buffer("source_class_prior", torch.full((num_classes,), 1.0 / num_classes))

    def set_modality_prior(self, prior_v: float, prior_t: float) -> None:
        total = max(prior_v + prior_t, 1e-6)
        with torch.no_grad():
            self.modality_prior[0] = prior_v / total
            self.modality_prior[1] = prior_t / total

    def set_source_class_prior(self, y_train: torch.Tensor) -> None:
        counts = torch.bincount(y_train.cpu(), minlength=self.num_classes).float().clamp_min(1.0)
        prior = counts / counts.sum()
        with torch.no_grad():
            self.source_class_prior.copy_(prior.to(self.source_class_prior.device))

    def get_astrocyte_nodes(self) -> List[AstroLIFNode]:
        return [
            self.vis_encoder.lif1,
            self.vis_encoder.lif2,
            self.tac_encoder.lif1,
            self.tac_encoder.lif2,
            self.fuse_lif,
        ]

    def get_global_astrocyte_gate(self) -> float:
        if not self.enable_astrocyte:
            return 1.0
        gates = [node.compute_plasticity_gate() for node in self.get_astrocyte_nodes()]
        return float(sum(gates) / max(len(gates), 1))

    def get_adaptable_parameters(self, scope: str = "fusion_adapter") -> List[Tuple[str, nn.Parameter]]:
        """Return parameters eligible for online RSI updates.

        scope='fusion_adapter' (recommended): freezes shallow input projections (proj/fc2) and
        adapts ONLY lightweight residual adapters, temporal alignment convs, LIF time constants,
        neuromodulation gate, fusion layer, and classification heads — preventing deep drift.
        """
        if scope == "full":
            return [(n, p) for n, p in self.named_parameters() if p.requires_grad]

        allow_tokens = (
            "adapter", "norm_pre_lif", "norm2", "proj.0",
            "temp_conv", "raw_beta",
            "gate_net", "fuse_proj", "fuse_lif",
            "head_fuse", "head_v", "head_t",
        )
        return [
            (n, p) for n, p in self.named_parameters()
            if p.requires_grad and any(tok in n for tok in allow_tokens)
        ]

    def forward(
        self,
        vis_seq: torch.Tensor,
        tac_seq: torch.Tensor,
        update_astrocyte: bool = True,
    ) -> Dict[str, torch.Tensor]:
        spk_v, st_v = self.vis_encoder(vis_seq, update_astrocyte=update_astrocyte)
        spk_t, st_t = self.tac_encoder(tac_seq, update_astrocyte=update_astrocyte)

        logits_v_t = self.head_v(spk_v)  # [B, T, C]
        logits_t_t = self.head_t(spk_t)  # [B, T, C]
        logits_v = logits_v_t.mean(dim=1)
        logits_t = logits_t_t.mean(dim=1)

        T = spk_v.size(1)
        mid = max(T // 2, 1)
        logits_v_early = logits_v_t[:, :mid, :].mean(dim=1)
        logits_v_late = logits_v_t[:, mid:, :].mean(dim=1)
        logits_t_early = logits_t_t[:, :mid, :].mean(dim=1)
        logits_t_late = logits_t_t[:, mid:, :].mean(dim=1)

        # Classification predictive entropy (uncertainty) vs. firing stability (temporal std)
        pred_ent_v = classification_entropy(logits_v)
        pred_ent_t = classification_entropy(logits_t)
        stab_v = spk_v.mean(dim=-1).std(dim=-1)
        stab_t = spk_t.mean(dim=-1).std(dim=-1)

        if self.enable_neuromodulation:
            gate_in = torch.cat(
                [
                    spk_v.mean(dim=1),
                    spk_t.mean(dim=1),
                    pred_ent_v.unsqueeze(-1),
                    pred_ent_t.unsqueeze(-1),
                    stab_v.unsqueeze(-1),
                    stab_t.unsqueeze(-1),
                ],
                dim=-1,
            )
            raw_gate = self.gate_net(gate_in)
            ent_vec = torch.stack([pred_ent_v, pred_ent_t], dim=-1)
            log_prior = torch.log(self.modality_prior.clamp_min(1e-4)).unsqueeze(0)
            mod_weights = F.softmax(raw_gate - self.entropy_gain * ent_vec + log_prior, dim=-1)
        else:
            mod_weights = torch.full(
                (vis_seq.size(0), 2), 0.5, device=vis_seq.device, dtype=vis_seq.dtype
            )

        g_v = mod_weights[:, 0].view(-1, 1, 1)
        g_t = mod_weights[:, 1].view(-1, 1, 1)

        fused_in = torch.cat([2.0 * g_v * spk_v, 2.0 * g_t * spk_t], dim=-1)
        fused_curr = self.fuse_adapter(self.fuse_proj(fused_in))
        spk_f, st_f = self.fuse_lif(fused_curr, update_astrocyte=update_astrocyte)
        logits_f_t = self.head_fuse(spk_f)
        logits_f_head = logits_f_t.mean(dim=1)

        logits_mod_blend = mod_weights[:, 0:1] * logits_v + mod_weights[:, 1:2] * logits_t
        logits_fuse = 0.65 * logits_f_head + 0.35 * logits_mod_blend

        logits_early = 0.65 * logits_f_t[:, :mid, :].mean(dim=1) + 0.35 * (
            mod_weights[:, 0:1] * logits_v_early + mod_weights[:, 1:2] * logits_t_early
        )
        logits_late = 0.65 * logits_f_t[:, mid:, :].mean(dim=1) + 0.35 * (
            mod_weights[:, 0:1] * logits_v_late + mod_weights[:, 1:2] * logits_t_late
        )

        homeo_loss = (st_v["homeo_loss"] + st_t["homeo_loss"] + st_f["homeo_loss"]) / 3.0
        mean_rate = (st_v["mean_rate"] + st_t["mean_rate"] + st_f["mean_rate"]) / 3.0
        rate_var = (st_v["rate_var"] + st_t["rate_var"] + st_f["rate_var"]) / 3.0
        state_dev = (st_v["state_dev"] + st_t["state_dev"] + st_f["state_dev"]) / 3.0
        plasticity_gate = (st_v["plasticity_gate"] + st_t["plasticity_gate"] + st_f["plasticity_gate"]) / 3.0

        return {
            "logits_fuse": logits_fuse,
            "logits_v": logits_v,
            "logits_t": logits_t,
            "logits_v_early": logits_v_early,
            "logits_v_late": logits_v_late,
            "logits_t_early": logits_t_early,
            "logits_t_late": logits_t_late,
            "logits_early": logits_early,
            "logits_late": logits_late,
            "pred_ent_v": pred_ent_v,
            "pred_ent_t": pred_ent_t,
            "pred_ent_fuse": classification_entropy(logits_fuse),
            "mod_weights": mod_weights,
            "spk_v": spk_v,
            "spk_t": spk_t,
            "spk_f": spk_f,
            "mean_rate": mean_rate,
            "rate_var": rate_var,
            "rate_v": st_v["mean_rate"],
            "rate_t": st_t["mean_rate"],
            "rate_f": st_f["mean_rate"],
            "homeo_loss": homeo_loss,
            "state_dev": state_dev,
            "plasticity_gate": plasticity_gate,
        }
