"""Publication-grade 300 DPI plotting utilities for AstroMod-RSI (7-method H1-H4 causal matrix)."""
from __future__ import annotations

import pathlib
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_STYLE = {
    "static_snn": ("Static-SNN (B0)", "#64748B", "--", "o"),
    "naive_self_train": ("Naive Self-Train (B1)", "#DC2626", "-.", "x"),
    "compute_matched_tta": ("Multi-View TTA (B2)", "#D97706", ":", "s"),
    "ablation_cm_only": ("CM-Only (Abl-A: H1)", "#2563EB", "--", "^"),
    "ablation_astro_only": ("Astro-Only (Abl-B: H2)", "#9333EA", "-.", "v"),
    "ablation_cm_astro": ("CM+Astro Fixed (Abl-C: H3)", "#0891B2", "--", "P"),
    "astromod_rsi": ("AstroMod-RSI (Full: H4)", "#0F766E", "-", "D"),
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9.8,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.4,
        "figure.dpi": 300,
    })


def _extract_curve(agg_rounds: List[Dict], split: str, metric: str):
    xs = np.array([r["round"] for r in agg_rounds], dtype=float)
    means = np.array([r[split][metric]["mean"] for r in agg_rounds], dtype=float)
    stds = np.array([r[split][metric]["std"] for r in agg_rounds], dtype=float)
    return xs, means, stds


def _extract_top_curve(agg_rounds: List[Dict], key: str):
    xs = np.array([r["round"] for r in agg_rounds], dtype=float)
    means = np.array([r[key]["mean"] for r in agg_rounds], dtype=float)
    stds = np.array([r[key]["std"] for r in agg_rounds], dtype=float)
    return xs, means, stds


def generate_all_figures(summary: Dict, out_dir: pathlib.Path) -> List[pathlib.Path]:
    """Generate 4 publication-grade 300 DPI PNG figures testing H1-H4 and 4 degradation audits."""
    _setup_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[pathlib.Path] = []

    methods_agg = summary["methods"]
    dataset_title = summary.get("dataset_name", "Visuo-Tactile SNN")
    class_names = summary.get("class_names", [f"C{i}" for i in range(18)])

    # ------------------------------------------------------------------
    # Fig 1: OOD Hold-Out Generalization & Old-Domain Forgetting Curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    for m_key, (label, col, ls, mk) in METHOD_STYLE.items():
        if m_key not in methods_agg:
            continue
        rounds = methods_agg[m_key]["rounds"]
        lw = 2.6 if m_key == "astromod_rsi" else 1.75
        ms = 5.4 if m_key == "astromod_rsi" else 4.0

        xs, mh, sh = _extract_curve(rounds, "holdout", "acc")
        axes[0].plot(xs, mh * 100, label=label, color=col, linestyle=ls, marker=mk, lw=lw, markersize=ms)
        axes[0].fill_between(xs, (mh - sh) * 100, (mh + sh) * 100, color=col, alpha=0.10)

        xs, mr, sr = _extract_curve(rounds, "source_retention", "acc")
        axes[1].plot(xs, mr * 100, label=label, color=col, linestyle=ls, marker=mk, lw=lw, markersize=ms)
        axes[1].fill_between(xs, (mr - sr) * 100, (mr + sr) * 100, color=col, alpha=0.10)

    axes[0].set_title("(a) 留出 OOD 准确率演化", fontweight="bold")
    axes[0].set_xlabel("自主 RSI 迭代轮次 (Round)")
    axes[0].set_ylabel("留出 OOD 准确率 (%)")
    axes[1].set_title("(b) 源域保持准确率演化", fontweight="bold")
    axes[1].set_xlabel("自主 RSI 迭代轮次 (Round)")
    axes[1].set_ylabel("源域保持准确率 (%)")

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"复合动态偏移下七组方法的逐轮演化对比 — {dataset_title}", fontsize=12.2, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    p1 = out_dir / "fig1_rsi_evolution.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Fig 2: 4-Panel Mechanistic Diagnostics (Pseudo Precision / Prediction Collapse / ECE / Homeostasis)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0))
    diag_methods = ["naive_self_train", "ablation_cm_only", "ablation_astro_only", "ablation_cm_astro", "astromod_rsi"]
    for m_key in diag_methods:
        if m_key not in methods_agg:
            continue
        label, col, ls, mk = METHOD_STYLE[m_key]
        rounds = methods_agg[m_key]["rounds"]
        lw = 2.5 if m_key == "astromod_rsi" else 1.7

        # (a) Pseudo-label precision (Round 1..R, tests H1 directly!)
        xs, mp, sp = _extract_top_curve(rounds[1:], "pseudo_precision")
        axes[0, 0].plot(xs, mp * 100, label=label, color=col, linestyle=ls, marker=mk, lw=lw, markersize=4.5)
        axes[0, 0].fill_between(xs, (mp - sp) * 100, (mp + sp) * 100, color=col, alpha=0.10)

        # (b) Prediction Collapse monitor: KL(p_bar || p_src) (lower = healthier alignment to source prior)
        xs_all, mkl, skl = _extract_curve(rounds, "holdout", "prior_kl")
        axes[0, 1].plot(xs_all, mkl, label=label, color=col, linestyle=ls, marker=mk, lw=lw, markersize=4.5)
        axes[0, 1].fill_between(xs_all, np.maximum(mkl - skl, 0), mkl + skl, color=col, alpha=0.10)

        # (c) Confidence Calibration: Expected Calibration Error (ECE, lower = better)
        _, mece, sece = _extract_curve(rounds, "holdout", "ece")
        axes[1, 0].plot(xs_all, mece, label=label, color=col, linestyle=ls, marker=mk, lw=lw, markersize=4.5)
        axes[1, 0].fill_between(xs_all, np.maximum(mece - sece, 0), mece + sece, color=col, alpha=0.10)

        # (d) SNN Firing-Rate Homeostasis (Mean Rate + target band)
        _, mfr, sfr = _extract_curve(rounds, "holdout", "mean_firing_rate")
        axes[1, 1].plot(xs_all, mfr, label=label, color=col, linestyle=ls, marker=mk, lw=lw, markersize=4.5)
        axes[1, 1].fill_between(xs_all, mfr - sfr, mfr + sfr, color=col, alpha=0.10)

    axes[1, 1].axhline(0.25, color="#1E293B", linestyle=":", lw=1.4)
    axes[1, 1].axhspan(0.20, 0.30, color="#10B981", alpha=0.08)

    axes[0, 0].set_title("(a) 伪标签筛选精确率（事后审计）", fontweight="bold")
    axes[0, 0].set_xlabel("RSI 轮次"); axes[0, 0].set_ylabel("伪标签精确率 (%)")
    axes[0, 1].set_title(r"(b) 预测类别集中与先验偏离 $D_{\mathrm{KL}}(\bar{p}\,\|\,p_{\mathrm{src}})$（越低越稳）", fontweight="bold")
    axes[0, 1].set_xlabel("RSI 轮次"); axes[0, 1].set_ylabel("相对源域先验 KL 偏离")
    axes[1, 0].set_title("(c) 期望校准误差 ECE（越低越好）", fontweight="bold")
    axes[1, 0].set_xlabel("RSI 轮次"); axes[1, 0].set_ylabel("Expected Calibration Error (ECE)")
    axes[1, 1].set_title("(d) SNN 平均脉冲发放率（目标带 r*=0.25）", fontweight="bold")
    axes[1, 1].set_xlabel("RSI 轮次"); axes[1, 1].set_ylabel("平均脉冲发放率")

    h0, l0 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower center", ncol=5, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("四维内部退化诊断：伪标签精确率、预测分布偏离、校准误差与平均发放率", fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    p2 = out_dir / "fig2_diagnostics_audit.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # Fig 3: 7-Method H1-H4 Causal Ablation Bar Chart
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ordered_keys = [k for k in METHOD_STYLE.keys() if k in methods_agg]
    short_labels = [METHOD_STYLE[k][0].replace(" (", "\n(") for k in ordered_keys]
    x = np.arange(len(ordered_keys))
    w = 0.25

    hld_acc = [methods_agg[k]["rounds"][-1]["holdout"]["acc"]["mean"] * 100 for k in ordered_keys]
    hld_acc_s = [methods_agg[k]["rounds"][-1]["holdout"]["acc"]["std"] * 100 for k in ordered_keys]
    hld_f1 = [methods_agg[k]["rounds"][-1]["holdout"]["macro_f1"]["mean"] * 100 for k in ordered_keys]
    hld_f1_s = [methods_agg[k]["rounds"][-1]["holdout"]["macro_f1"]["std"] * 100 for k in ordered_keys]
    ret_acc = [methods_agg[k]["rounds"][-1]["source_retention"]["acc"]["mean"] * 100 for k in ordered_keys]
    ret_acc_s = [methods_agg[k]["rounds"][-1]["source_retention"]["acc"]["std"] * 100 for k in ordered_keys]

    b1 = ax.bar(x - w, hld_acc, w, yerr=hld_acc_s, capsize=3.2, label="留出 OOD 准确率 (%)", color="#0F766E", alpha=0.92)
    b2 = ax.bar(x, hld_f1, w, yerr=hld_f1_s, capsize=3.2, label="留出 OOD Macro-F1 (%)", color="#2563EB", alpha=0.88)
    b3 = ax.bar(x + w, ret_acc, w, yerr=ret_acc_s, capsize=3.2, label="源域保持准确率 (%)", color="#94A3B8", alpha=0.90)

    for bars, errs in ((b1, hld_acc_s), (b2, hld_f1_s), (b3, ret_acc_s)):
        for bar, err in zip(bars, errs):
            hv = bar.get_height()
            ax.annotate(f"{hv:.1f}", (bar.get_x() + bar.get_width() / 2, hv + err + 1.2),
                        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.3)
    ax.set_ylabel("指标得分 (%)")
    top_y = max(h + e for h, e in zip(hld_acc + hld_f1 + ret_acc, hld_acc_s + hld_f1_s + ret_acc_s))
    ax.set_ylim(0, min(118, max(top_y + 11, 112)))
    ax.set_title(f"终轮七组方法综合对比（均值 ± 标准差）— {dataset_title}", fontweight="bold", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    fig.tight_layout()
    p3 = out_dir / "fig3_ablation_h1_h4.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # Fig 4: Microscopic Case Study + Astrocyte Gate & Modality Weight Trajectory
    # ------------------------------------------------------------------
    cs = summary.get("case_study")
    if cs is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
        t_steps = np.arange(1, len(cs["before"]["spk_v_prof"]) + 1)
        true_name = class_names[cs["true_label"]] if cs["true_label"] < len(class_names) else str(cs["true_label"])
        pred0_name = class_names[cs["before"]["pred"]] if cs["before"]["pred"] < len(class_names) else str(cs["before"]["pred"])
        predR_name = class_names[cs["after"]["pred"]] if cs["after"]["pred"] < len(class_names) else str(cs["after"]["pred"])

        for ax, stage_key, title_str in [
            (axes[0], "before", f"(a) RSI 第 0 轮（误判：{pred0_name}，真实：{true_name}）"),
            (axes[1], "after", f"(b) RSI 最终轮（纠偏：{predR_name}，真实：{true_name}）"),
        ]:
            st = cs[stage_key]
            ax.plot(t_steps, st["spk_v_prof"], label=f"视觉脉冲率 (H_v={st['pred_ent_v']:.2f}, g_v={st['mod_v']:.2f})",
                    color="#2563EB", marker="o", lw=2.2)
            ax.plot(t_steps, st["spk_t_prof"], label=f"触觉脉冲率 (H_t={st['pred_ent_t']:.2f}, g_t={st['mod_t']:.2f})",
                    color="#0F766E", marker="D", lw=2.2)
            ax.plot(t_steps, st["spk_f_prof"], label=f"融合层脉冲率 (Conf={st['conf']:.2f})",
                    color="#7C3AED", marker="^", linestyle="--", lw=2.0)
            ax.axhspan(0.18, 0.32, color="#10B981", alpha=0.08, label="星形胶质稳态带")
            ax.set_title(title_str, fontweight="bold", fontsize=10.2)
            ax.set_xlabel("动态交互时间步 t（接触 → 按压 → 滑动）")
            ax.set_ylabel("通道平均脉冲发放率")
            ax.set_xticks(t_steps)
            ax.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

        fig.suptitle(
            f"典型样本分析：未见留出样本适应前后变化（前 256 例中共 {cs['num_flipped_correct']} 例由误判转为正确）",
            fontsize=11.6, fontweight="bold", y=1.01,
        )
        fig.tight_layout()
        p4 = out_dir / "fig4_micro_case_study.png"
        fig.savefig(p4, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4)

    return saved
