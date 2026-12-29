"""Main multi-seed RSI experiment suite for AstroMod-RSI (7-method H1-H4 causal factorial matrix).

Supports:
  - Built-in zero-download 18-class DVTS-Bench (`--dataset synthetic`)
  - Real Touch-and-Go Strict V1 cached features (`--dataset touch_and_go`)
  - Five operational domain-shift regimes:
      dynamic_shift | visual_shift | tactile_shift | async_shift | natural_shift
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time
from typing import Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from astromod_rsi.data.synthetic_dvts import generate_dvts_benchmark
from astromod_rsi.data.touch_and_go import load_cached_touch_and_go
from astromod_rsi.rsi.loop import ALL_METHODS, run_rsi_method, train_source_model
from astromod_rsi.utils.plotting import METHOD_STYLE, generate_all_figures
from astromod_rsi.utils.seed import select_device, set_global_seed


SPLIT_METRIC_KEYS = (
    "acc",
    "macro_f1",
    "ece",
    "err_high_conf_rate",
    "marginal_entropy",
    "prior_kl",
    "max_class_share",
    "active_classes",
    "mean_pred_ent_v",
    "mean_pred_ent_t",
    "mean_pred_ent_fuse",
    "mean_js_div",
    "modal_conflict_rate",
    "false_consensus_rate",
    "consensus_error_given_agree",
    "mod_weight_v",
    "mod_weight_t",
    "mean_firing_rate",
    "firing_rate_var",
    "anchor_kl",
)

ROUND_SCALAR_KEYS = (
    "accept_ratio",
    "pseudo_precision",
    "mean_temp_cons",
    "param_drift_norm",
    "astro_gate_mean",
)


def aggregate_runs(per_seed_results: Dict[str, List[Dict]], rounds: int) -> Dict:
    """Aggregate mean and std across random seeds for every method and round."""
    agg_methods: Dict = {}
    splits = ("adapt", "holdout", "source_retention")

    for method, runs in per_seed_results.items():
        agg_rounds = []
        for r_idx in range(rounds + 1):
            r_entry: Dict = {"round": r_idx}
            for sp in splits:
                r_entry[sp] = {}
                for mk in SPLIT_METRIC_KEYS:
                    vals = [run["rounds"][r_idx][sp][mk] for run in runs]
                    r_entry[sp][mk] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals)),
                    }
            for sk in ROUND_SCALAR_KEYS:
                vals = [run["rounds"][r_idx].get(sk, 0.0) for run in runs]
                r_entry[sk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            r_entry["rollback_count"] = int(
                sum(1 for run in runs if run["rounds"][r_idx].get("rolled_back", False))
            )
            agg_rounds.append(r_entry)

        delta_hld = [
            run["rounds"][-1]["holdout"]["acc"] - run["rounds"][0]["holdout"]["acc"]
            for run in runs
        ]
        forget_drop = [
            run["rounds"][0]["source_retention"]["acc"] - run["rounds"][-1]["source_retention"]["acc"]
            for run in runs
        ]
        pseudo_prec_seeds = [
            float(np.mean([run["rounds"][r].get("pseudo_precision", 0.0) for r in range(1, rounds + 1)]))
            for run in runs
        ]
        accept_ratio_seeds = [
            float(np.mean([run["rounds"][r].get("accept_ratio", 0.0) for r in range(1, rounds + 1)]))
            for run in runs
        ]
        total_rollbacks = int(
            sum(
                1
                for run in runs
                for r in range(1, rounds + 1)
                if run["rounds"][r].get("rolled_back", False)
            )
        )

        agg_methods[method] = {
            "rounds": agg_rounds,
            "final_holdout_acc": agg_rounds[-1]["holdout"]["acc"],
            "delta_holdout_acc": {"mean": float(np.mean(delta_hld)), "std": float(np.std(delta_hld))},
            "final_adapt_acc": agg_rounds[-1]["adapt"]["acc"],
            "final_holdout_f1": agg_rounds[-1]["holdout"]["macro_f1"],
            "final_source_retention": agg_rounds[-1]["source_retention"]["acc"],
            "forgetting_drop": {"mean": float(np.mean(forget_drop)), "std": float(np.std(forget_drop))},
            "final_ece": agg_rounds[-1]["holdout"]["ece"],
            "final_err_high_conf": agg_rounds[-1]["holdout"]["err_high_conf_rate"],
            "final_marginal_entropy": agg_rounds[-1]["holdout"]["marginal_entropy"],
            "final_prior_kl": agg_rounds[-1]["holdout"]["prior_kl"],
            "final_max_class_share": agg_rounds[-1]["holdout"]["max_class_share"],
            "final_js_div": agg_rounds[-1]["holdout"]["mean_js_div"],
            "final_modal_conflict": agg_rounds[-1]["holdout"]["modal_conflict_rate"],
            "final_false_consensus": agg_rounds[-1]["holdout"]["false_consensus_rate"],
            "final_consensus_err_given_agree": agg_rounds[-1]["holdout"]["consensus_error_given_agree"],
            "final_firing_rate": agg_rounds[-1]["holdout"]["mean_firing_rate"],
            "final_firing_rate_var": agg_rounds[-1]["holdout"]["firing_rate_var"],
            "final_anchor_kl": agg_rounds[-1]["holdout"]["anchor_kl"],
            "mean_pseudo_precision": {
                "mean": float(np.mean(pseudo_prec_seeds)),
                "std": float(np.std(pseudo_prec_seeds)),
            },
            "mean_accept_ratio": {
                "mean": float(np.mean(accept_ratio_seeds)),
                "std": float(np.std(accept_ratio_seeds)),
            },
            "total_rollbacks": total_rollbacks,
            "per_seed_final_holdout_acc": [
                round(run["rounds"][-1]["holdout"]["acc"] * 100.0, 2) for run in runs
            ],
            "per_seed_delta_holdout_acc": [round(d * 100.0, 2) for d in delta_hld],
        }

    return agg_methods


def export_csv_table(summary: Dict, csv_path: pathlib.Path) -> None:
    headers = [
        "method", "display_name",
        "holdout_acc_r0_mean", "holdout_acc_final_mean", "holdout_acc_final_std",
        "delta_holdout_acc_mean", "holdout_f1_final_mean", "holdout_f1_final_std",
        "source_retention_final_mean", "forgetting_drop_mean",
        "pseudo_precision_mean", "false_consensus_final_mean", "modal_conflict_final_mean",
        "ece_final_mean", "err_high_conf_final_mean",
        "prior_kl_final_mean", "max_class_share_final_mean",
        "firing_rate_final_mean", "firing_rate_var_final_mean",
        "anchor_kl_final_mean", "total_rollbacks",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for m_key in ALL_METHODS:
            if m_key not in summary["methods"]:
                continue
            m = summary["methods"][m_key]
            r0 = m["rounds"][0]["holdout"]["acc"]["mean"]
            writer.writerow([
                m_key,
                METHOD_STYLE[m_key][0],
                round(r0 * 100, 2),
                round(m["final_holdout_acc"]["mean"] * 100, 2),
                round(m["final_holdout_acc"]["std"] * 100, 2),
                round(m["delta_holdout_acc"]["mean"] * 100, 2),
                round(m["final_holdout_f1"]["mean"] * 100, 2),
                round(m["final_holdout_f1"]["std"] * 100, 2),
                round(m["final_source_retention"]["mean"] * 100, 2),
                round(m["forgetting_drop"]["mean"] * 100, 2),
                round(m["mean_pseudo_precision"]["mean"] * 100, 2),
                round(m["final_false_consensus"]["mean"] * 100, 2),
                round(m["final_modal_conflict"]["mean"] * 100, 2),
                round(m["final_ece"]["mean"], 4),
                round(m["final_err_high_conf"]["mean"] * 100, 2),
                round(m["final_prior_kl"]["mean"], 4),
                round(m["final_max_class_share"]["mean"] * 100, 2),
                round(m["final_firing_rate"]["mean"], 4),
                round(m["final_firing_rate_var"]["mean"], 4),
                round(m["final_anchor_kl"]["mean"], 4),
                m["total_rollbacks"],
            ])


def print_summary_table(summary: Dict) -> None:
    print("\n" + "=" * 144)
    print(f"ASTROMOD-RSI SUMMARY: {summary['dataset_name']} | Seeds={summary['seeds']} | Rounds={summary['rounds']}")
    print("=" * 144)
    print(
        f"{'Method':<27} | {'Holdout Acc (%)':>15} | {'Delta':>7} | {'MacroF1':>7} | "
        f"{'SrcRet':>7} | {'P-Prec':>7} | {'F-Cons':>7} | {'ECE':>6} | {'PriorKL':>7} | {'MaxShr':>6} | {'Rate(Var)':>13}"
    )
    print("-" * 144)
    for m_key in ALL_METHODS:
        if m_key not in summary["methods"]:
            continue
        m = summary["methods"][m_key]
        label = METHOD_STYLE[m_key][0]
        ha = f"{m['final_holdout_acc']['mean']*100:5.2f}±{m['final_holdout_acc']['std']*100:4.2f}"
        da = f"{m['delta_holdout_acc']['mean']*100:+6.2f}"
        f1 = f"{m['final_holdout_f1']['mean']*100:6.2f}"
        sr = f"{m['final_source_retention']['mean']*100:6.2f}"
        pp = f"{m['mean_pseudo_precision']['mean']*100:6.2f}" if m["mean_pseudo_precision"]["mean"] > 0 else "   N/A"
        fc = f"{m['final_false_consensus']['mean']*100:6.2f}"
        ec = f"{m['final_ece']['mean']:6.3f}"
        pk = f"{m['final_prior_kl']['mean']:7.3f}"
        ms = f"{m['final_max_class_share']['mean']*100:5.1f}%"
        fr = f"{m['final_firing_rate']['mean']:.3f}({m['final_firing_rate_var']['mean']:.3f})"
        print(
            f"{label:<27} | {ha:>15} | {da:>7} | {f1:>7} | "
            f"{sr:>7} | {pp:>7} | {fc:>7} | {ec:>6} | {pk:>7} | {ms:>6} | {fr:>13}"
        )
    print("=" * 144 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AstroMod-RSI 7-method causal RSI experiments")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "touch_and_go"])
    parser.add_argument("--cache", type=str, default=str(ROOT / "cache" / "touch_and_go_strict_v1_T6.pt"))
    parser.add_argument(
        "--regime",
        type=str,
        default="dynamic_shift",
        choices=["dynamic_shift", "visual_shift", "tactile_shift", "async_shift", "natural_shift"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1024, 2026])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--source-epochs", type=int, default=26)
    parser.add_argument("--inner-epochs", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    device = select_device(args.device)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (ROOT / "results" / f"{args.dataset}_{args.regime}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Run] Device={device} | Dataset={args.dataset} | Regime={args.regime} | Seeds={args.seeds} | Out={out_dir}")

    t_start = time.time()
    per_seed_results: Dict[str, List[Dict]] = {m: [] for m in ALL_METHODS}
    sample_meta_history = None
    sample_case_study = None
    dataset_name = ""
    class_names: List[str] = []
    data_meta: Dict = {}

    for s_idx, seed in enumerate(args.seeds):
        print(f"\n--- Seed {seed} ({s_idx + 1}/{len(args.seeds)}) ---")
        set_global_seed(seed)

        if args.dataset == "touch_and_go":
            bundle = load_cached_touch_and_go(pathlib.Path(args.cache), regime=args.regime, seed=seed)
        else:
            bundle = generate_dvts_benchmark(regime=args.regime, seed=seed)

        dataset_name = bundle["dataset_name"]
        class_names = bundle["class_names"]
        data_meta = bundle["meta"]
        num_classes = bundle["num_classes"]

        vis_tr, tac_tr, y_tr = bundle["source_train"]
        vis_va, tac_va, y_va = bundle["source_val"]
        splits = {
            "source_val": bundle["source_val"],
            "target_adapt": bundle["target_adapt"],
            "target_holdout": bundle["target_holdout"],
        }

        print(f"  Training base source Visuo-Tactile SNN (n_train={len(y_tr)}, classes={num_classes})...")
        base_model, val_m = train_source_model(
            vis_tr, tac_tr, y_tr, vis_va, tac_va, y_va,
            num_classes=num_classes,
            device=device,
            hidden_dim=args.hidden_dim,
            epochs=args.source_epochs,
        )
        print(
            f"  Base SNN source val -> acc={val_m['acc']*100:.2f}%, F1={val_m['macro_f1']*100:.2f}%, "
            f"ECE={val_m['ece']:.3f}, rate={val_m['mean_firing_rate']:.3f} (var={val_m['firing_rate_var']:.4f})"
        )

        for method in ALL_METHODS:
            set_global_seed(seed + 7)
            capture_cs = (s_idx == 0 and method == "astromod_rsi")
            res = run_rsi_method(
                method=method,
                base_model=base_model,
                splits=splits,
                num_classes=num_classes,
                device=device,
                rounds=args.rounds,
                inner_epochs=args.inner_epochs,
                capture_case_study=capture_cs,
            )
            per_seed_results[method].append(res)
            r0_h = res["rounds"][0]["holdout"]["acc"] * 100
            rf_h = res["rounds"][-1]["holdout"]["acc"] * 100
            rf_s = res["rounds"][-1]["source_retention"]["acc"] * 100
            rf_kl = res["rounds"][-1]["holdout"]["prior_kl"]
            rf_ece = res["rounds"][-1]["holdout"]["ece"]
            p_prec = float(np.mean([res["rounds"][r].get("pseudo_precision", 0.0) for r in range(1, args.rounds + 1)])) * 100
            print(
                f"    [{method:<20}] Holdout: {r0_h:5.2f}%->{rf_h:5.2f}% ({rf_h-r0_h:+5.2f}%) | "
                f"SrcRet: {rf_s:5.2f}% | P-Prec: {p_prec:5.1f}% | ECE: {rf_ece:.3f} | PriorKL: {rf_kl:.3f}"
            )

            if capture_cs:
                sample_meta_history = res["meta_history"]
                sample_case_study = res["case_study"]

    agg_methods = aggregate_runs(per_seed_results, args.rounds)
    summary = {
        "framework": "AstroMod-RSI v2.0",
        "dataset": args.dataset,
        "dataset_name": dataset_name,
        "regime": args.regime,
        "seeds": args.seeds,
        "rounds": args.rounds,
        "elapsed_sec": round(time.time() - t_start, 2),
        "class_names": class_names,
        "data_meta": data_meta,
        "methods": agg_methods,
        "meta_history_seed0": sample_meta_history,
        "case_study": sample_case_study,
    }

    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    export_csv_table(summary, out_dir / "metrics_table.csv")
    figs = generate_all_figures(summary, out_dir / "figures")
    print_summary_table(summary)
    print(f"[Saved] JSON: {out_dir / 'metrics_summary.json'}")
    print(f"[Saved] CSV : {out_dir / 'metrics_table.csv'}")
    print(f"[Saved] Figs: {[p.name for p in figs]}")


if __name__ == "__main__":
    main()
