#!/usr/bin/env python3
"""
High-Throughput Swarm Evaluation Suite across ALL 21,383 Scenarios in downloaded_scenarios/

Evaluates epoch 100 trained model checkpoint across the entire dataset of 21,383 scenarios
by importing inference.py's run_inference_engine DIRECTLY:
 - Easy Case (0 coastlines / open sea): ~8,191 scenarios
 - Medium Case (1-10 coastlines): ~5,329 scenarios
 - Complex Case (>10 coastlines): ~7,863 scenarios

Features:
 - Ultra-fast XML pre-categorization
 - GPU-accelerated continuous inference via direct inference.py import
 - Early stopping when ego ship arrives within arrival_dist <= 200m of the far goal (matching inference.py line 522)
 - Periodic checkpoint saving (every 200 scenarios) with automatic resume support
 - High-resolution publication plots with 6 requested goal distance bins:
    1. Less than 10m (<10m)
    2. 10m to 50m (10-50m)
    3. 50m to 100m (50-100m)
    4. 100m to 150m (100-150m)
    5. 150m to 200m (150-200m)
    6. More than 200m (>200m)
"""

import os
import sys
import glob
import random
import json
import argparse
import time
import numpy as np
import torch

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Restore standard unbuffered stdout printing
_stdout = sys.__stdout__
def std_print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    msg = sep.join(map(str, args))
    _stdout.write(msg + end)
    _stdout.flush()

import builtins
builtins.print = std_print

from model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler
from utils import ZScoreNormalizer
from inference import run_inference_engine
from evaluation_contract import (
    build_evaluation_metadata,
    checkpoint_model_kwargs,
    evaluation_source_files,
    load_checkpoint_file,
    load_compatible_cache,
    load_model_weights,
    normalize_inference_result,
    processing_records,
    save_results_with_metadata,
    seed_evaluation,
    summarize_records,
    validate_case_records,
)


def load_model(checkpoint_path, device, use_ema=False, allow_legacy=False):
    checkpoint = load_checkpoint_file(
        checkpoint_path, device=device, allow_legacy=allow_legacy
    )
    config = DpVlaConfig(
        with_encoder=False,
        hidden_size=512,
        depth=6,
        num_heads=8,
        num_actions=15,
        dim_action=4,
        dim_y=12,
        dim_goal=2,
        model_type="x_start",
        kinematic_type="diff",
    )
    config = DpVlaConfig(**checkpoint_model_kwargs(checkpoint, dict(config.__dict__)))
    model = DpVlaModel(config).to(device)

    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
    ).to(device)

    alphas_cumprod = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * 3.141592653589793 * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999)

    sde = NoiseScheduleVP(schedule="discrete", betas=betas)
    time_sampler = TimeSampler(sample_method="uniform", eps=1e-3)
    diffusion_sde = DiffusionSDE(
        sde=sde,
        time_sampler=time_sampler,
        sample_order=2,
        sample_skip_type="time_uniform",
        sample_method="multistep",
        denoise_to_zero=False,
    )

    print("📦 Loading online model weights into model.")
    load_model_weights(model, checkpoint, use_ema=use_ema)
    if use_ema:
        print("✨ Overlaying EMA shadow weights on the online state_dict!")
    model.eval()
    return model, state_normalizer, diffusion_sde, config


def main():
    parser = argparse.ArgumentParser(description="Full Evaluation across ALL 21,383 Scenarios in downloaded_scenarios/")
    parser.add_argument("--checkpoint", type=str, default="weights_goal/checkpoint_epoch_100.pt", help="Path to checkpoint")
    parser.add_argument("--scenario-dir", type=str, default="downloaded_scenarios", help="Directory containing XML scenarios")
    parser.add_argument("--max-frames", type=int, default=1000, help="Maximum frame cap per evaluation scenario (matching inference.py default)")
    parser.add_argument("--arrival-dist", type=float, default=200.0, help="Goal arrival threshold distance in meters (matching inference.py default)")
    parser.add_argument("--limit-per-case", type=int, default=None, help="Optional scenario limit per case (None = process ALL scenarios)")
    parser.add_argument("--save-interval", type=int, default=100, help="Checkpoint metrics saving frequency (scenarios)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="swarm_eval_results_full_21383", help="Output directory for plots & metrics")
    parser.add_argument("--use-ema", action="store_true", help="Load and evaluate EMA shadow weights instead of online weights")
    parser.add_argument("--recompute-all", action="store_true", help="Delete cached JSON and restart evaluation strictly from zero")
    parser.add_argument("--allow-legacy-checkpoint", action="store_true", help="Explicitly allow checkpoints without schema-2 metadata")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ Device: {device}")

    if not os.path.exists(args.checkpoint):
        print(f"❌ Error: Checkpoint file '{args.checkpoint}' not found!")
        return 1

    # 1. Fast categorization across all scenarios
    print(f"🔍 Fast scanning and categorizing ALL scenarios in '{args.scenario_dir}'...")
    scenarios = sorted(glob.glob(os.path.join(args.scenario_dir, "*.xml")))
    total_dataset_files = len(scenarios)

    t_scan_start = time.time()
    easy_paths = []
    medium_paths = []
    complex_paths = []

    for path in scenarios:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                c = f.read()
                n_st = c.count("<staticObstacle")
                if n_st == 0:
                    easy_paths.append(path)
                elif n_st <= 10:
                    medium_paths.append(path)
                else:
                    complex_paths.append(path)
        except Exception:
            pass

    t_scan_end = time.time()

    dataset_counts = {
        "Easy": len(easy_paths),
        "Medium": len(medium_paths),
        "Complex": len(complex_paths),
        "Total": total_dataset_files
    }

    print(f"\n⚡ Categorization of all {len(scenarios)} files completed in {t_scan_end - t_scan_start:.2f}s:")
    total_for_pct = max(total_dataset_files, 1)
    print(f"  Easy Case (0 coastlines / open sea):    {dataset_counts['Easy']} scenarios ({dataset_counts['Easy']/total_for_pct*100:.1f}%)")
    print(f"  Medium Case (1-10 coastlines):         {dataset_counts['Medium']} scenarios ({dataset_counts['Medium']/total_for_pct*100:.1f}%)")
    print(f"  Complex Case (>10 coastlines):         {dataset_counts['Complex']} scenarios ({dataset_counts['Complex']/total_for_pct*100:.1f}%)")

    if args.limit_per_case:
        easy_paths = easy_paths[:args.limit_per_case]
        medium_paths = medium_paths[:args.limit_per_case]
        complex_paths = complex_paths[:args.limit_per_case]
        print(f"\n⚠️ Applying scenario cap of {args.limit_per_case} per case.")

    cases_data = {
        "Easy Case (No Coastlines)": easy_paths,
        "Medium Case (Lesser Coastlines)": medium_paths,
        "Complex Case (Lots of Coastlines)": complex_paths,
    }

    # The JSON keeps its historical record shape; the sidecar prevents stale
    # checkpoint/config/scenario reuse.
    json_path = os.path.join(args.output_dir, "evaluation_metrics_all_21383.json")
    metadata_path = json_path + ".meta.json"
    selected_paths = easy_paths + medium_paths + complex_paths
    metadata = build_evaluation_metadata(
        checkpoint_path=args.checkpoint,
        scenario_paths=selected_paths,
        config={
            "runner": "all_21383_swarm",
            "max_frames": args.max_frames,
            "arrival_dist": args.arrival_dist,
            "limit_per_case": args.limit_per_case,
            "save_interval": args.save_interval,
        },
        seed=args.seed,
        use_ema=args.use_ema,
        source_files=evaluation_source_files(__file__),
        repo_root=SCRIPT_DIR,
    )
    if args.recompute_all:
        for stale_path in (json_path, metadata_path):
            if os.path.exists(stale_path):
                print(f"🧹 Removing stale cache '{stale_path}' due to --recompute-all")
                os.remove(stale_path)
    eval_results = load_compatible_cache(
        json_path, metadata_path, metadata, recompute=args.recompute_all
    )
    if eval_results is None:
        eval_results = {}
    else:
        print(f"📂 Found compatible progress in '{json_path}'. Resuming evaluation...")
        validate_case_records(eval_results, cases_data)

    # Initialize model
    print(f"\n💾 Loading trained weights from '{args.checkpoint}'...")
    model, state_normalizer, diffusion_sde, config = load_model(
        args.checkpoint,
        device,
        use_ema=args.use_ema,
        allow_legacy=args.allow_legacy_checkpoint,
    )
    print(f"✅ Model loaded successfully!")

    total_processed_global = 0

    for case_name, file_list in cases_data.items():
        if case_name not in eval_results:
            eval_results[case_name] = []

        existing_processed_paths = set(r.get("xml_path") for r in eval_results[case_name])
        remaining_files = [f for f in file_list if f not in existing_processed_paths]

        print(f"\n🚀 Case '{case_name}': {len(eval_results[case_name])}/{len(file_list)} evaluated. Processing {len(remaining_files)} remaining scenarios via direct inference.py import...")

        t_case_start = time.time()
        for idx, xml_file in enumerate(remaining_files):
            seed_evaluation(args.seed, xml_file, case_name)
            try:
                res = run_inference_engine(
                    xml_file, model=model, state_normalizer=state_normalizer,
                    diffusion_sde=diffusion_sde, config=config, device=device,
                    max_frames=args.max_frames, arrival_dist=args.arrival_dist,
                    checkpoint_path=args.checkpoint,
                )
                eval_results[case_name].append(normalize_inference_result(
                    res, xml_file, arrival_dist=args.arrival_dist
                ))
            except Exception as exc:
                print(f"   ❌ {os.path.basename(xml_file)} failed: {exc}")
                eval_results[case_name].append(normalize_inference_result(
                    None, xml_file, exception=exc
                ))
            
            total_processed_global += 1
            curr_case_processed = len(eval_results[case_name])

            if curr_case_processed % 50 == 0 or curr_case_processed == len(file_list):
                elapsed_case = time.time() - t_case_start
                speed_case = (idx + 1) / max(elapsed_case, 1e-3)
                rem_case = len(remaining_files) - (idx + 1)
                eta_min = (rem_case / max(speed_case, 1e-3)) / 60.0
                print(f"   [{case_name}] Progress: {curr_case_processed}/{len(file_list)} scenarios ({speed_case:.1f} scen/s | ETA: {eta_min:.1f} min)")

            if total_processed_global % args.save_interval == 0:
                save_results_with_metadata(json_path, metadata_path, eval_results, metadata)

    # Save final JSON
    save_results_with_metadata(json_path, metadata_path, eval_results, metadata)
    print(f"\n💾 All scenario metrics saved to '{json_path}'")

    # 4. Compute statistics & generate plots
    cases_order = ["Easy Case (No Coastlines)", "Medium Case (Lesser Coastlines)", "Complex Case (Lots of Coastlines)"]
    selected_case_counts = [len(easy_paths), len(medium_paths), len(complex_paths)]
    cases_labels_with_count = [
        f"Easy Case\n(0 Coastlines)\nEvaluated: {len(processing_records(eval_results.get(cases_order[0], [])))} / {selected_case_counts[0]}\nFull: {dataset_counts['Easy']}",
        f"Medium Case\n(1-10 Coastlines)\nEvaluated: {len(processing_records(eval_results.get(cases_order[1], [])))} / {selected_case_counts[1]}\nFull: {dataset_counts['Medium']}",
        f"Complex Case\n(>10 Coastlines)\nEvaluated: {len(processing_records(eval_results.get(cases_order[2], [])))} / {selected_case_counts[2]}\nFull: {dataset_counts['Complex']}"
    ]

    avg_total_colls = []
    avg_static_colls = []
    avg_dynamic_colls = []

    # 6 Requested Bins: <10m, 10-50m, 50-100m, 100-150m, 150-200m, >200m
    bin_lt10_counts = []
    bin_10_50_counts = []
    bin_50_100_counts = []
    bin_100_150_counts = []
    bin_150_200_counts = []
    bin_gt200_counts = []
    total_scenarios_counts = []
    coverage_summaries = []

    for c_name in cases_order:
        records = eval_results.get(c_name, [])
        summary = summarize_records(records, arrival_dist=args.arrival_dist)
        coverage_summaries.append(summary)
        total_scenarios_counts.append(summary["evaluated"])

        avg_total_colls.append(summary["avg_total_collisions"])
        avg_static_colls.append(summary["avg_static_collisions"])
        avg_dynamic_colls.append(summary["avg_dynamic_collisions"])

        valid_dist_records = [
            r for r in processing_records(records) if r.get("final_goal_dist") is not None
        ]
        c_lt10 = sum(1 for r in valid_dist_records if r["final_goal_dist"] <= 10.0)
        c_10_50 = sum(1 for r in valid_dist_records if 10.0 < r["final_goal_dist"] <= 50.0)
        c_50_100 = sum(1 for r in valid_dist_records if 50.0 < r["final_goal_dist"] <= 100.0)
        c_100_150 = sum(1 for r in valid_dist_records if 100.0 < r["final_goal_dist"] <= 150.0)
        c_150_200 = sum(1 for r in valid_dist_records if 150.0 < r["final_goal_dist"] <= 200.0)
        c_gt200 = sum(1 for r in valid_dist_records if r["final_goal_dist"] > 200.0)

        bin_lt10_counts.append(c_lt10)
        bin_10_50_counts.append(c_10_50)
        bin_50_100_counts.append(c_50_100)
        bin_100_150_counts.append(c_100_150)
        bin_150_200_counts.append(c_150_200)
        bin_gt200_counts.append(c_gt200)

    # Print Summary Table
    print("\n" + "="*85)
    print("  COMPLETE SWARM EVALUATION RESULTS ACROSS ALL SCENARIOS")
    print("="*85)
    print(f"{'Case Category':<30} | {'Evaluated / Selected':<20} | {'Full Dataset':<12} | {'Avg Event Count':<16} | {'Failures':<10} | {'Failure Rate':<12}")
    print("="*85)
    for idx, c_name in enumerate(cases_order):
        case_key = ["Easy", "Medium", "Complex"][idx]
        summary = coverage_summaries[idx]
        print(f"{c_name:<30} | {summary['evaluated']}/{summary['selected']:<18} | {dataset_counts[case_key]:<12} | {avg_total_colls[idx]:<16.3f} | {summary['failures']:<10} | {summary['failure_rate'] * 100.0:<11.1f}%")
    print("="*85)

    print("\nRequested 6-Bin Goal Distance Radius Breakdown (<10m, 10-50m, 50-100m, 100-150m, 150-200m, >200m):")
    print("="*95)
    print(f"{'Case Category':<30} | {'<10m':<7} | {'10-50m':<8} | {'50-100m':<9} | {'100-150m':<9} | {'150-200m':<9} | {'>200m':<7}")
    print("="*95)
    for idx, c_name in enumerate(cases_order):
        print(f"{c_name:<30} | {bin_lt10_counts[idx]:<7} | {bin_10_50_counts[idx]:<8} | {bin_50_100_counts[idx]:<9} | {bin_100_150_counts[idx]:<9} | {bin_150_200_counts[idx]:<9} | {bin_gt200_counts[idx]:<7}")
    print("="*95)

    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.linewidth'] = 1.2

    # Plot 1: Total Collisions Comparison
    fig1, ax1 = plt.subplots(figsize=(10, 7.0))
    colors1 = ["#10B981", "#F59E0B", "#EF4444"]
    bars1 = ax1.bar(cases_labels_with_count, avg_total_colls, color=colors1, width=0.45, edgecolor="#1F2937", linewidth=1.5, zorder=3)
    for bar in bars1:
        yval = bar.get_height()
        ax1.annotate(f"{yval:.2f}", xy=(bar.get_x() + bar.get_width() / 2, yval), xytext=(0, 6), textcoords="offset points",
                     ha='center', va='bottom', fontweight='bold', fontsize=12, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D1D5DB", lw=1.0))
    ax1.set_title(f"Average contiguous re-entry events per evaluated scenario\n(Full dataset: {dataset_counts['Total']} scenarios)", fontsize=13, fontweight="bold", pad=15)
    ax1.set_ylabel("Average re-entry events (land + vessels)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(max(avg_total_colls) * 1.3, 1.0))
    ax1.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)
    ax1.set_facecolor("#F9FAFB")
    fig1.patch.set_facecolor("#FFFFFF")
    plt.tight_layout()
    plot1_path = os.path.join(args.output_dir, "plot1_avg_total_collisions.png")
    plt.savefig(plot1_path, dpi=300)
    plt.close()
    print(f"🎨 Saved Plot 1 to '{plot1_path}'")

    # Plot 2: 3 Separate Bar Graphs (Static vs Dynamic)
    fig2, axes2 = plt.subplots(1, 3, figsize=(17, 5.8))
    fig2.suptitle(f"Average static vs dynamic re-entry events per case\n(Full dataset size = {dataset_counts['Total']})", fontsize=14, fontweight="bold", y=1.03)
    case_keys = ["Easy", "Medium", "Complex"]
    for idx, ax in enumerate(axes2):
        c_key = case_keys[idx]
        c_name = cases_order[idx]
        st_val = avg_static_colls[idx]
        dyn_val = avg_dynamic_colls[idx]
        x_labels = ["Static Land\n(events)", "Dynamic Vessels\n(events)"]
        y_vals = [st_val, dyn_val]
        bars = ax.bar(x_labels, y_vals, color=["#2563EB", "#8B5CF6"], width=0.45, edgecolor="#1E293B", linewidth=1.5, zorder=3)
        for bar in bars:
            yval = bar.get_height()
            ax.annotate(f"{yval:.2f}", xy=(bar.get_x() + bar.get_width() / 2, yval), xytext=(0, 6), textcoords="offset points",
                         ha='center', va='bottom', fontweight='bold', fontsize=11, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1"))
        ax.set_title(f"{c_name}\n(Evaluated: {coverage_summaries[idx]['evaluated']} / selected: {selected_case_counts[idx]}\nFull: {dataset_counts[c_key]})", fontsize=11, fontweight="bold", pad=10)
        ax.set_ylabel("Average re-entry events", fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(max(st_val, dyn_val) * 1.35, 0.8))
        ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)
        ax.set_facecolor("#F8FAFC")
    fig2.patch.set_facecolor("#FFFFFF")
    plt.tight_layout()
    plot2_path = os.path.join(args.output_dir, "plot2_static_vs_dynamic_collisions.png")
    plt.savefig(plot2_path, dpi=300)
    plt.close()
    print(f"🎨 Saved Plot 2 to '{plot2_path}'")

    # Plot 3: 6 Requested Goal Radius Bins (<10m, 10-50m, 50-100m, 100-150m, 150-200m, >200m)
    fig3, axes3 = plt.subplots(1, 3, figsize=(19, 6.2))
    fig3.suptitle(f"Ego Ship Final Goal Distance Breakdown per case (6 bins)\n(Full dataset size = {dataset_counts['Total']})", fontsize=14, fontweight="bold", y=1.03)
    radius_labels = ["< 10m", "10–50m", "50–100m", "100–150m", "150–200m", "> 200m"]
    r_colors = ["#059669", "#10B981", "#34D399", "#06B6D4", "#F59E0B", "#DC2626"]
    for idx, ax in enumerate(axes3):
        c_key = case_keys[idx]
        c_name = cases_order[idx]
        c_counts = [
            bin_lt10_counts[idx],
            bin_10_50_counts[idx],
            bin_50_100_counts[idx],
            bin_100_150_counts[idx],
            bin_150_200_counts[idx],
            bin_gt200_counts[idx]
        ]
        bars = ax.bar(radius_labels, c_counts, color=r_colors, width=0.55, edgecolor="#1F2937", linewidth=1.5, zorder=3)
        for bar in bars:
            yval = bar.get_height()
            pct = (yval / total_scenarios_counts[idx]) * 100.0 if total_scenarios_counts[idx] > 0 else 0
            if yval > 0:
                ax.annotate(f"{yval}\n({pct:.1f}%)", xy=(bar.get_x() + bar.get_width() / 2, yval), xytext=(0, 6), textcoords="offset points",
                             ha='center', va='bottom', fontweight='bold', fontsize=8.5, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#D1D5DB"))
            else:
                ax.annotate("0", xy=(bar.get_x() + bar.get_width() / 2, 0), xytext=(0, 6), textcoords="offset points",
                             ha='center', va='bottom', fontsize=8.5, color="#9CA3AF")
        ax.set_title(f"{c_name}\n(Evaluated: {coverage_summaries[idx]['evaluated']} / selected: {selected_case_counts[idx]}\nFull: {dataset_counts[c_key]})", fontsize=11, fontweight="bold", pad=10)
        ax.set_ylabel("Number of Scenarios", fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(max(c_counts) * 1.3, 5))
        ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)
        ax.set_facecolor("#F9FAFB")
        ax.tick_params(axis='x', rotation=20)
    fig3.patch.set_facecolor("#FFFFFF")
    plt.tight_layout()
    plot3_path = os.path.join(args.output_dir, "plot3_goal_radius_distribution.png")
    plt.savefig(plot3_path, dpi=300)
    plt.close()
    print(f"🎨 Saved Plot 3 to '{plot3_path}'")

    any_failures = any(summary["failures"] > 0 for summary in coverage_summaries)
    print("\n🎉 Evaluation complete! Metrics, coverage, and provenance were generated.")
    return 1 if any_failures else 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
