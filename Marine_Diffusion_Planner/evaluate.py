#!/usr/bin/env python3
"""
Trajectory Prediction Inference & Visualization Script.
Uses pretrained DpVlaModel (Diffusion Transformer) to predict vessel trajectories
and visualizes predicted vs ground-truth trajectories over maritime scenarios.
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from preparedataset import AISScenarioDataset
from model import (
    DpVlaConfig,
    DpVlaModel,
    DiffusionSDE,
    NoiseScheduleVP,
    TimeSampler,
)
from utils import (
    hybrid_loss,
    ExponentialMovingAverage,
    apply_maritime_augmentations,
    ZScoreNormalizer,
)
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description="Evaluate & Visualize Maritime Diffusion Planner")
    parser.add_argument("--checkpoint", type=str, default="weights_warmup/checkpoint_epoch_80.pt", help="Path to model checkpoint")
    parser.add_argument("--scenario-dir", type=str, default="downloaded_scenarios", help="Directory containing CommonOcean XML scenario files")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of scenario predictions to visualize")
    parser.add_argument("--save-plot", type=str, default="inference_results.png", help="Path to save output plot")
    parser.add_argument("--max-scenarios", type=int, default=100, help="Maximum number of scenario XML files to index for fast evaluation")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ Device: {device}")

    # 1. Dataset & DataLoader Setup
    if not os.path.exists(args.scenario_dir):
        print(f"❌ Error: Scenario directory '{args.scenario_dir}' not found!")
        return

    dataset = AISScenarioDataset(
        scenario_dir=args.scenario_dir,
        obs_frames=15,
        pred_frames=15,
        max_agents=10,
        max_polylines=20,
        max_scenarios=args.max_scenarios,
    )
    print(f"📂 Dataset loaded: {len(dataset)} samples found in '{args.scenario_dir}'")
    if len(dataset) == 0:
        print("❌ Dataset is empty. Make sure scenario XML files are present.")
        return

    loader = DataLoader(dataset, batch_size=args.num_samples, shuffle=True)

    # 2. Build Model & Diffusion SDE
    config = DpVlaConfig(
        with_encoder=False,
        hidden_size=512,
        depth=6,
        num_heads=8,
        num_actions=15,
        dim_action=4,
        dim_y=12,
        model_type="x_start",
        kinematic_type="diff",
    )
    model = DpVlaModel(config).to(device)

    # Normalizers
    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 1.0, 1.0, 0.5, 0.5],
    ).to(device)
    map_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0],
        std=[2000.0, 2000.0],
    ).to(device)

    # VP SDE & Noise Schedule setup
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

    # 3. Load Model Checkpoint
    if os.path.exists(args.checkpoint):
        print(f"💾 Loading trained weights from '{args.checkpoint}'...")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model"], strict=False)
        epoch = checkpoint.get("epoch", "Unknown")
        loss = checkpoint.get("loss", "Unknown")
        print(f"✅ Successfully loaded Epoch {epoch} model weights (Loss = {loss})!")
    else:
        print(f"⚠️ Checkpoint '{args.checkpoint}' not found! Evaluating with random weights.")

    model.eval()

    # 4. Perform Inference
    batch = next(iter(loader))
    with torch.no_grad():
        ego_hist_norm = state_normalizer.normalize(batch["ego_history"].to(device))
        target_full_norm = state_normalizer.normalize(batch["ego_target"].to(device))
        agents_norm = state_normalizer.normalize(batch["agents_history"].to(device))
        map_lines_norm = map_normalizer.normalize(batch["map_lines"].to(device))
        agent_mask = batch["agent_mask"].to(device)
        map_mask = batch["map_mask"].to(device)

        dim_state = ego_hist_norm.shape[-1]
        proprio = torch.cat([
            ego_hist_norm[:, -1, :],
            torch.zeros((ego_hist_norm.shape[0], max(0, config.dim_y - dim_state)), device=device)
        ], dim=-1)[:, :config.dim_y]

        enc_out = model.fallback_encoder(ego_hist_norm, agents_norm, map_lines_norm, agent_mask, map_mask)

        print("🔮 Generating diffusion trajectories via DPM-Solver (6 steps)...")
        gen_actions = model.generate(
            diffusion_sde=diffusion_sde,
            encoder_hidden_states=enc_out.last_hidden_state,
            proprio=proprio,
            attention_mask=enc_out.attention_mask,
            steps=6,
        )

        # Reconstruct spatial waypoints from predicted velocity actions
        pred_v = torch.clamp(gen_actions[:, :, :2], -100.0, 100.0)
        std_xy = state_normalizer.std[:2]
        pred_wpt_meters = torch.cumsum(pred_v * std_xy * 10.0, dim=-2)

        gt_wpt_meters = batch["ego_target"][:, :, :2].cpu().numpy()
        ego_hist_meters = batch["ego_history"][:, :, :2].cpu().numpy()
        pred_wpt_meters = pred_wpt_meters.cpu().numpy()

        # Calculate Average Displacement Error (ADE) & Final Displacement Error (FDE)
        diff = pred_wpt_meters - gt_wpt_meters
        errors = np.linalg.norm(diff, axis=-1)  # [B, PRED_FRAMES]
        ade = np.mean(errors, axis=-1)           # [B]
        fde = errors[:, -1]                     # [B]

        print("-------------------------------------------------------------------------")
        print("📊 INFERENCE EVALUATION METRICS:")
        for i in range(len(ade)):
            print(f"   Sample {i+1}: ADE = {ade[i]:.2f}m | FDE = {fde[i]:.2f}m")
        print(f"   Mean ADE: {np.mean(ade):.2f}m | Mean FDE: {np.mean(fde):.2f}m")
        print("-------------------------------------------------------------------------")

    # 5. Visualize Trajectories
    num_plots = min(args.num_samples, len(batch["ego_history"]))
    fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 5))
    if num_plots == 1:
        axes = [axes]

    for i in range(num_plots):
        ax = axes[i]
        hist_xy = ego_hist_meters[i]
        gt_xy = gt_wpt_meters[i]
        pred_xy = pred_wpt_meters[i]

        origin = hist_xy[-1]
        gt_full = np.vstack([origin, gt_xy])
        pred_full = np.vstack([origin, pred_xy])

        ax.plot(hist_xy[:, 0], hist_xy[:, 1], 'g-o', label='Past History (15 frames)', markersize=4, linewidth=2)
        ax.plot(gt_full[:, 0], gt_full[:, 1], 'b--s', label='Ground Truth (15 frames)', markersize=4, linewidth=2)
        ax.plot(pred_full[:, 0], pred_full[:, 1], 'r-^', label='Diffusion Model Pred', markersize=5, linewidth=2)
        ax.scatter([origin[0]], [origin[1]], color='black', marker='*', s=150, zorder=5, label='Current Ego Pos')

        ax.set_title(f"Sample {i+1} (ADE: {ade[i]:.1f}m)", fontsize=10)
        ax.set_xlabel("X Position (meters)")
        ax.set_ylabel("Y Position (meters)")
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.axis('equal')
        if i == 0:
            ax.legend(loc='upper left', fontsize=8)

    plt.suptitle("Maritime Diffusion Transformer Trajectory Predictions", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(args.save_plot, dpi=150)
    print(f"🎨 Saved inference trajectory plot to '{args.save_plot}'!")
    plt.close()


if __name__ == "__main__":
    main()
