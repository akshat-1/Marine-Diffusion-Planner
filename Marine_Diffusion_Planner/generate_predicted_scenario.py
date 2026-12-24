#!/usr/bin/env python3
"""
Multi-Stage Autoregressive Scenario Trajectory Generator.

1. Automatically scans downloaded_scenarios for multi-ship scenarios (e.g. 5-15 vessels).
2. Randomly selects a valid dynamic vessel as the Ego Ship.
3. Uses the trained Diffusion Transformer (checkpoint_epoch_80.pt) to predict a long multi-stage trajectory (e.g. 6-8 stages = 90-120 frames).
4. Exports a new CommonOcean XML scenario containing the predicted ego trajectory alongside all surrounding vessels.
5. Ready for visualization using visualize/xmlopener.py!
"""

import os
import sys
import glob
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from commonocean.common.file_reader import CommonOceanFileReader
from commonocean.common.file_writer import CommonOceanFileWriter, OverwriteExistingFile
from commonocean.scenario.trajectory import Trajectory
from commonroad.scenario.state import CustomState as State
from commonocean.scenario.obstacle import DynamicObstacle, ObstacleType
from commonocean.prediction.prediction import TrajectoryPrediction
from commonroad.geometry.shape import Rectangle

from model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler
from utils import ZScoreNormalizer


def find_multi_ship_scenario(scenario_dir, min_ships=3):
    candidates = sorted(glob.glob(os.path.join(scenario_dir, "*.xml")))
    best_file = None
    max_ships = 0
    for c in candidates:
        try:
            s, _ = CommonOceanFileReader(c).open()
            n = len(s.dynamic_obstacles)
            if n >= min_ships and n > max_ships:
                max_ships = n
                best_file = c
                if max_ships >= 10:
                    break
        except Exception:
            pass
    return best_file, max_ships


def main():
    parser = argparse.ArgumentParser(description="Multi-Stage Ego Ship Trajectory Predictor & XML Generator")
    parser.add_argument("--xml", type=str, default=None, help="Input CommonOcean XML scenario file")
    parser.add_argument("--checkpoint", type=str, default="weights_warmup/checkpoint_epoch_80.pt", help="Path to model checkpoint")
    parser.add_argument("--scenario-dir", type=str, default="downloaded_scenarios", help="Directory of XML scenarios")
    parser.add_argument("--stages", type=int, default=6, help="Number of 15-frame future stages to predict (e.g. 6 stages = 90 frames / 15 mins)")
    parser.add_argument("--min-ships", type=int, default=3, help="Minimum number of dynamic vessels required in the auto-selected scenario")
    parser.add_argument("--ego-id", type=int, default=None, help="Explicit obstacle ID to select as Ego ship")
    parser.add_argument("--random-ego", action="store_true", help="Randomly select one of the valid dynamic vessels as the Ego ship")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--extend-surrounding", action="store_true", default=True, help="Extend surrounding vessel trajectories up to total predicted frames so all vessels remain visible throughout the simulation")
    parser.add_argument("--output", type=str, default="predicted_scenario.xml", help="Output XML scenario filename")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ Device: {device}")

    # 1. Select XML file (auto-detect multi-ship scenario if not specified)
    xml_path = args.xml
    if not xml_path or not os.path.exists(xml_path):
        print(f"🔍 Auto-scanning '{args.scenario_dir}' for multi-ship scenarios (>= {args.min_ships} vessels)...")
        best_file, num_ships = find_multi_ship_scenario(args.scenario_dir, min_ships=args.min_ships)
        if best_file:
            xml_path = best_file
            print(f"✨ Auto-selected multi-ship scenario: '{xml_path}' ({num_ships} dynamic vessels)")
        else:
            xml_candidates = sorted(glob.glob(os.path.join(args.scenario_dir, "*.xml")))
            if not xml_candidates:
                print(f"❌ Error: No XML files found in '{args.scenario_dir}'")
                return
            xml_path = xml_candidates[0]

    print(f"📂 Loading input scenario: '{xml_path}'...")
    scenario, planning_problem_set = CommonOceanFileReader(xml_path).open()

    # Find moving vessels
    moving_ships = [
        obs for obs in scenario.dynamic_obstacles
        if hasattr(obs, "prediction") and obs.prediction is not None
        and hasattr(obs.prediction, "trajectory") and obs.prediction.trajectory is not None
    ]

    print(f"🚢 Total Dynamic Vessels in Scenario: {len(scenario.dynamic_obstacles)} ({len(moving_ships)} with active trajectories)")

    if not moving_ships:
        print("❌ Error: No dynamic vessels with trajectories found in input scenario!")
        return

    # Select ego ship (by explicit ID, random, or highest valid displacement)
    ego_ship = None
    if args.ego_id is not None:
        for ship in moving_ships:
            if ship.obstacle_id == args.ego_id:
                ego_ship = ship
                break

    if not ego_ship:
        valid_ego_candidates = []
        for ship in moving_ships:
            states = [ship.initial_state] + ship.prediction.trajectory.state_list
            if len(states) >= 15:
                p0 = states[0].position
                p1 = states[-1].position
                disp = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
                valid_ego_candidates.append((disp, ship))

        if valid_ego_candidates:
            valid_ego_candidates.sort(key=lambda x: x[0], reverse=True)
            if args.random_ego:
                ego_ship = random.choice(valid_ego_candidates)[1]
            else:
                ego_ship = valid_ego_candidates[0][1]
        else:
            ego_ship = moving_ships[0]

    ego_states = [ego_ship.initial_state] + ego_ship.prediction.trajectory.state_list
    print(f"🎯 Selected Ego Ship ID #{ego_ship.obstacle_id} (Obstacle Type: {ego_ship.obstacle_type.name}, Initial Trajectory: {len(ego_states)} frames)")

    # 2. Build Model & Load Checkpoint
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

    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 1.0, 1.0, 0.5, 0.5],
    ).to(device)
    map_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0],
        std=[2000.0, 2000.0],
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

    if os.path.exists(args.checkpoint):
        print(f"💾 Loading trained weights from '{args.checkpoint}'...")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model"], strict=False)
        print(f"✅ Loaded model checkpoint (Epoch {checkpoint.get('epoch')})")
    else:
        print(f"⚠️ Checkpoint '{args.checkpoint}' not found! Using untrained weights.")

    model.eval()

    # 3. Prepare initial 15-frame observation history
    obs_15 = ego_states[:15]
    hist_list = []
    for s in obs_15:
        u = getattr(s, 'velocity', 0.0)
        v = getattr(s, 'velocity_y', 0.0)
        theta = getattr(s, 'orientation', 0.0)
        r = getattr(s, 'yaw_rate', 0.0)
        vx_world = u * np.cos(theta) - v * np.sin(theta)
        vy_world = u * np.sin(theta) + v * np.cos(theta)
        hist_list.append([s.position[0], s.position[1], vx_world, vy_world, theta, r, 0.0, 0.0, 0.0, 0.0])

    curr_hist = torch.tensor(hist_list, dtype=torch.float32).unsqueeze(0).to(device)  # [1, 15, 10]
    
    # Store full predicted trajectory starting from state_list (t=1 onwards)
    predicted_states = [obs_15[0]]
    last_pos = obs_15[-1].position.copy()
    last_orient = obs_15[-1].orientation
    curr_time_step = 1

    total_pred_frames = args.stages * 15
    print(f"\n🔮 Starting Autoregressive Multi-Stage Prediction ({args.stages} stages x 15 frames = {total_pred_frames} total frames / {total_pred_frames * 10} seconds)...")

    dummy_agents = torch.zeros((1, 10, 15, 10), device=device)
    dummy_maps = torch.zeros((1, 20, 10, 2), device=device)
    agent_mask = torch.zeros((1, 10), dtype=torch.bool, device=device)
    map_mask = torch.zeros((1, 20), dtype=torch.bool, device=device)

    with torch.no_grad():
        for stage in range(1, args.stages + 1):
            ego_hist_norm = state_normalizer.normalize(curr_hist)
            dim_state = ego_hist_norm.shape[-1]
            proprio = torch.cat([
                ego_hist_norm[:, -1, :],
                torch.zeros((1, max(0, config.dim_y - dim_state)), device=device)
            ], dim=-1)[:, :config.dim_y]

            # Estimate 2D relative local goal target for current stage
            goal_rel = torch.tensor([[last_pos[0] - obs_15[0].position[0], last_pos[1] - obs_15[0].position[1]]], device=device, dtype=torch.float32)
            goal_norm = goal_rel / state_normalizer.std[:2]

            enc_out = model.fallback_encoder(ego_hist_norm, dummy_agents, dummy_maps, agent_mask, map_mask, goal=goal_norm)

            gen_actions = model.generate(
                diffusion_sde=diffusion_sde,
                encoder_hidden_states=enc_out.last_hidden_state,
                proprio=proprio,
                attention_mask=enc_out.attention_mask,
                steps=6,
            )

            # Convert predicted velocity actions back to spatial displacement
            pred_v = torch.clamp(gen_actions[:, :, :2], -100.0, 100.0)
            std_xy = state_normalizer.std[:2]
            step_deltas = (pred_v * std_xy * 10.0).cpu().numpy()[0]  # [15, 2]

            new_hist_list = list(curr_hist[0].cpu().numpy())[15:]

            for t_step in range(15):
                dx, dy = step_deltas[t_step]
                last_pos[0] += dx
                last_pos[1] += dy
                speed = np.hypot(dx, dy) / 10.0  # dt = 10s
                if speed > 0.01:
                    last_orient = np.arctan2(dy, dx)

                st = State(
                    position=np.array([float(last_pos[0]), float(last_pos[1])]),
                    orientation=float(last_orient),
                    velocity=float(speed),
                    time_step=curr_time_step
                )
                predicted_states.append(st)
                curr_time_step += 1

                # Append to rolling history
                vx_w = speed * np.cos(last_orient)
                vy_w = speed * np.sin(last_orient)
                new_hist_list.append([last_pos[0], last_pos[1], vx_w, vy_w, last_orient, 0.0, 0.0, 0.0, 0.0, 0.0])

            curr_hist = torch.tensor(new_hist_list[-15:], dtype=torch.float32).unsqueeze(0).to(device)
            print(f"   ✓ Stage {stage}/{args.stages} predicted: {len(predicted_states)-1} frames total (Current End Pos: X={last_pos[0]:.1f}m, Y={last_pos[1]:.1f}m)")

    # 4. Construct new CommonOcean XML scenario with predicted Ego Trajectory
    print(f"\n💾 Constructing CommonOcean XML scenario with predicted Ego Ship trajectory...")
    pred_trajectory = Trajectory(initial_time_step=1, state_list=predicted_states[1:])
    pred_prediction = TrajectoryPrediction(trajectory=pred_trajectory, shape=ego_ship.obstacle_shape)

    # Create new dynamic obstacle representing predicted Ego Ship
    predicted_ego_ship = DynamicObstacle(
        obstacle_id=ego_ship.obstacle_id,
        obstacle_type=ego_ship.obstacle_type,
        obstacle_shape=ego_ship.obstacle_shape,
        initial_state=predicted_states[0],
        prediction=pred_prediction
    )

    # Replace original ego ship in scenario objects
    scenario.remove_obstacle(ego_ship)
    scenario.add_objects(predicted_ego_ship)

    # Extend surrounding dynamic vessels up to the total predicted timesteps so all ships stay visible throughout
    max_pred_timestep = len(predicted_states) - 1
    if args.extend_surrounding:
        print(f"⚓ Extending surrounding dynamic vessel trajectories up to timestep {max_pred_timestep} so all {len(scenario.dynamic_obstacles)} ships stay active on screen...")
        for obs in list(scenario.dynamic_obstacles):
            if obs.obstacle_id == ego_ship.obstacle_id:
                continue
            if hasattr(obs, "prediction") and obs.prediction is not None and hasattr(obs.prediction, "trajectory") and obs.prediction.trajectory is not None:
                obs_states = [obs.initial_state] + list(obs.prediction.trajectory.state_list)
                last_st = obs_states[-1]
                t_end = last_st.time_step
                if t_end < max_pred_timestep:
                    extended_list = list(obs.prediction.trajectory.state_list)
                    last_pos = np.array(last_st.position, dtype=np.float64).copy()
                    last_orient = float(getattr(last_st, 'orientation', 0.0))
                    last_vel = float(getattr(last_st, 'velocity', 0.0))
                    
                    for t in range(t_end + 1, max_pred_timestep + 1):
                        if last_vel > 0.01:
                            last_pos[0] += last_vel * np.cos(last_orient) * 10.0
                            last_pos[1] += last_vel * np.sin(last_orient) * 10.0
                        st = State(
                            position=last_pos.copy(),
                            orientation=last_orient,
                            velocity=last_vel,
                            velocity_y=float(getattr(last_st, 'velocity_y', 0.0)),
                            yaw_rate=float(getattr(last_st, 'yaw_rate', 0.0)),
                            time_step=t
                        )
                        extended_list.append(st)
                    
                    new_traj = Trajectory(initial_time_step=1, state_list=extended_list)
                    obs.prediction = TrajectoryPrediction(trajectory=new_traj, shape=obs.obstacle_shape)

    # Write predicted CommonOcean XML scenario out
    writer = CommonOceanFileWriter(
        scenario=scenario,
        planning_problem_set=planning_problem_set,
        author="Maritime Diffusion Planner",
        affiliation="",
        source="Diffusion Transformer Inference Engine"
    )

    writer.write_to_file(args.output, OverwriteExistingFile.ALWAYS)
    print(f"🎉 SUCCESS! Long multi-stage predicted scenario saved to: '{args.output}'")
    print(f"💡 You can now visualize it interactively by running:")
    print(f"   python3 visualize/xmlopener.py '{args.output}'")


if __name__ == "__main__":
    main()
