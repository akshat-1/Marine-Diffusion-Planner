# Marine Diffusion Planner: `avoid_fixed` branch

This branch holds the `avoid_fixed` package as of 18 December 2026. It is kept as it was, apart from the removals listed
under "Not in this branch"; the current code is on the `avoid_fixed_rudra` branch (see the last section).

The planner is the Hyper Diffusion Planner on `main`: a diffusion transformer, trained on CommonOcean scenarios built
from AIS ship tracks. It takes the own ship's recent track, the ships around it, the nearby land and a goal point, and
samples the ship's future trajectory. `avoid_fixed` continues `avoid_cheap` and fixes how the model sees land:

- land within 2 km is cut into 300 m tiles (`--map-mode local_tiles`), instead of the 20 nearest polygons spread
  around their whole outline;
- inference builds the map input exactly as training does;
- sway and yaw rate are converted to counter-clockwise (checkpoint contract 6). `AVOID_FIXED_STATE_SIGNS=legacy_mirrored`
  reads the older contract-5 checkpoints.

On top of that come synthetic detour data, mid-training, RL with a behaviour-cloning term, sampling-time land guidance,
a land-buffer evaluation and a scaling-law study.

## Layout

All code is in `avoid_fixed/`.

| Files | What they do |
|---|---|
| `train_goal.py`, `goal_loss.py`, `mixed_data.py`, `preparedataset.py` | Base training on real windows, optionally mixed with synthetic ones; scenario XML → windows, with the exact expert-path land check |
| `synth_apf_astar.py`, `make_synth_subset.py`, `make_seed_keys.py`, `make_real_weights.py` | Synthetic land-avoiding windows from real starts, routed by the A*/APF coastline planner (`astar_planner.py`), and the tools that select and weight them |
| `train_midtrain_v2.py` | Mid-training: supervision from the synthetic teachers + KL to the base model + a land barrier |
| `train_rl.py`, `label_scenes.py`, `scene_flags.py`, `anchor_planner.py`, `reward_fn.py`, `maritime_raster.py` | RL post-training with a behaviour-cloning term, anchor trajectories, scene labels and scene-mix sampling |
| `buffer_rule.py`, `guidance.py` | The land-buffer rule (4 ship lengths) with its clearance raster, and land guidance while sampling |
| `run_inference_batch.py`, `inference_direct.py`, `eval_buffer.py`, `eval_table.py`, `compare_land.py`, `compare_screens.py` | Closed-loop and open-loop evaluation on the hold-out scenes |
| `make_test_keys.py`, `make_winnable_split.py` | Fixed evaluation scene lists |
| `sample_cache.py`, `train_scaling.py`, `scaling_report.py` | Scaling-law runs on a fixed tensor cache, and their report |
| `gen_day.py` | One raw AIS day → scenario XMLs. It needs the AIS pipeline (`Marine_Diffusion_Planner/` on the `avoid_fixed_rudra` branch); point `GEN_DIR` at it. |
| `diagnose_*.py`, `analyze_hot_egos.py`, `check_known_limits.py`, `stress_geometry.py`, `map_input_diagnostic.py`, `anchor_*.py`, `log_summary.py`, `weight_space.py` | Diagnostics and analysis tools |
| `model/`, `checkpoint_contract.py` | The diffusion transformer and the checkpoint compatibility checks |
| `test_*.py` | Tests |

## Setup

```bash
git clone -b avoid_fixed https://github.com/akshat-1/Marine-Diffusion-Planner.git marine-avoid-fixed
cd marine-avoid-fixed
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists the versions the tests were run with (CPU). Training needs a CUDA build of the same torch
version.

## Data

No data is included. The scripts read a directory of CommonOcean scenario XML files with land as static obstacles,
for example from the AIS pipeline on the `avoid_fixed_rudra` branch. Pass it with `--scenario-dir`, or set
`SCENARIO_DIR`.

## Running

Run from the clone's root. Every script has `--help`; the options below are only the main ones.

```bash
# base training
python -m avoid_fixed.train_goal --scenario-dir DATA --weight-dir runs/base

# synthetic detour windows, then mid-training from a base checkpoint
python -m avoid_fixed.synth_apf_astar --scenario-dir DATA --out-dir synth
python -m avoid_fixed.train_midtrain_v2 --scenario-dir DATA --synthetic-dir synth --init-ckpt base.pt --weight-dir runs/mid

# scene labels, then RL post-training
python -m avoid_fixed.label_scenes --scenario-dir DATA --out labels.npz
python -m avoid_fixed.train_rl --scenario-dir DATA --checkpoint base.pt --scene-labels labels.npz --weight-dir runs/rl

# evaluation
python -m avoid_fixed.run_inference_batch --checkpoint model.pt --scenario-dir DATA --out results
python -m avoid_fixed.eval_buffer --scenario-dir DATA --models "base=base.pt;mid=mid.pt" --out eval
```

## Tests

```bash
pytest avoid_fixed/test_*.py      # 103 passed
```

## Not in this branch

Only Python sources are published. Left out:

- model weights and checkpoints, training logs and run outputs (plots, result files);
- scenario data, scene-label files and other data files;
- cluster job scripts and cluster setup files, and internal notes.

In the published files, a fallback account name, personal and cluster paths and job numbers were removed or replaced
with neutral values, for example `/scratch/{user}` as the default data location. Nothing else in the code was
changed.

## Differences between the three branches

The three branches hold the code of the same planner at three stages. Each stage continues the code of the one
before. `main` is unchanged.

| | `avoid_cheap` | `avoid_fixed` | `avoid_fixed_rudra` (current) |
|---|---|---|---|
| Code dated | 27 Oct – 29 Nov 2026 | 29 Nov – 18 Dec 2026 | to 24 Dec 2026 |
| Folders | `avoid_cheap/` (a later copy sits in `avoid_cheap/avoid_cheap/`) | `avoid_fixed/` | `avoid_fixed/`, `Marine_Diffusion_Planner/` |
| Land given to the model | the 20 nearest land polygons, each resampled to 20 points around its whole outline, so a nearby coast gets only a few points | `local_tiles` (default): land within 2 km, cut into 300 m tiles | `local_tiles`; mid-training can add a clearance-map encoder and the own ship's size (`--land-map 1`, `--ego-size 1`) |
| Map input at inference (`inference_direct`) | the first 20 land obstacles in file order, not the 20 nearest used in training | built exactly as in training | as `avoid_fixed` |
| Sway and yaw-rate signs | read as stored in the scenario files, which mirrors drift and yaw rate (checkpoint contract 5) | converted to counter-clockwise (contract 6) | as `avoid_fixed` |
| Training data | real AIS windows | real windows with an exact expert-path land check, plus synthetic A*/APF detour windows | adds detours from model rollouts behind land, audits and cleaning of the synthetic windows, and frozen, checksummed window stores |
| Mid-training | none | synthetic-teacher supervision + KL to the base model + land barrier | adds a detour-level curriculum and reads several window stores at once |
| RL post-training | sampled groups scored by raster rewards, with anchor trajectories; no behaviour-cloning term | adds a behaviour-cloning term (`--bc-weight`), scene labels and scene-mix sampling | as `avoid_fixed` |
| Land guidance while sampling | none | `guidance.py` | as `avoid_fixed` |
| Evaluation | closed-loop inference scripts | batch closed-loop runs, land-buffer evaluation (`eval_buffer`), scaling-law study | adds paired statistics with confidence intervals, encoder and perception probes, a rollout benchmark |
| AIS → scenario pipeline | not included | `gen_day.py` only (needs the pipeline) | included (`Marine_Diffusion_Planner/`) |
| Fixes from the 24 Dec 2026 code review | no | no | yes (listed in that branch's README) |
| Tests (CPU, Python 3.11) | 79 pytest, 2 of them failing; 88 unittest in the later copy | 103 pytest | 150 pytest, plus 5 that need rollout XMLs |
