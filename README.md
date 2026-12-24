# Marine Diffusion Planner: `avoid_cheap` branch

This branch holds the code of the first stand-alone package of the goal-conditioned planner (October–November 2026).
It is kept as it was, apart from the removals listed under "Not in this branch"; later work is on the
`avoid_fixed` and `avoid_fixed_rudra` branches (see the last section).

The planner is the Hyper Diffusion Planner on `main`: a diffusion transformer, trained on CommonOcean scenarios built
from AIS ship tracks. It takes the own ship's recent track, the ships around it, the nearby land and a goal point. It
then samples the ship's future trajectory as a 7D state per step: x, y, vx, vy, heading, yaw rate and drift angle.
"cheap" refers to the light land-obstacle loss used in base training (`--obstacle-loss-weight`).

## Layout

| Path | What it is |
|---|---|
| `avoid_cheap/train_goal.py` | Base training: the goal-conditioned diffusion transformer with the land-obstacle loss |
| `avoid_cheap/train_rl.py`, `train_rl2.py`, `train_rl_fix.py`, `rl_fix_utils.py` | RL post-training variants: groups of sampled trajectories, scored by the rewards below |
| `avoid_cheap/reward_fn.py`, `reward_dataset.py`, `maritime_raster.py` | Differentiable land and goal rewards on full-resolution rasters |
| `avoid_cheap/anchor_planner.py`, `anchor_diagnostic.py` | "Anchor" trajectories built from the reward rasters, used for exploration in RL |
| `avoid_cheap/inference.py`, `roadmap_inference.py`, `inference_apf_astar.py`, `astar_planner.py` | Inference guided by an A*/APF roadmap around the coastline |
| `avoid_cheap/inference_direct.py` | Single-goal closed-loop inference without the roadmap |
| `avoid_cheap/preparedataset.py` | Scenario XML → training windows (history, neighbours, land polygons, goal) |
| `avoid_cheap/model/` | The diffusion transformer (DiT blocks, DPM-Solver sampling), ported from HDP-navsim |
| `avoid_cheap/checkpoint_contract.py` | Checkpoint compatibility checks (contract 5) |
| `avoid_cheap/compare_checkpoints.py` | How much RL changed a checkpoint |
| `avoid_cheap/tests/` | pytest suite |
| `avoid_cheap/avoid_cheap/` | A later copy of the package (24–29 Nov): anchor inspection and plots, scene labels and flags, a map-input diagnostic, with its own unittest files. It is the step towards `avoid_fixed`. |

## Setup

```bash
git clone -b avoid_cheap https://github.com/akshat-1/Marine-Diffusion-Planner.git marine-avoid-cheap
cd marine-avoid-cheap
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists the versions the tests were run with (CPU). Training needs a CUDA build of the same torch
version.

## Data

No data is included. The scripts read a directory of CommonOcean scenario XML files with land as static obstacles,
for example from the AIS pipeline on the `avoid_fixed_rudra` branch (`Marine_Diffusion_Planner/`). Pass the directory
with `--scenario-dir`, or set `SCENARIO_DIR`.

## Running

Run from the clone's root, so that `avoid_cheap` is importable. Every script has `--help`.

```bash
# base training; checkpoints go to avoid_cheap/weights_avoid_cheap/
python -m avoid_cheap.train_goal --scenario-dir /path/to/scenarios

# RL post-training from a base checkpoint; checkpoints go to avoid_cheap/weights_avoid_cheap_rl/
python -m avoid_cheap.train_rl --scenario-dir /path/to/scenarios --checkpoint /path/to/base.pt

# closed-loop inference on one scenario
python -m avoid_cheap.inference_direct --xml scenario.xml --checkpoint base.pt --goal-x 10000 --goal-y 5000
python -m avoid_cheap.inference --xml scenario.xml --checkpoint base.pt   # roadmap-guided
```

## Tests

```bash
pytest avoid_cheap/tests      # 77 passed, 2 failed
cd avoid_cheap && python -m unittest avoid_cheap.test_anchor_planner avoid_cheap.test_anchor_inspect \
    avoid_cheap.test_anchor_trainer_helpers avoid_cheap.test_anchor_visualize avoid_cheap.test_rl_fix_utils \
    avoid_cheap.test_rl_weighting avoid_cheap.test_summarize_diagnostics      # the later copy: 88 tests, OK
```

The two failures are in `tests/test_reward_raster_cache.py`: `test_memory_and_disk_cache_hits_do_not_rebuild` and
`test_concurrent_atomic_writers_leave_one_valid_entry`. They fail the same way in the original folder. They are left
as they are, because this branch is a snapshot.

## Not in this branch

Only Python sources are published. Left out:

- model weights and checkpoints, training logs and run outputs (plots, result files);
- scenario data and other data files;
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
