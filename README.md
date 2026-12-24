# Marine Diffusion Planner: `avoid_fixed_rudra` branch

This branch holds the current code (24 December 2026). It contains the `avoid_fixed` package, continued, plus the
AIS pipeline that builds the training scenarios (`Marine_Diffusion_Planner/`).

- The first commit is the code as it was before the fixes from the code review of 24 December 2026.
- The second commit holds that review's fixes, listed under "Fixes from the 24 December 2026 review".

The planner is the Hyper Diffusion Planner on `main`: a diffusion transformer, trained on CommonOcean scenarios built
from AIS ship tracks. It takes the own ship's recent track, the ships around it, the nearby land and a goal point, and
samples the ship's future trajectory.

Compared with the `avoid_fixed` branch, this branch adds:

- detours learned from the model's own rollouts behind land;
- audits and cleaning of the synthetic training windows;
- frozen training windows: each window is stored once as a verified tensor with a checksum, and training reads only
  those bytes;
- mid-training with a detour-level curriculum, several window stores, a clearance-map encoder (`--land-map 1`) and
  the own ship's size (`--ego-size 1`);
- paired evaluation statistics, encoder and perception probes, and a rollout benchmark.

## Pipeline and layout

The planner code is in `avoid_fixed/`; the AIS pipeline is in `Marine_Diffusion_Planner/`.

| Step | Files |
|---|---|
| 1. AIS → scenarios | `Marine_Diffusion_Planner/run.py` (the orchestrator), `PreprocessAISdata/convertformatmain.py`, `SceneriosGenerator/aisdatageneratoroffline.py`; `avoid_fixed/gen_day.py` for one day and time segment (set `GEN_DIR=$PWD/Marine_Diffusion_Planner`) |
| 2. Base model | `train_goal.py`, `preparedataset.py`, `mixed_data.py`, `goal_loss.py` |
| 3. Synthetic detours | `synth_apf_astar.py` (A*/APF teacher); `synth_rollout.py` → `rollouts_to_xml.py` → `build_rollout_pool.py` (model rollouts), `verify_rollouts.py`. Audits: `audit_synthetic.py`, `audit_dataset.py`, `audit_detour.py`, `audit_detour_windows.py`, `audit_history_land.py`. Cleaning: `clean_history_land.py`, `build_synth_mix.py`, `prune_scenarios.py` |
| 4. Frozen windows | `freeze_windows.py` (write, merge, recheck, compact), `frozen_pool.py` (read), `check_frozen_pool.py`, `render_frozen.py` |
| 5. Mid-training | `train_midtrain_v2.py`, with `guidance.py` and `buffer_rule.py` |
| 6. RL post-training | `train_rl.py`, `label_scenes.py`, `scene_flags.py`, `reward_fn.py`, `maritime_raster.py`, `anchor_planner.py`; older variants `train_rl2.py`, `train_rl_fix.py` |
| 7. Evaluation | `run_inference_batch.py`, `inference_direct.py`, `eval_buffer.py`, `guide_eval_stats.py`, `bench_rollouts.py`, `encoder_clearance_probe.py`, `diagnostics/perception_audit.py` |
| Shared | `model/` (the diffusion transformer, `ClearanceMapEncoder`, `EgoSizeEmbed`), `checkpoint_contract.py`, `splits.py` (the hold-out split), `geom_guard.py` (land checks that fail closed) |
| Other | the scaling study (`sample_cache.py`, `train_scaling.py`, `scaling_report.py`), diagnostics (`diagnose_*.py` and others), tests (`test_*.py`, `tests/`) |

`Marine_Diffusion_Planner/` also holds the trainers and evaluation scripts of the first planner (`train.py`,
`train_goal.py`, `train_rl.py`, `train_warmup.py`, `evaluate.py`, `run_*_evaluation.py` and others).
`train_avoid.py` needs a `legacy_avoidance/` runtime that is not part of this code, and it stops with an error
without it.

## Setup

```bash
git clone -b avoid_fixed_rudra https://github.com/akshat-1/Marine-Diffusion-Planner.git marine-planner
cd marine-planner
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` covers the planner, training, evaluation and the tests, at the versions the tests were run with
(CPU). Training needs a CUDA build of the same torch version.

The AIS pipeline has its own pinned list, `Marine_Diffusion_Planner/requirements_gpu.txt` (numpy 1.26.4 with pyarrow
14.0.2), so give it its own environment. With a pyarrow built for numpy 2, `run.py` fails at import.

## Data

No data is included.

The training scenarios are CommonOcean XML files with land as static obstacles. `Marine_Diffusion_Planner/run.py`
builds them from raw AIS files:

```bash
python Marine_Diffusion_Planner/run.py --raw-dir /path/to/raw_ais --output-dir /path/to/scenarios \
    --skip-gdrive-download --skip-gdrive-upload
```

The pipeline needs an OpenStreetMap coastline shapefile, `lines.shp`, such as the `coastlines-split-4326` download
from osmdata.openstreetmap.de. `run.py` searches `<scratch-dir>/Local_Temp_Data` and its own folder, including
subfolders, for `lines.shp` or for a `coastline-split.zip` that holds it. If neither is found and `COASTLINE_ZIP_ID` is set, it downloads that Google
Drive file.

Base training and RL read the scenario XMLs directly (`--scenario-dir`, or `SCENARIO_DIR`). Mid-training reads its
synthetic windows from the frozen stores of steps 3–4.

## Running

Run from the clone's root. Every script has `--help`; the options below are only the main ones.

```bash
# 2. base model
python -m avoid_fixed.train_goal --scenario-dir DATA --weight-dir runs/base

# 3. synthetic detours from model rollouts
python -m avoid_fixed.synth_rollout --checkpoint base.pt --scenario-dir DATA --out-dir rollouts
python -m avoid_fixed.rollouts_to_xml --rollouts "rollouts/rollouts_*.jsonl" --sources DATA --out-dir rollout_xml
python -m avoid_fixed.build_rollout_pool --xml-dirs rollout_xml --out-dir pool

# 4. freeze the windows once, write the sha256 manifest, re-verify every record
python -m avoid_fixed.freeze_windows --pool-dir pool --out-dir frozen
python -m avoid_fixed.freeze_windows --out-dir frozen --merge
python -m avoid_fixed.freeze_windows --out-dir frozen --recheck

# 5. mid-training on the frozen windows; several stores: --frozen-dir A:B
python -m avoid_fixed.train_midtrain_v2 --scenario-dir DATA --frozen-dir frozen --init-ckpt base.pt \
    --weight-dir runs/mid --land-map 1 --ego-size 1

# 7. evaluation
python -m avoid_fixed.run_inference_batch --checkpoint mid.pt --scenario-dir DATA --out results
python -m avoid_fixed.guide_eval_stats --dumps "base=base_rows.npz;mid=mid_rows.npz" --out stats
```

For the detour-level curriculum, first run `freeze_windows --out-dir frozen --relevel`, which writes
`FROZEN_v3.json`. Then train with `--frozen-levels v3 --curriculum-passes 0.5:1.0`. The per-scene rows for
`guide_eval_stats` come from `train_midtrain_v2 --guide-eval-dump`.

## Tests

```bash
pytest -q avoid_fixed/test_*.py avoid_fixed/tests    # 150 passed, 5 skipped
```

The 5 skipped tests are in `tests/test_rollout_pool.py`. They need `ROLLOUT_XML_DIR`, a folder of rollout XMLs; with
the set used here, 4 of them ran and passed.

## Fixes from the 24 December 2026 review

These are in the second commit, and the tests run on CPU.

1. **Land checks fail closed** (`geom_guard.py`).
   - Before: shapely errors on a broken coastline polygon were swallowed. The clearance raster
     (`buffer_rule.land_clearance_raster`) left that piece of land out, and a failed polygon repair raised an exception.
     The closed-loop land and collision checks (`inference_direct.py`) counted the step as clear.
   - Now: these checks fall back to the polygon's raw outline, using numpy and GDAL without a GEOS repair (which can
     hang on large coastlines). An outline that cannot be read counts as land.
   - Every error is counted. The counts are reported as `geometry_errors` in the inference results and in the
     batch summary. `preparedataset.py` keeps its decision for such windows, but now counts the errors.
   - Test: `test_geom_guard.py`. The fallbacks agree with shapely on at least 99.5 % of raster cells and on 900
     random intersection cases. In addition, 352 rasters from 40 real scenes came out byte-identical to the old code.
2. **One hold-out split** (`splits.py`). Six modules each had a copy of the 30 % evaluation hold-out rule; all now
   call `splits.eval_holdout`. `test_splits.py` checks that the six users and two independent implementations agree.
3. **Resume** (`train_goal.py`).
   - Before: a NaN checkpoint silently started training from scratch.
   - Now: resume tries the checkpoints from newest to oldest and skips unreadable or NaN files. If none is usable,
     training stops unless `--fresh-on-unusable-checkpoint` is given.
   - Test: `test_resume_checkpoint.py`.
4. **Atomic snapshots** (`train_midtrain_v2.py`). Epoch snapshots are written to a temporary file and then renamed.
5. **Bootstrap memory** (`guide_eval_stats.py`). The bootstrap draws in blocks of up to 4 M elements, with the same
   results as the single draw. Tests in `test_guide_eval_stats.py` also cover McNemar and the paired summary.
6. **No personal fallback**. A missing `$USER` no longer falls back to a fixed account name in the default data
   paths.
7. **`Marine_Diffusion_Planner/run.py`**. A failed generation no longer marks its raw file as done, so the raw file is
   no longer deleted. It also fixes a `NameError` (an undefined `saved_stats`) on the line that marks a file done.
8. **`tests/test_rollout_pool.py`**. The two-store check now works when one half is empty.

Open items from the same review:

- checkpoints do not record the code revision (a new field must stay outside the contract metadata, which has to
  match exactly);
- RL does not yet load the clearance-map encoder and own-ship size of mid-training;
- `train_midtrain_v2.main()` is not yet split into a library and a thin CLI;
- the older scripts are not yet moved to a `legacy/` folder;
- there are no unit tests yet for the `eval_buffer` strata and the curriculum gate;
- the lint pass has not been done.

## Not in this branch

Only Python sources and the pipeline's requirements file are published. Left out:

- model weights and checkpoints, training logs and run outputs (plots, result files);
- scenario data, window stores and other data files;
- cluster job scripts and cluster setup files, scripts that move data between machines, and internal notes.

In the published files, a fallback account name, personal and cluster paths, Google Drive links and job numbers were
removed or replaced with neutral values. Examples: `/scratch/{user}` is the default data location; the Drive folder
defaults of `run.py` are empty; the coastline file id is read from `COASTLINE_ZIP_ID`. Nothing else in the code was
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
