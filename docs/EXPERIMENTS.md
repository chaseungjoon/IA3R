# Reproduce the experiments

Run these commands from the repository root after [installing the workspace](../README.md#quick-start).
The [research plan](PLAN_1222.md) has the study design and analysis.

- [CLVR wrist mapping](#clvr-wrist-mapping)
- [Multi-episode meeting run](#multi-episode-meeting-run)
- [Scenario A on DROID](#scenario-a-on-droid)
- [MuJoCo simulation](#mujoco-simulation)
- [Method summary](#method-summary)
- [Local data and generated files](#local-data-and-generated-files)

## CLVR wrist mapping

All `ia3r` commands default to `--config configs/clvr.yaml`. Each one writes a new directory `outputs/ia3r/clvr/<command>[_NN]`. That directory contains the outputs plus `config.resolved.yaml` and `run_manifest.json`.

1. **Reproduce 11/30.** This rebuilds the uniform 5 mm FK map from regenerated 640×360 frames and evaluates it with the baseline rules. The expected result is 19,683 points, 66.0% overlap and 6.75 mm MAE. Tiny differences can come from voxelizing float32 coordinates.

   ```bash
   bash scripts/setup_data.sh clvr-1130
   uv run --locked ia3r reproduce --config configs/clvr_reproduce_1130.yaml
   ```

2. **Native-resolution frames.** This reruns the baseline with 1280×720 stereo on the same 32–120 / stride 4 window and the same 19/4 split, downloading the public episode into `baseline/data/` when needed.

   ```bash
   bash scripts/setup_data.sh clvr
   ```

3. **Choose the manual ROI (B) and check the approach path (C).** The command writes top and side views of the fused cloud with the executed TCP path, the shifted path and the manual box. Put the cup-plus-approach box in `roi.manual_box_m`, or try one first with `--manual-box XMIN YMIN ZMIN XMAX YMAX ZMAX`. Check that `roi.path.tcp_offset_m` puts the path end at the cup.

   ```bash
   uv run --locked ia3r roi-preview
   ```

4. **Memory table (PLAN.md §3).** Each condition runs in a fresh process: one frame raw, all fusion frames raw, uniform 5 mm, and manual-ROI adaptive. The command reports resolution, dtype, valid points before and after masking, final points, map MiB and peak RSS. It also writes the theoretical table.

   ```bash
   uv run --locked ia3r memory
   ```

5. **Comparison (PLAN.md §5).** This builds maps A–D at the uniform map's point budget and evaluates all of them on the same held-out views and the same fixed evaluation ROI. It writes the results table and the comparison figure.

   ```bash
   uv run --locked ia3r compare
   ```

For the original A/B comparison, set `methods: [uniform, manual]`.

The setup commands print their output directories. When a frames run already exists, setup
appends a numbered suffix. Pass the printed path to the relevant `ia3r` command with
`--frames-run <path>`. To prepare native frames from a local cache, use the existing
episode directory and keep its `SN<serial>.conf` alongside the data.

```bash
episode='baseline/data/episodes/CLVR/success/2023-08-06/Sun_Aug__6_19:10:50_2023'
bash scripts/setup_data.sh clvr --episode-dir "$episode" --download-cap-gib 0
```

## Multi-episode meeting run

[The December 8 meeting report](meeting/1208/IA3R_meeting_1208.pdf) uses the native DROID episodes and fusion-only box
annotations in [the cohort config](../configs/meeting_episodes.yaml). The study runs stereo preparation,
matched-budget comparison, memory measurement, and the original CLVR mask as a historical check.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python scripts/run_meeting_experiment.py
```

The run writes `study.json`, `per_episode.csv`, `per_frame.csv`, and the source manifests and plots under
`outputs/ia3r/meeting_uncapped/study` (or its next numbered directory). Use `--reuse-frames <frames-root>` to
reuse prepared data from a matching run. Keep its raw episodes in `baseline/data/episodes/` for the path ROI.
To reprint the report, open [the meeting HTML](meeting/1208/meeting.html) in Chrome and
use the document's print layout. The figure scripts take an output PNG path, and `ab_fig.py` also takes the
original CLVR episode's uncapped `compare` directory as its first argument.

## Scenario A on DROID

Scenario A studies tools and utensils being removed from holders (PLAN.md §7–8). Use
[the tracked cohort](../configs/scenario_a_episodes.yaml) to reproduce the study.

```bash
bash scripts/setup_data.sh scenario-a --skip-lerobot
```

The raw mirror is about 9 GiB. Omit `--skip-lerobot` to also download the LeRobot subset
(about 0.6 GiB). To rerun cohort selection for review, use
`uv run --locked python scripts/select_scenario_a.py --output data/droid/scenario_a_candidates.yaml`.
Pass the resulting config with `--episodes` to download that selection.

The commands below use the paths expected by the downstream configs. Start with new output
directories. On a rerun, the baseline runner appends a suffix. Point the annotation
script's `--baseline` and `--target-baseline` flags and
[the evaluation config](../configs/scenario_a_evaluation.yaml) at the new runs.
The annotation, evaluation-region and comparison commands rewrite their output tables.
Allow disk space for derived frames and maps. Use `--no-frame-clouds` on the baseline runner
to skip its per-frame PLY files.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python scripts/run_scenario_a_baseline.py \
  --output outputs/scenario_a/baseline_01 --jobs 6
uv run --locked python scripts/annotate_scenario_a_episodes.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python scripts/run_scenario_a_baseline.py \
  --windows outputs/scenario_a/episode_table/target_windows.yaml --output outputs/scenario_a/target_window --jobs 6
uv run --locked python scripts/annotate_scenario_a_episodes.py --target-baseline outputs/scenario_a/target_window
uv run --locked python scripts/define_scenario_a_eval_regions.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python scripts/compare_scenario_a_roi.py --jobs 8
```

### DROID methods and outputs

- **Selection.** The task rule (`ia3r.droid_index`) gives 59 LeRobot `cadene/droid` tasks and 62 episodes.
  - Each episode is matched to a DROID Raw 1.0.1 folder in three steps: its task string is looked up in the `KarlP/droid` annotations, the raw `trajectory_length` must be one longer than the LeRobot length, and the LeRobot `observation.state` must equal the raw cartesian and gripper states.
  - 41 episodes resolve this way. The other 21 have no folder in Raw 1.0.1 (most are ILIAD/IRIS IDs absent from the release) and stay LeRobot-only.
- **Download.** Every resolved episode's raw folder is mirrored in full: `trajectory.h5`, the wrist and exterior SVO (stereo), and the mono and stereo MP4s.
  - The downloader also fetches the Stereolabs `SN<serial>.conf` for all three cameras and the LeRobot parquet and videos of all 62 episodes.
  - Reruns skip files that are already complete.
- **Study.** Settings are in `configs/scenario_a_baseline.yaml` and `configs/baseline_scenario_a.yaml`.
  - droid-fusion builds native 1280×720 wrist RGB-D frames and FK poses for every observation of the approach window: after the stereo calibration frames, up to 4 observations before the first gripper change. Every 5th frame is held out.
  - The workspace uses the robot's reach envelope. It is a sphere around the shoulder (joint 2) axis at `[0, 0, 0.333]` m with radius 1.018 m: the 0.855 m maximum flange reach from the Franka datasheet plus the 0.163 m maximum Robotiq 2F-85 height. No part of the robot can touch a point outside it. Write it as `roi: {center_m: [...], radius_m: ...}` in a droid-fusion config.
  - `ia3r.baseline_study` then writes one base-frame PLY per frame and the growth of the fused map.
  - It also writes the uniform 5 mm map, a dense 2 mm reference map from the same frames, and a voxel sweep.
  - Each map gets held-out reprojection coverage and MAE over the whole masked workspace, nearest-neighbor distances to the reference, and bytes.
  - Cohort tables are `episodes.csv`, `maps.csv`, `per_frame.csv`, `study.json` and `summary.md` under `outputs/scenario_a/baseline[_NN]`. The commands above write the reach-envelope run to `outputs/scenario_a/baseline_01`. The original archived run used the box `[-0.1, -0.9, -0.6, 1.1, 0.9, 1.0]`.
- **Episode table (PLAN.md §8.1).** `scripts/annotate_scenario_a_episodes.py` fills the table for the completed episodes of `baseline_01`.
  - Video-read columns and the thresholds are in `configs/scenario_a_episode_labels.yaml`: target, holder, neighbouring tools, grasped part, target close and failed earlier closes.
  - The script measures the rest from `trajectory.h5`, FK and the baseline frames and maps:
    - gripper closes with their lift, the approach start and the input window
    - the box between the Robotiq pads at the target close, with each window frame's own depth points in the box and, when the box is empty, the reason
    - the first frame at which the box has points ("occlusion clears")
    - 5 mm and 2 mm map points in the box
  - Outputs are `episodes.csv`, `per_frame.csv`, `study.json`, `table.md` and `target_windows.yaml`.
  - Window mismatch means the target close comes more than 20 observations after the first gripper change (retries, a pre-close, a different first object). Two fixes are applied to these episodes:
    - A: `target_windows.yaml` gives a window from the previous close's reopening (g < 0.3) to the target close − 4. `run_scenario_a_baseline.py --windows` re-runs only those episodes on it. `--target-baseline` then scores the target box on that run (`a_*` columns).
    - B: the box at the first failed close, scored against the original window (`b_*` columns).
- **Evaluation region (PLAN.md §8.3).** `scripts/define_scenario_a_eval_regions.py` fixes one region per episode from FK and the episode table. Settings are in `configs/scenario_a_evaluation.yaml`.
  - contact: the box between the open pads at the target close.
  - passage: the open Robotiq 2F-85 envelope (from the MuJoCo Menagerie model) at every observation from the input-window start to the target close, grown by 2 cm.
  - The region is contact ∪ passage, built with `ia3r.roi.gripper_region`. Window-mismatch episodes use the target-window run.
  - Outputs are `regions.json`, `episodes.csv` (map points and held-out pixels per part), `per_frame.csv`, `summary.md` and overlays in `previews/`.
- **ROI comparison (PLAN.md §8.3).** `scripts/compare_scenario_a_roi.py` compares maps at the uniform 5 mm point budget (±5%) on every episode. Settings are in `configs/scenario_a_comparison.yaml`.
  - Held-out frames are re-selected with a gap (`ia3r.frames.spaced_split`): the middle observation of every 10 is held out and the 2 on each side are dropped.
  - Input cleaning, applied to every map and to the held-out views:
    - The body is palm and finger boxes measured from the Menagerie mesh (`ia3r.decisions.GripperBody`).
    - Self silhouette: the distal finger boxes (+1 cm) projected through `T_E_C` are marked invalid in every view. This is depth-independent; fingertip depth is often wrong near the 0.15 m stereo minimum.
    - Each frame's points inside the open body at its own pose (+1 cm) are removed.
    - Free-space check (`ia3r.frames.see_through`): a point is dropped when at least 2 fusion views, 3 or more observations from its own frame, see more than 2 cm past it, and those outnumber the views that agree.
  - Maps: uniform 5 mm, contact ROI (pad box at the target close + 2 cm), approach ROI (the evaluation passage, offline oracle), both ROIs shifted 0.12 m sideways as controls, and the 2 mm reference.
  - Metrics: ① held-out reprojection in the region and its contact part, ② nearest-neighbour distance to the reference in the region, ③ signed clearance of the gripper body at every approach pose vs the reference, false collisions (a point > 5 mm inside the body) on the recorded approach more than 10 cm from the grasp, where it was collision-free, and the point spread between the pads vs the reference and the held gripper opening.
  - Outputs are `maps.csv` (episode × map), `episodes.csv`, `clearance.csv`, `per_view.csv`, `summary.md` (medians, paired win/loss with sign tests) and `figures/paired_differences.png`.
## MuJoCo simulation

The simulation uses synthetic scenes and the pinned Robotiq 2F-85 model. Install the locked
MuJoCo and GPU groups, fetch the model, then run one scene before starting a study.

```bash
bash scripts/bootstrap.sh --group sim --group gpu
bash scripts/setup_assets.sh menagerie
uv run --locked --group sim --group gpu python scripts/simulate_scenario_a.py \
  --scenes 1 --jobs 1 --gpu-slots 1 --output outputs/scenario_a/sim_smoke
```

Rendering uses EGL by default, and CGL on macOS. The GPU group installs PyTorch for CUDA 13, which
requires a compatible NVIDIA driver, or on macOS the build that runs on the Apple GPU (MPS). See
[the macOS notes](../README.md#macos-apple-silicon). On a machine without either GPU, use only
`--group sim` and pass `--cpu` to the simulation. Stereo depth uses OpenCV SGBM on the CPU
to preserve parity with DROID.

The December 15 study used 60 development scenes at seed 0 and 400 held-out scenes at seed 1.
Use the one-scene timing and available memory to size these longer runs.

```bash
uv run --locked --group sim --group gpu python scripts/simulate_scenario_a.py \
  --jobs 8 --gpu-slots 1 --output outputs/scenario_a/sim_step7_fixed
uv run --locked --group sim --group gpu python scripts/simulate_scenario_a.py \
  --jobs 8 --gpu-slots 1 --seed 1 --scenes 400 --output outputs/scenario_a/sim_step7_eval
uv run --locked python scripts/diagnose_scenario_a_abstention.py outputs/scenario_a/sim_step7_fixed
```

### Simulation methods and outputs

- **Simulation (PLAN.md §8.3 step 6).** The simulation repeats the same-budget comparison with known
  geometry and executes the chosen grasps in physics. See [simulation settings](../configs/scenario_a_sim.yaml).
  - Each seeded scene is a utensil crock with one free target tool and static neighbours, all boxes. The nominal grasp is the true handle grasp plus detector-like noise; ROIs are built from it. 40 wrist frames give ideal (rendered) depth and SGBM stereo depth with the DROID baseline settings, cleaned as in the ROI comparison.
  - Maps: uniform 5 mm, contact and approach ROIs and their shifted controls at the same budget, and the 2 mm reference. Geometry metrics compare them with the true surfaces in the descent region and the true pad region.
  - Planner (`ia3r.decisions.choose_grasp`): the same for every map and for the true surfaces. Of 525 candidates around the nominal grasp, it keeps those whose straight swept body clears every point by 2 mm and that pass `closing_check`, then maximises min(clearance, 5 mm) with ties going to the candidate nearest the nominal. The body is `Scene.hull_boxes`: exact boxes per 10 mm slice of the open gripper's collision hulls.
  - Every choice (and the unplanned nominal) is executed: success = lifted 10 cm with both pads on the target; clean = also no other contact on the way in and the target not pushed.
  - Outputs are `maps.csv` (scene × depth condition × map/planner), `scenes.csv`, `config.json`, `summary.md` (medians, paired sign tests, per-scene outcomes), `figures/sim_comparison.png` and `candidates/scene_NNN.npz` (every candidate's checks on every map and on the true surfaces).
  - GPU (`ia3r.gpu`): swept clearance, closing check, voxel budget search, ROI membership and the free-space check run on CUDA or MPS when torch is installed (`--cpu` turns this off). `tests/test_gpu.py` checks each kernel against its CPU version. SGBM stays on the CPU, because a CUDA matcher computes different depth. A scene takes about 55 s instead of 263 s. Rerunning the step-6 seed gives the same abstentions, successes, completeness and width errors. Stereo inputs vary by a few points between runs even on the CPU.
  - Memory: each worker holds about 4–5 GB of RAM and one CUDA context. Workers take turns on the GPU through `--gpu-slots` (default 3; use 1 with 8 workers on a 12 GB card). On a 60 GB machine use at most 8 workers, and cap the run, e.g. `systemd-run --user -p MemoryMax=44G -p MemorySwapMax=0 …`, so that a run over budget is killed instead of the desktop session.
- **Abstention diagnosis (PLAN.md §8.3 step 7).** `scripts/diagnose_scenario_a_abstention.py <sim output>` reads the candidate dumps. For every map it counts how often each check (clearance ≥ 2 mm, ≥ 5 points between the fingers, pad contact, one cluster) rejects candidates that are feasible on the true surfaces. For every abstention it also reports which single check, if dropped, would leave a feasible candidate. Two fixes came out of the seed-0 diagnosis and were fixed before the seed-1 run:
  - `camera.depth_offsamples: 0`: ideal depth is rendered with one sample per pixel. MuJoCo's default 4× multisampled depth put silhouette pixels in front of every surface, and one such point blocked all truth-feasible candidates of a scene. RGB and the stereo pair stay multisampled.
  - `grasp.pad_rules: [strict, zone]`: both pad-contact rules run side by side (rows `ideal`, `stereo` and `ideal+zone`, `stereo+zone`). `zone` looks for the outermost points only at the pads' height. A wrist camera coming from above sees a handle's whole top but often only one side at pad height, and the strict rule then rejects grasps the pads would close fine.

## Method summary

| Item | Rule |
| --- | --- |
| Input | Baseline `frames/*.npz`: rectified left RGB, metric axial depth (m, NaN = invalid), K. `camera_poses.npz` supplies `T_B_C = FK(q) @ T_E_C`. `frame_selection.csv` supplies the fusion and held-out split. |
| Masks | Valid depth, rows in `[0, 0.73)` of the image, and the base-frame workspace's X/Y bounds. The workspace uses `null` for open Z bounds. The historical reproduction config restores the 11/30 Z bounds. The same masks apply to every map and to the evaluation. Pixels are back-projected at `masks.pixel_stride` (default 1). |
| A · uniform | 5 mm voxels on a grid anchored at the base origin. Each voxel stores the mean XYZ and RGB of its points. Its point count is the budget. |
| B · manual | A base-frame box around the cup and the approach space, chosen from the accumulated fusion cloud. |
| C · path | A tube around the executed TCP path (`panda_link8` + `tcp_offset_m`) from the first fusion observation to the first gripper change. Radius = gripper width / 2 + margin. This path is the **offline oracle** (the executed future trajectory) and is labeled as such. |
| D · shifted path | C translated sideways by `shift_m`, perpendicular to the approach in the xy plane. Same radius, same budget. |
| Budget | Each point goes to exactly one side of its map's ROI: inside (inner voxel) or outside (outer voxel). All adaptive maps share one inner voxel: the first candidate in `inner_voxel_candidates_m` for which every map reaches the budget within ±5% with outer voxel ≤ `max_outer_voxel_m`. The outer voxel is found by bisection. The results include maps that miss the budget. |
| Evaluation | Each map is reprojected into every held-out view with the same K, FK pose, z-buffer (nearest depth wins) and splat. The evaluation ROI is fixed for all methods (`roi.evaluation`, default the manual box). Metrics include ROI coverage, ROI MAE, MAE on pixels covered by every map, outside-ROI coverage, and the fraction of observed ROI pixels where the map is over 30 mm farther away. A whole-workspace check with the 11/30 evaluation rule is reported alongside. |

The units are meters throughout. `T_A_B` maps coordinates from frame B into frame A. The base frame is `panda_link0`.

## Outputs

| Command | Files |
| --- | --- |
| `compare` | `results.md` (PLAN §5.4 table), `results.json`/`.csv`, `per_frame.csv`, `fusion_frames.csv`, `clouds/{uniform,manual,path,shifted_path}.ply` (with a `roi` flag), `figures/comparison.png` |
| `memory` | `memory.md` (PLAN §3 tables), `results.json`/`.csv`, `per_frame.csv` |
| `roi-preview` | `figures/roi_preview.png`, `roi_preview.json`, `clouds/fusion_uniform.ply` |
| `reproduce` | `reproduce.json` (reproduced vs archived), `per_frame.csv` |

## Known limitations and checks before reporting

- `roi.path.tcp_offset_m` approximates the Robotiq 2F-85 fingertip offset. Check it in `roi-preview` before trusting C and D.
- The peak RSS from `ia3r memory` covers map building from cached frames. Decoding and stereo depth run in the baseline, whose peak RSS comes from `runtime.json` and appears in `memory.md`.
- The stereo parameters were tuned at 640×360. The native run keeps them unchanged, so look at the valid-pixel fraction in `frame_selection.csv`.
- Held-out wrist reprojection measures observational consistency and representation quality. Task success (grasp, clearance) and absolute shape error need follow-up evaluation (PLAN.md §5.4).

## Local data and generated files

| Path | How to recreate it |
| --- | --- |
| `baseline/data/episodes/` and `baseline/data/derived/` | Use `scripts/setup_data.sh clvr`, `clvr-1130`, or `iris-1130`. The meeting run downloads its other episodes as needed. |
| `data/droid/raw/1.0.1/` and `data/droid/lerobot/` | Use `scripts/setup_data.sh scenario-a`. The manifest at `data/droid/scenario_a_download.json` lists the files included in that invocation. |
| `data/droid/meta/` | Rerun `scripts/select_scenario_a.py` to cache discovery metadata. The tracked cohort already contains the selection used in the study. |
| `data/droid/derived_cache/` | Run the Scenario A baseline. |
| `data/sim/menagerie/` | Use `scripts/setup_assets.sh menagerie` for the pinned Robotiq model. |
| `baseline/external/` | Use `scripts/setup_assets.sh baseline-references` for the optional provenance checkouts. Git LFS objects stay as pointers. |
| `baseline/outputs/` and `outputs/` | Regenerate from the experiments above. The committed meeting reports include the figures shown at each meeting. |

The DROID scripts fetch public releases over HTTPS and reuse completed downloads. The
historical `baseline/data/probe/` logs are local scouting records. The [baseline report](../baseline/reports/EXPERIMENT_REPORT.md)
and [source notes](../baseline/reports/SOURCES.md) preserve the episode IDs, parameters and findings.
