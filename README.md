# snu-vgi-IA3R · Interaction-Adaptive 3D Representation

> Given a fixed number of stored 3D points, does putting more of them where the robot is about to move or make contact preserve that region's shape better?

This repository holds the SNU-VGI experiments for this question on DROID wrist-camera data. [PLAN.md](PLAN.md) is the full plan (in Korean). The first step compares two kinds of map built from the same CLVR wrist RGB-D and FK poses:

- a **uniform** voxel map;
- **ROI-adaptive** maps with finer voxels inside a 3D region of interest and coarser voxels outside. Point counts are matched to the uniform map.

The 11/30 measured-joint FK fusion pipeline lives in [`baseline/`](baseline/). It regenerates RGB-D frames and camera poses. The new `ia3r` package builds and evaluates the maps from those frames.

## Layout

```text
PLAN.md                         research plan (SNU-VGI, 12/02)
configs/clvr.yaml               IA3R experiment: masks, budget, ROIs, evaluation
configs/clvr_reproduce_1130.yaml   sanity check against the archived 11/30 run
configs/baseline_clvr_native.yaml  baseline settings for native 1280x720 frames
configs/scenario_a_*.yaml, configs/baseline_scenario_a.yaml   scenario A cohort and baseline study
scripts/bootstrap.sh            install the locked workspace
scripts/prepare_frames.sh       baseline run → outputs/frames/clvr_native
scripts/{select,download}_scenario_a.py, scripts/run_scenario_a_baseline.py   scenario A pipeline
src/ia3r/                       frames · roi · sampling · evaluate · memory · experiment · figures · cli ·
                                droid_index · baseline_study
tests/                          synthetic end-to-end and unit tests
docs/ARCHITECTURE.md            data flow and design decisions (PLAN.md §4)
baseline/                       11/30 droid-fusion code, report, data cache and outputs
```

## Setup

You need [uv](https://docs.astral.sh/uv/). The root is a uv workspace containing `ia3r` and the baseline `droid-fusion` package. One locked Python 3.12 environment serves both.

```bash
bash scripts/bootstrap.sh
uv run pytest -q
```

`baseline/data/` (DROID episode cache), `baseline/external/` (pinned upstream checkouts) and `baseline/outputs/` (11/30 runs) are not tracked by git.

## First-step workflow

All `ia3r` commands default to `--config configs/clvr.yaml`. Each one writes a new directory `outputs/ia3r/clvr/<command>[_NN]`. That directory contains the outputs plus `config.resolved.yaml` and `run_manifest.json`.

1. **Reproduce 11/30.** This rebuilds the uniform 5 mm FK map from the archived 640×360 frames and evaluates it with the baseline rules. The expected result is 19,683 points, 66.0% overlap and 6.75 mm MAE. Tiny differences can come from voxelizing float32 coordinates.

   ```bash
   uv run ia3r reproduce --config configs/clvr_reproduce_1130.yaml
   ```

2. **Native-resolution frames.** This reruns the baseline with 1280×720 stereo on the same 32–120 / stride 4 window and the same 19/4 split, using the cached episode in `baseline/data`.

   ```bash
   bash scripts/prepare_frames.sh            # → outputs/frames/clvr_native
   ```

3. **Choose the manual ROI (B) and check the approach path (C).** The command writes top and side views of the fused cloud with the executed TCP path, the shifted path and the manual box. Put the cup-plus-approach box in `roi.manual_box_m`, or try one first with `--manual-box XMIN YMIN ZMIN XMAX YMAX ZMAX`. Check that `roi.path.tcp_offset_m` puts the path end at the cup.

   ```bash
   uv run ia3r roi-preview
   ```

4. **Memory table (PLAN.md §3).** Each condition runs in a fresh process: one frame raw, all fusion frames raw, uniform 5 mm, and manual-ROI adaptive. The command reports resolution, dtype, valid points before and after masking, final points, map MiB and peak RSS. It also writes the theoretical table.

   ```bash
   uv run ia3r memory
   ```

5. **Comparison (PLAN.md §5).** This builds maps A–D at the uniform map's point budget and evaluates all of them on the same held-out views and the same fixed evaluation ROI. It writes the results table and the comparison figure.

   ```bash
   uv run ia3r compare
   ```

The minimum deliverable for the meeting is A ↔ B. To run only those two, set `methods: [uniform, manual]`.

## Multi-episode meeting run

[The updated meeting report](docs/meeting/IA3R_meeting.pdf) uses the native DROID episodes and fusion-only box
annotations in [the cohort config](configs/meeting_episodes.yaml). The study runs stereo preparation,
matched-budget comparison, memory measurement, and the original CLVR mask as a historical check.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python scripts/run_meeting_experiment.py
```

The run writes `study.json`, `per_episode.csv`, `per_frame.csv`, and the source manifests and plots under
`outputs/ia3r/meeting_uncapped/study` (or its next numbered directory). Use `--reuse-frames <frames-root>` to
reuse prepared data from a matching run. To reprint the report, open `docs/meeting/meeting.html` in Chrome and
use the document's print layout. The figure scripts take an output PNG path, and `ab_fig.py` also takes the
original CLVR episode's uncapped `compare` directory as its first argument.

## Scenario A · uniform-map baseline

Scenario A covers taking a tool or utensil out of a holder (PLAN.md §7–8). Selection, download and the baseline study are scripted:

```bash
uv run python scripts/select_scenario_a.py      # → configs/scenario_a_episodes.yaml
uv run python scripts/download_scenario_a.py    # → data/droid/{raw/1.0.1,lerobot}, scenario_a_download.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/run_scenario_a_baseline.py --jobs 6
```

- **Selection.** The task rule (`ia3r.droid_index`) gives 59 LeRobot `cadene/droid` tasks and 62 episodes.
  - Each episode is matched to a DROID Raw 1.0.1 folder in three steps: its task string is looked up in the `KarlP/droid` annotations, the raw `trajectory_length` must be one longer than the LeRobot length, and the LeRobot `observation.state` must equal the raw cartesian and gripper states.
  - 41 episodes resolve this way. The other 21 have no folder in Raw 1.0.1 (most are ILIAD/IRIS IDs absent from the release) and stay LeRobot-only.
- **Download.** Every resolved episode's raw folder is mirrored in full: `trajectory.h5`, the wrist and exterior SVO (stereo), and the mono and stereo MP4s.
  - The downloader also fetches the Stereolabs `SN<serial>.conf` for all three cameras and the LeRobot parquet and videos of all 62 episodes.
  - Reruns skip files that are already complete.
- **Study.** Settings are in `configs/scenario_a_baseline.yaml` and `configs/baseline_scenario_a.yaml`.
  - droid-fusion builds native 1280×720 wrist RGB-D frames and FK poses for every observation of the approach window: after the stereo calibration frames, up to 4 observations before the first gripper change. Every 5th frame is held out.
  - `ia3r.baseline_study` then writes one base-frame PLY per frame and the growth of the fused map.
  - It also writes the uniform 5 mm map, a dense 2 mm reference map from the same frames, and a voxel sweep.
  - Each map gets held-out reprojection coverage and MAE over the whole masked workspace, nearest-neighbor distances to the reference, and bytes.
  - Cohort tables are `episodes.csv`, `maps.csv`, `per_frame.csv`, `study.json` and `summary.md` under `outputs/scenario_a/baseline[_NN]`.

## Method summary

| Item | Rule |
| --- | --- |
| Input | Baseline `frames/*.npz`: rectified left RGB, metric axial depth (m, NaN = invalid), K. `camera_poses.npz` supplies `T_B_C = FK(q) @ T_E_C`. `frame_selection.csv` supplies the fusion and held-out split. |
| Masks | Valid depth, rows in `[0, 0.73)` of the image, and the base-frame workspace's X/Y bounds. The workspace uses `null` for open Z bounds. The historical reproduction config restores the 11/30 Z bounds. The same masks apply to every map and to the evaluation. Pixels are back-projected at `masks.pixel_stride` (default 1). |
| A · uniform | 5 mm voxels on a grid anchored at the base origin. Each voxel stores the mean XYZ and RGB of its points. Its point count is the budget. |
| B · manual | A base-frame box around the cup and the approach space, chosen from the accumulated fusion cloud. |
| C · path | A tube around the executed TCP path (`panda_link8` + `tcp_offset_m`) from the first fusion observation to the first gripper change. Radius = gripper width / 2 + margin. This path is the **offline oracle** (the executed future trajectory) and is labeled as such. |
| D · shifted path | C translated sideways by `shift_m`, perpendicular to the approach in the xy plane. Same radius, same budget. |
| Budget | Each point goes to exactly one side of its map's ROI: inside (inner voxel) or outside (outer voxel). All adaptive maps share one inner voxel: the first candidate in `inner_voxel_candidates_m` for which every map reaches the budget within ±5% with outer voxel ≤ `max_outer_voxel_m`. The outer voxel is found by bisection. A map that misses the budget is reported, not dropped. |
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

## Development

```bash
uv run ruff check          # lint (ia3r and tests; baseline is excluded)
uv run pytest -q           # ia3r tests + baseline tests
```

CI (`.github/workflows/ci.yml`) runs both on every push.
