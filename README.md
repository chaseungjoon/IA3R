# IA3R · Interaction-Adaptive 3D Representation

IA3R studies whether a fixed 3D point budget can preserve more detail near a robot's approach
or expected contact. It compares uniform voxel maps with maps that allocate finer voxels to
a region of interest, using DROID wrist-camera recordings and MuJoCo grasping scenes.

## Start here

| Resource | What it covers |
| --- | --- |
| [Research plan](PLAN.md) | Current plan: problem, tasks, method, experiments (Korean) |
| [Plan up to 12/22](docs/PLAN_1222.md) | Earlier study design and results. `PLAN.md §n` in code and docs refers to this file |
| [Harder scenarios](docs/PLAN_1222.md#10-더-어려운-시나리오--1222-회의-피드백) | 12/22 feedback: YCB clutter, shelf, bin and thin-object scenes, pick and place, dynamic targets, GraspGenX candidates, uniform vs ROI-adaptive point clouds with six ROI placements on 400 scenes (PLAN.md §10; meeting slides [docs/meeting/1222](docs/meeting/1222/IA3R_1222.pdf)) |
| [December 15 meeting report](docs/meeting/1215/IA3R_1215_v2.pdf) | Scenario A in DROID and simulation. [HTML version](docs/meeting/1215/meeting_v2.html) |
| [December 8 meeting report](docs/meeting/1208/IA3R_meeting_1208.pdf) | The CLVR and multi-episode wrist mapping experiments |
| [Research talk](docs/presentation/201218-연구참여발표-차승준.pdf) | Slides and [talk script](docs/presentation/script.md) for the offline prototype |
| [Experiment guide](docs/EXPERIMENTS.md) | Data setup, reproduction commands, methods and outputs |
| [Architecture](docs/ARCHITECTURE.md) and [DROID fusion baseline](baseline/README.md) | Stereo depth, forward kinematics and the map evaluation pipeline |

## Quick start

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.
The locked Python 3.12 workspace installs both `ia3r` and its `droid-fusion` baseline.
The tests use synthetic inputs.

```bash
bash scripts/bootstrap.sh
uv run --locked pytest -q
```

To reproduce the first matched-budget comparison, fetch the public CLVR episode and generate
the native wrist RGB-D frames and camera poses. This workflow runs headlessly on the CPU.

```bash
bash scripts/setup_data.sh clvr
uv run --locked ia3r compare
```

The comparison writes `results.md`, per-frame metrics, point clouds and a comparison figure
under `outputs/ia3r/clvr/compare`. If setup prints a suffixed frames directory on a rerun,
pass its path to `ia3r compare --frames-run`.

### macOS (Apple silicon)

The same commands work on a Mac. Rendering uses CGL instead of EGL, and the simulation kernels and GraspGenX run on the
Apple GPU (MPS) instead of CUDA.

- MPS has no float64, so clearances are computed in float32. On one Scenario A scene every result matched the CPU to
  2e-5 mm, in 100 s instead of 417 s (Apple M6).
- Simulation workers use up to about 6.6 GB each. `--jobs` defaults to what fits in RAM (3 on a 24 GB Mac), so leave it
  out of the commands below.
- GraspGenX samples with the device's own random stream, so its candidates differ from a CUDA run with the same seed.
- The optical calibration check has a small macOS allowance (3.25 instead of 3.0 px at the 75th percentile). The CLVR
  episode needs it (3.10 px); the log warns whenever it is used.

## Data and assets

| Workflow | Setup command | Local destination |
| --- | --- | --- |
| CLVR native wrist mapping | `bash scripts/setup_data.sh clvr` | `baseline/data/`, `outputs/frames/clvr_native` |
| Historical CLVR and IRIS baselines | `bash scripts/setup_data.sh clvr-1130` or `bash scripts/setup_data.sh iris-1130` | `baseline/data/`, `baseline/outputs/` |
| Scenario A on DROID | `bash scripts/setup_data.sh scenario-a --skip-lerobot` | `data/droid/` (about 9 GiB raw, about 10 GiB with LeRobot) |
| MuJoCo simulation | `bash scripts/setup_assets.sh menagerie` | `data/sim/menagerie/` |
| Baseline source references | `bash scripts/setup_assets.sh baseline-references` | `baseline/external/` |
| YCB objects for the harder scenarios | `bash scripts/setup_assets.sh ycb` | `data/sim/ycb/` (0.85 GiB), `data/sim/ycb_mj/` |
| GraspGenX (CUDA, or MPS on macOS) with checkpoints | `bash scripts/setup_assets.sh graspgenx` | `external/GraspGenX/` (own venv, ~6 GiB incl. checkpoints and CUDA PyTorch) |

The harder-scenario study renders with EGL (CGL on macOS) and runs GraspGenX (one server process) and the clearance, free-space and
voxel-budget checks on the GPU; SGBM stays on the CPU:
`uv run --group sim --group gpu python scripts/harder_study.py --start 100 --scenes 100 --jobs 4` (≈10 s per scene on an
RTX 5070 with 4 workers; `--dynamic`, `--pick-place` for the modifiers). The rule-R2 threshold is calibrated on separate
scenes with `scripts/calibrate_unseen.py`. Follow-ups: `scripts/candidate_budget.py` (GraspGenX samples vs feasible
candidates), `harder_study.py --deep` (insertion depth the map allows), `--roi-variants` (six ROI placements plus a
shifted control and a 2 mm reference), `--num-grasps 4000 --keep -1` (every
candidate in the approach cone) and `scripts/clear_table.py` (clear a clutter scene object by object). The 12/22 meeting
figures and numbers are rebuilt by the scripts in docs/meeting/1222 (`roi_numbers.py`, `roi_variants_fig.py`,
`film_fig.py`, `scenes_fig.py`). For a CPU-only Linux machine set `render: {gl: osmesa}`
in configs/harder_scenarios.yaml and use `scripts/scenario_smoke.py` (GraspGenX with `--device cpu`).

Git ignores downloaded inputs, caches and generated runs. The [experiment guide](docs/EXPERIMENTS.md)
covers the optional simulation dependencies and how to regenerate results from the tracked configs.

## Repository layout

- [`src/ia3r/`](src/ia3r/) contains ROI geometry, point-budget matching, evaluation and simulation.
- [`baseline/`](baseline/) contains DROID stereo/FK fusion and the original experiment report.
- [`configs/`](configs/) holds the experiment settings, cohort definitions and episode labels.
- [`scripts/`](scripts/) provides data setup and experiment entry points.
- [`docs/meeting/`](docs/meeting/) contains reports, figures and figure-generation scripts.

## Development

```bash
uv run --locked ruff check
uv run --locked pytest -q
```

CI runs both checks on pushes and pull requests. Run the [GPU parity tests](tests/test_gpu.py)
with `uv run --locked --group gpu pytest -q tests/test_gpu.py` on a machine with CUDA or an Apple GPU.
