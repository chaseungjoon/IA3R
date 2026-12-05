# DROID wrist-camera point cloud fusion

> **Archived baseline (11/30).** This is the measured-joint FK fusion pipeline the IA3R project builds on (see the [root README](../README.md) and [PLAN.md](../PLAN.md)). It is a member of the root uv workspace, and `ia3r` reuses its geometry, I/O and evaluation code. Run the commands below from this `baseline/` directory. `bash scripts/bootstrap.sh` installs the shared root environment.

A CPU baseline for reconstructing static tabletop surfaces from public raw DROID episodes. It recovers wrist stereo depth, computes camera poses from the seven measured Franka joints and the recorded hand-eye calibration, then evaluates incremental point clouds on held-out observations.

## Setup and run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the project root. The bootstrap selects Python 3.12 and installs the locked environment into `.venv`. The core runs headlessly on CPU with OpenCV, NumPy, SciPy, h5py and Matplotlib.

```bash
bash scripts/bootstrap.sh
uv run pytest -q
bash scripts/run_experiment.sh
```

The script starts with a reviewed IRIS episode. Auto discovery also checks episode directories immediately under `data/local/` and can probe the public raw release by lab, date and episode if the preferred source fails. The default cap is 5 GiB across all attempted downloads, with up to five candidates and 50 GCS listing calls. Files are sized before download. The script accepts the same override flags as the CLI. Each rerun takes a new output directory suffix if its requested path exists and reuses matching input and RGB-D caches.

## Reproduce the measured runs

```bash
bash scripts/run_experiment.sh --output outputs/iris_final

uv run droid-fusion run --config configs/default.yaml \
  --episode-uri gs://gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-05/Mon_Jun__5_14:39:50_2023 \
  --output outputs/iris_from_uri

uv run droid-fusion run --config configs/default.yaml \
  --episode-uri gs://gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-08-06/Sun_Aug__6_19:10:50_2023 \
  --start-frame 32 --end-frame 120 --stride 4 --output outputs/clvr_final

uv run droid-fusion run --config configs/default.yaml --auto --output outputs/demo
```

After a run has populated the cache, inspect the resolved HDF5 schema, serial roles and local video mapping or rerun from the local directory.

```bash
episode='data/episodes/IRIS/success/2023-06-05/Mon_Jun__5_14:39:50_2023'

uv run droid-fusion inspect --config configs/default.yaml --episode-dir "$episode" \
  --output data/iris_schema.json

uv run droid-fusion run --config configs/default.yaml --episode-dir "$episode" \
  --voxel-size 0.01 --no-reference --output outputs/iris_10mm

uv run droid-fusion run --help
uv run python -m json.tool outputs/iris_final/metrics.json
```

A local episode needs one metadata JSON, `trajectory.h5`, the wrist SVO and the matching stereo MP4 or left mono MP4 in the native `recordings/` layout. The serial-specific `SN<serial>.conf` can be kept in the episode root or passed as `--calibration`. A missing factory file is retrieved from Stereolabs. For a cache-only run, keep the factory file alongside the local episode and set `--download-cap-gib 0 --no-reference`. Pass `--reference-role ext2` to use the second exterior camera. Setting `--end-frame` includes that observation index.

The first 16 video indices include the optical calibration and validation frames, so the default window starts after their mapped observations. See `configs/default.yaml` for the reviewed windows, masks, stereo and gate settings. For other episodes, set `--start-frame`, `--end-frame`, `--stride`, `--max-frames`, and `--roi XMIN YMIN ZMIN XMAX YMAX ZMAX` and review the saved RGB contact sheet for human or object motion. The CLI currently offers `--stereo-backend sgbm --device cpu`.

## Geometry and evaluation

- `T_A_B` maps coordinates from B into A. The base is `panda_link0` and the capture tip is `panda_link8`. The left optical axes are +x right, +y down, +z forward. A depth sample is axial Z in meters. The primary pose is `T_B_C = FK(q_measured) @ T_E_C`.
- The MP4 path uses the side-by-side rectified export directly. It verifies optical rays against the matching unrectified SVO using serial-specific factory calibration, then checks epipolar residuals on reserved frames. The SVO fallback extracts H.265 from the observed SVO1 layout, rectifies raw views with OpenCV and accounts for the rotation between native and backend optical axes. The published MP4 provides the native optical-frame check.
- Exact SVO image-received timestamps join the HDF5 observations. The measured joint state paired with each observation supplies FK. The pipeline records host-read skew and estimated capture timing, plus the separate robot-clock values. Capture-time pose error can remain.
- StereoSGBM works at 640×360 per eye with left-right consistency. The baseline keeps missing depth invalid. The common tabletop ROI and fixed lower-image mask suppress most gripper points. Points at the mask boundary can remain.
- A deterministic every-fifth-frame split excludes hold-out observations from every evaluated map. `single`, `no_motion`, `fk`, and `recorded_pose` share the selected inputs, voxel size, workspace bounds and evaluation poses. Each hold-out view uses a nearest-depth z-buffer with a one-pixel splat. Read the overlap denominator with the error because variants can cover different pixels. Held-out depth and pairwise distances measure consistency under the same calibration.
- An exterior camera can supply a pseudo-reference. The evaluator gates both directions using observed ROI depth and reports mean and median directed distances, symmetric unsquared Chamfer, and 10 mm and 20 mm precision, recall and F1 when support is adequate. A reference that fails the minimum joint support has null metrics and a reason in `metrics.json`.

## Open the outputs

Open `clouds/fk.ply`, `clouds/no_motion.ply`, or `clouds/fk_frame_colors.ply` with File → Open in CloudCompare or another binary PLY viewer. Coordinates are in base-frame meters. The PLY `count` property stores the number of samples accumulated in each voxel. Start with `figures/fusion_comparison.png` and `figures/progressive_fusion.png` for a headless comparison.

With CloudCompare installed on a graphical Linux workstation, use `CloudCompare outputs/iris_final/clouds/fk.ply`.

- `run_manifest.json` records input paths, SHA-256, transfer sizes, tool versions and code hashes. `schema.json`, `calibration.json`, `camera_poses.npz`, and `pose_diagnostics.csv` describe the measured states and camera model.
- `frame_selection.csv` records image and state indices, timestamps, retained points and the hold-out split. The `frames/` NPZs contain RGB, float32 metric depth, K and validity and ROI masks. These and the camera poses reproduce the per-view inputs.
- `metrics.json`, `metrics.csv`, `per_frame_metrics.csv`, `pairwise_metrics.csv`, and `coverage.csv` contain the quantitative results. `runtime.json` and `logs/run.log` describe the run.
- The stereo preview, RGB/depth/mask sheet, camera trajectories and fixed-view clouds are in `figures/`.

The [experiment report](reports/EXPERIMENT_REPORT.md) contains the measured comparisons and limitations. The [sources](reports/SOURCES.md) document pinned upstream code, calibration and data provenance.
