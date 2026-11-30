# Implementation task: DROID wrist-camera FK-based incremental 3D point cloud fusion

## 0. Role and execution contract

You are an autonomous research software engineer working in the current repository on a real robotics research experiment. **Implement and execute the experiment, not just write a plan, a tutorial, or code snippets.** This file is the complete task specification. Read it fully before editing. Inspect the current directory, available data, system, and installed tools; preserve unrelated user files and existing work. If the repository is empty, scaffold it. Use your terminal, file editing, and internet tools to obtain the relevant public source code and data, implement the pipeline, run tests and a real-data smoke experiment, debug failures, and generate the outputs specified below. Do not stop after creating a README.

Work independently with sensible defaults. Ask the user only when genuinely blocked by an inaccessible credential, required license acceptance, or an action outside the resource/safety limits below. If a gated optional resource is unavailable, continue with the public-data route. Do not require further instructions for routine decisions. Prefer a simple working baseline over a sophisticated unfinished pipeline. Never fabricate results, dataset schemas, camera parameters, downloads, source commits, or successful execution. Clearly distinguish synthetic unit tests from real DROID results. Do not claim a result is accurate merely because a PLY file was produced.

### Research context

This is the first milestone of an SNU-VGI research project on wrist-camera-based 3D spatial representations and eventually action-conditioned 3D world models for robot manipulation. The mentor's immediate request is to accumulate point clouds from DROID wrist camera observations using robot forward kinematics (FK), then assess reconstruction accuracy (e.g., Chamfer distance against a suitable reference). The immediate deliverable is **an experimentally validated geometry baseline**, not a new world model, a paper novelty claim, or a trained neural network.

## 1. Objective and experimental scope

Given a real DROID episode with moving Franka Panda wrist camera, measured seven-joint state, calibrated camera intrinsics and hand-eye transform, and metric depth or usable stereo recordings:

1. Recover metric RGB-D for selected wrist frames.
2. Compute camera-to-robot-base poses from **measured** joint states using actual Panda FK and a fixed calibrated end-effector-to-camera transform.
3. Back-project valid depth pixels and transform them into a common robot-base coordinate system.
4. Incrementally fuse observations into a colored 3D point cloud; compare single-frame, unaligned, and FK-aligned reconstructions.
5. Quantify geometric consistency and observed-surface coverage; where available, compare with independently acquired exterior-camera point clouds. Do not describe pseudo-reference geometry as ground truth.
6. Produce reproducible scripts, data provenance, plots, PLYs, a visual demo, and a concise report suitable for the next research meeting.

Focus on a static tabletop segment with meaningful camera motion but no movement of manipulated objects. A dynamic segment is optional and should be used only to demonstrate failure modes (ghosting, stale geometry), not included in static reconstruction accuracy claims. Do not train a model, implement SLAM, build a web app, install ROS/Isaac Sim, or download the full dataset. ICP is optional as a separate diagnostic, never a replacement for the FK baseline.

## 2. Target environment and resource constraints

- Ubuntu 24.04 LTS, AMD Ryzen 9 9950X (16C/32T), 64 GB RAM, NVIDIA RTX 5070 (12 GB VRAM), 2 TB NVMe; SSH/headless execution must work. Detect actual free disk, GPU and available RAM rather than assume all resources are free.
- Python 3.11 or 3.12 (choose after checking wheel availability), use `uv` and an isolated `.venv`; provide `pyproject.toml` and `uv.lock`. CPU geometry/stereo must run without CUDA, PyTorch, or a vendor SDK. Recommended dependencies: NumPy, SciPy, h5py, opencv-python-headless, matplotlib, pytest, requests, PyYAML; use Open3D optionally for PLY/ICP or implement simple binary PLY I/O. Use a lightweight URDF FK library (e.g., Pinocchio, via the `pin` package if compatible) or an audited implementation from public Panda sources. Do not install the unrelated package named `pinocchio` accidentally.
- Prefer CPU OpenCV stereo for the first result. A neural stereo backend (FoundationStereo) or ZED SDK is optional, only if already available or easy to configure in isolation. If GPU is used, verify Blackwell/sm_120 support with an actual CUDA operation, not just `nvidia-smi`. Do not change system CUDA, drivers, system Python, or require root for core functionality. No `sudo` without authorization.
- Default acquisition: one episode, then up to three if the smoke run succeeds. Initial window: 20–30 frames, roughly 2–5 Hz, adapt to the actual timestamps. Initial depth resolution: approximately 640×360 per eye (or native smaller images); sample pixels with stride 2 if needed. Limit output point count to ~1 million per cloud unless overridden. Configurable voxel size default 0.005 m (also evaluate 0.01 m if useful).
- Default total dataset download budget 5 GiB, maximum candidate episodes 5, total candidate metadata probes bounded (e.g., 50). Check remote file sizes before large transfers. Do not silently expand budgets, fetch TB archives, initiate paid services, or change shared system settings. Reuse cached inputs and log transfers. A 5 GiB budget is a limit, not a target.

## 3. Authoritative sources and acquisition strategy

Consult and pin the relevant current upstream source revisions in `reports/SOURCES.md`. Read source code rather than guessing key names or pose conventions. The following are starting points (verified as relevant, but access and schema may evolve):

- DROID project: https://droid-dataset.github.io/
- Official data docs: https://droid-dataset.github.io/droid/the-droid-dataset.html
- Official repository: https://github.com/droid-dataset/droid
- Official capture logic: https://github.com/droid-dataset/droid/blob/main/droid/robot_env.py (`get_camera_extrinsics`, `get_observation`); inspect `droid/misc/transformations.py` and camera recording/playback code in the checkout as well.
- DROID metadata schema: https://github.com/droid-dataset/droid/blob/main/droid/postprocessing/schema.py
- Example raw HDF5 keys (community issue, not an authoritative transform implementation): https://github.com/droid-dataset/droid/issues/30
- Panda robot description: https://github.com/frankaemika/franka_ros (find the appropriate Panda URDF or use a vetted redistributable Panda URDF; record source and exact tip frame).
- Optional improved calibration and reference FK: https://github.com/Jai2500/depthworld (inspect `depth_extras/extrinsics.py`, `depth_extras/assets/gripper2wrist_transforms.json`, `scripts/visualize_droid_3d.py`).
- DROID-3D calibration: https://huggingface.co/datasets/jaibrdhn/droid_3d_extrinsics (may require approved access; precomputed depth is separately provided upon request).
- Optional PointWorld reference: https://github.com/NVlabs/PointWorld and https://huggingface.co/datasets/nvidia/PointWorld-DROID (packaged release is ~3.91 TB, **do not download in full**; use only if a suitable local or individually retrievable subset exists).

### 3.1 Preferred route: official raw DROID (no gated third-party dependency)

DROID raw release is at `gs://gresearch/robotics/droid_raw/`, including version `1.0.1`. Use existing `gcloud storage`, `gsutil`, or authenticated/anonymous public Google Cloud Storage HTTPS listing and downloads (respect access and terms). Do not install a full cloud SDK if a small HTTP client suffices. Probe a bounded number of prefix levels (lab / success or failure / date / episode) and locate actual objects; do not recursively enumerate the entire bucket. An existing local episode takes priority. Expose `--episode-dir`, `--episode-uri`, and automatic discovery with a deterministic seed. Record the actual remote objects and episode UUID in a manifest. Use the actual object paths discovered, never assume an unverified example path exists.

Typical raw episode structure:

```text
<episode>/
  metadata_<uuid>.json
  trajectory.h5
  recordings/MP4/<serial>.mp4
  recordings/MP4/<serial>-stereo.mp4
  recordings/SVO/<serial>.svo
```

Treat this as a documented layout, not a guarantee. Read metadata first to discover camera serials, lab-relative paths, robot serial, task, length, and calibration. Download only metadata, `trajectory.h5`, and wrist stereo video for the initial run. If the stereo MP4 cannot be used, consider the wrist SVO route (§4) if resource limits allow. Download one exterior stereo recording only when needed for the reference evaluation. The full raw corpus is ~8.7 TB; the full RLDS corpus is ~1.7 TB; neither is needed. The ~2 GB `droid_100` RLDS sample contains RGB and robot state but is not the default for calibrated metric stereo depth. Do not treat plain RGB as depth.

Inspect HDF5 recursively (`visititems`, shapes, dtypes, attributes, representative finite values). Expected clues to verify on the actual episode:

- `observation/robot_state/joint_positions` or equivalent measured joint-state key (seven joints; raw spelling can differ from RLDS `joint_position`).
- `observation/robot_state/cartesian_position` or equivalent measured Cartesian pose; use for sanity checks, not primary FK.
- `observation/camera_extrinsics/<serial>_left_gripper_offset`: recorded fixed wrist mount calibration, if present.
- `observation/camera_extrinsics/<serial>_left`: recorded per-frame camera pose, for cross-checking, not as a substitute for FK.
- Camera intrinsics and timestamps, when present, under observation camera metadata or relevant SVO calibration; inspect exact paths and dimensions.

Implement schema resolution with explicit known aliases backed by real inspection, fail clearly on ambiguity, and record resolved keys. Do not use `action/joint_position` or commanded Cartesian pose in place of measured observations. Verify camera role by metadata, not filename order. Keep a local file manifest with SHA256 for selected files, source URI, size and acquisition status.

### 3.2 Candidate episode and frame selection

Inspect small candidate metadata/trajectories and rank by availability of calibrated stereo, adequate frame count, meaningful wrist displacement or rotation, and low likelihood of scene change. Prefer pre-contact intervals of pick-and-place tasks; avoid grasp, object movement, human intrusion, and strong blur in the main experiment. Generate RGB contact sheets and optionally exterior thumbnails to verify the static assumption. If choosing automatically, implement transparent heuristics (gripper state changes, pose variation, image/geometry checks); report that they are heuristic, not ground-truth labels. Provide manual `--start-frame`, `--end-frame`, `--stride` overrides and persist the selected frame indices before evaluation. A suggested motion target is > 5 cm translation or > 10° rotation over the window; report actual motion, and flag insufficient coverage rather than invent results.

## 4. Depth recovery and camera model

Implement a backend interface that returns `(rgb, depth_m, K, valid_mask, timestamp, metadata)` in a single documented **OpenCV optical-camera convention** (+x right, +y down, +z forward). The default acquisition route must not depend on a gated calibration release.

### 4.1 Public stereo baseline (preferred)

- Decode synchronized left/right pairs from the documented stereo MP4. Verify actual layout (e.g., side-by-side), left/right ordering, resolution, rotation, frame counts, and image encoding against upstream recording code and a preview image. Do not infer left/right from arbitrary filenames or simply split a mono stream.
- Retrieve actual per-camera intrinsics, baseline and rectification information from raw HDF5, camera calibration metadata, a verified serial-specific factory calibration, or SVO. Determine whether the MP4 frames are already rectified, and whether calibration corresponds to their resolution/coordinate convention. If already rectified, do not rectify twice; otherwise rectify both images using calibrated stereo extrinsics and distortion. A baseline magnitude alone is insufficient for unrectified images. If calibration cannot be verified, switch route or reject the episode. No hard-coded generic ZED baseline or guessed focal length.
- If resizing, update `fx, fy, cx, cy` and account for crop offsets and rectification projection matrices. Preserve the pixel-center convention of the implementation. If left/right projection matrices have different principal points, use the calibrated disparity-to-depth `Q` or correct disparity for the principal point offset instead of blindly applying `fx*B/d`.
- Use OpenCV StereoSGBM with configurable disparity range (multiple of 16), block size (start 5), uniqueness and speckle filtering; OpenCV fixed-point disparity must be divided by 16. Choose disparity range based on calibrated focal length, baseline and expected near/far distances; expose settings. Use left-right consistency if feasible (correct right matcher sign convention), otherwise explicitly document its absence. For the simple rectified case with matched principal points, `Z = fx * baseline_m / disparity_px`. Z is axial optical depth, not Euclidean distance.
- Filter invalid disparity, non-finite depth, low-confidence matches and out-of-range values (initial 0.15–2.5 m, adjustable); do not inpaint missing depth in the baseline. Report valid fraction. A high invalid fraction on reflective/transparent/textureless surfaces is expected; quantify and show it.
- Save RGB, depth (float32 meters in compressed NPZ or equivalent), validity masks, and calibration for sampled frames; create a colorized depth preview with fixed metric scale and invalid pixels distinct.

### 4.2 Fallbacks in priority order

1. If the public MP4 lacks usable intrinsics/rectification, use an available calibrated wrist SVO with compatible ZED SDK (`pyzed.sl`), obtain playback calibration, select the correct optical coordinate system and metric units, disable tracking dependence, and verify depth/image alignment. Do not require the user to install SDK just to run tests; implement a documented optional adapter only if practical. SVO timestamps must be reconciled with trajectory timestamps; playback index alone is not automatically equivalent to observation index.
2. If the user already has calibrated metric-depth annotations for the matching raw episode, ingest them with their verified units, pixel convention and timestamps. PointWorld optional depth HDF5 may contain 320×180 `uint16` depth and timestamps; check the actual depth units and wrist availability in the source and code. Use only individually accessible/local files. Never fetch the entire split archive automatically.
3. Use DepthWorld calibration/depth only if access already exists. Join by episode UUID (plus serial/raw path), never by a subset-local `traj_id`. Their calibration has specific view-matrix directions, per-robot joint and hand-eye corrections, and wrist orientation adjustments. Follow their reference code exactly for that backend; do not copy these corrections or 180° flips into native DROID blindly. Store both native and optimized pose variants if comparing them. A gated access error must not prevent the public route.
4. If needed, optionally use FoundationStereo with actual stereo calibration; pin its upstream revision and checkpoint, use small inputs and a 12 GB VRAM-aware setting. Do not make neural inference a prerequisite.

A monocular depth model is not an acceptable primary metric-geometry baseline unless scale and shift are independently calibrated and clearly reported. If all real metric routes are blocked, still complete code/tests and clearly label the real-data run as blocked, stating exact missing resources and commands to resume. Never replace real DROID with synthetic data while claiming success.

## 5. FK and coordinate conventions — critical correctness requirement

Use column-vector homogeneous transforms throughout: `T_A_B` maps coordinates **from B into A**. All translation and depth in meters, angles in radians. Base `B`, end-effector `E`, wrist left optical camera `C`. For each synchronized time t:

```text
T_B_E(t) = FK(q_measured(t))
T_B_C(t) = T_B_E(t) @ T_E_C
p_C = Z * inv(K) @ [u, v, 1]^T
p_B = T_B_C(t) @ [p_C.x, p_C.y, p_C.z, 1]^T
```

Implement FK using a verified Franka Panda URDF/kinematic chain, with named joint ordering and explicit tip frame. `panda_link8`, flange, hand, TCP, and Robotiq gripper frame may differ. The frame used by the DROID recorded calibration is the decisive one. Determine it from official source, comparison to measured Cartesian pose, and the actual calibration. Do not assume the default URDF end-effector is the recording's gripper frame. If an extra fixed transform between URDF tip and recorded end-effector is necessary, obtain it from the robot description or derive it from an explicitly documented calibration split; never tune on evaluation frames and claim a raw FK baseline. Report tip frame and any derived correction.

DROID's capture code stores the wrist mount offset before composing it with the measured gripper pose. Its metadata schema uses 6D translation + xyz Euler angles; verify the exact implementation and array direction in the source before conversion. A likely conversion uses `scipy.spatial.transform.Rotation.from_euler('xyz', angles)`; confirm rather than assume. Convert the recorded offset to `T_E_C` according to the actual convention. Verify the rotation between the recorded camera frame and the depth backend's optical frame. Do not blindly transpose, negate, invert or flip transforms to make the plot look good.

Mandatory calibration checks:

- Check every transform for finite values, homogeneous bottom row, orthonormal rotation, determinant near +1, and plausible metric translation.
- Compare FK pose against measured Cartesian pose after accounting for the correct tip convention; report median/max translation discrepancy (cm) and relative rotation angle (degrees). Use independent analytic/library FK cross-check on several joint configurations where feasible.
- Compare composed FK camera poses with recorded wrist camera poses for the same observations. Also verify that recorded Cartesian pose composed with the fixed offset reproduces the recorded camera pose under the upstream convention. These are **internal consistency checks, not independent accuracy GT**.
- Check that a repeated offset array is constant (within numerical tolerance); reject or investigate otherwise. If no direct offset is present, a secondary calibrated variant may derive constant `inv(T_B_E_recorded) @ T_B_C_recorded` from a designated calibration prefix only, then validate on held-out frames. Report this separately.
- Visualize camera axes/frusta and robot base; check positive optical depth and expected workspace location. Plot translations/rotations over time. Use a synthetic transform round-trip test and project/unproject test to catch inversions and sign errors.
- If pose checks show a systematic mismatch (initial warning thresholds: median > 2 cm or > 5°, configurable; not a guaranteed quality standard), investigate the frame, units, timestamps, or calibration before reporting successful fusion. Save both the numeric diagnostics and the failure reason. Do not optimize using the exterior reference then call that unrefined FK accuracy.

### Synchronization

Read robot observation and camera timestamps and their units from the actual HDF5 and upstream recording code. Match depth/RGB to joint positions by verified frame-index mapping or timestamps in a common time base. If clocks differ, use documented alignment, not guessed offsets. Interpolate measured joint states to camera timestamps when justified; reject extrapolation and large timestamp gaps. Use a configurable skew limit (e.g., 50 ms when meaningful relative to sample period). Report dropped frames, skew statistics and chosen method. If only index-based alignment is supported, verify lengths and upstream playback semantics, label this limitation, and save the index mapping. Never truncate two unrelated streams to the shorter length and silently assume alignment.

## 6. Fusion and experimental conditions

Use identical selected wrist RGB-D frames, valid masks, depth parameters, crop, and sampling for all wrist conditions. Keep per-frame local and transformed point clouds or reproducible caches.

Required variants:

- `single`: first valid selected wrist frame, transformed into base coordinates.
- `no_motion`: all frames transformed using the first camera pose (intentionally ignores camera motion; negative control, not a competitive baseline).
- `fk`: every frame transformed by its own FK-derived camera pose, no image-based pose estimation or ICP. This is the primary result.
- `recorded_pose`: if recorded per-frame camera poses exist, use them for a diagnostic comparison; note their dependence on robot state/calibration.
- `fk_icp`: optional separate variant, initialize from FK and constrain registration to overlapping static surfaces; report correspondence distance, fitness, and pose corrections. Never conflate it with `fk`.

Incremental union then voxel downsampling (0.005 m default), preserving averaged colors and counts. A streaming voxel hash or deterministic batch aggregation for this small experiment is fine; do not let repeated downsampling overweight new points without documenting it. Use a configurable workspace AABB in base coordinates; save exact bounds and show raw and filtered previews. Do not select a different crop for each variant to make one look better. Store clouds at 1, 5, 10, 20 and final frame counts where possible. Use the same camera/view for renders and point coloring by frame as an alignment diagnostic.

Robot arm/gripper can create moving geometry even when the scene is static. Prefer verified geometric self-masking using a robot model in camera space if straightforward. For the MVP, explicitly choose a static tabletop ROI excluding the arm/gripper, with a consistent mask and documented bounds; optionally add manual per-frame masks. Save before/after filtering views. If robot points remain, disclose them and do not imply all points are static. Do not automatically remove all moving objects when reporting a dynamic failure example. No GT masks may be fabricated.

## 7. Evaluation: quantitative and qualitative

### 7.1 Primary: held-out multi-view consistency (works with wrist alone)

Split selected frames deterministically into fusion frames and held-out frames (e.g., every fifth frame except the first). Use only fusion frames to build the evaluated map; use held-out wrist observations as query views. Use the same evaluation poses for all map variants (e.g., verified FK poses or a separately specified recorded-pose diagnostic), report dependence on calibration, and do not use held-out frames in ICP or fusion. A second all-frame map is allowed for the visual demo, clearly labeled.

Measure held-out depth consistency by projecting each fused map into the held-out camera, z-buffering to nearest positive axial depth, and comparing on pixels with valid observed and predicted depth. Optionally use a fixed pixel splat radius shared across variants, documented. Report valid overlap fraction as well as errors; a method with almost no overlap is not a success. Report depth MAE/median absolute error, RMSE (m or mm, explicit units), and fraction within 1 cm and 2 cm. Reject comparisons with too few valid pixels and report counts. This tests self-consistency, not independent metric accuracy.

Also report pairwise nearest-neighbor distance on overlapping static surface regions between transformed frames, or point-to-plane residual if normals are reliable. Crop to shared visibility/ROI; avoid comparing different unseen surfaces as if they were the same. Record the overlap rule and minimum sample count. Use a KD-tree (`scipy.spatial.cKDTree`), not a quadratic all-pairs matrix.

### 7.2 Exterior-camera pseudo-reference (preferred additional result)

If an exterior camera has valid calibrated metric depth and a verified fixed `T_B_ext`, use one or two synchronized static exterior observations to build a reference cloud in the robot base frame. Use only exterior data, never wrist samples, to construct this reference. Match the static time window, exclude moving robot/object regions, restrict comparison to jointly observable surfaces (visibility testing with depth projection where practical), and apply a common resolution and ROI. Save both full and overlap-only reference clouds. Use no alignment optimization in the primary FK comparison; separately label any post-alignment result.

Report the following with explicit definitions, sample counts and units:

- Directed nearest-neighbor mean and median for wrist→reference and reference→wrist.
- Symmetric **unsquared** Chamfer distance: `0.5 * (mean_nn(P,Q) + mean_nn(Q,P))`, in meters, report mm. Optionally report squared CD separately (m²) with clear name. Do not mix the conventions.
- Precision/recall/F1 for thresholds 0.01 m and 0.02 m: fractions of points within threshold in each direction. Report coverage and denominator; use identical voxel sampling or a fixed seed for point subsampling.

This is agreement with an exterior-camera **pseudo-reference**, affected by depth, extrinsic errors and shared calibration; it is not complete ground truth or independently surveyed geometry. If exterior depth cannot be obtained, emit `null` / `not_available` and a reason, not zero or an invented score. Finish the wrist-only evaluation without waiting for optional data.

### 7.3 Coverage, resource usage, visualization

- Record occupied voxel counts over frames at a fixed voxel size; call this an observed-space proxy, not true scene completeness. Noise and misalignment can inflate voxel counts. Pair with held-out coverage and geometric error.
- Record input and retained points, invalid depth fractions, frame counts, wall-clock stage times (I/O, depth, FK, fusion, evaluation), peak RAM if feasible, and GPU peak memory only if GPU actually used. Record CPU threads and resolution.
- Save headless renders and fixed-view comparisons of `single`, `no_motion`, `fk`, optional variants, and a progressive 1→N fusion sequence. Use frame-colored and RGB-colored clouds. Generate a contact sheet with RGB/depth/mask previews, trajectory/frusta, error plots and per-frame coverage. A GIF/MP4 or HTML viewer is useful but optional if static PNG outputs work. Provide PLY files viewable in Open3D/CloudCompare and a simple optional viewer command; no GUI dependence for batch experiments.
- Do not set a made-up required Chamfer number or guarantee FK beats all baselines. If FK performs poorly, investigate actual failure cases, report observed results, and distinguish alignment failure from depth failure. Report per-episode results before any average; do not cherry-pick successful examples without documenting failures.

## 8. Deliverables and repository layout

Use this layout or a comparably simple one (keep public CLI below stable):

```text
PROMPT.md
README.md
pyproject.toml
uv.lock
.gitignore
configs/default.yaml
src/droid_fusion/
  __init__.py
  cli.py             # all subcommands
  acquire.py         # bounded downloads, local paths, manifest
  droid_io.py        # metadata / HDF5 / video schema
  depth.py           # public stereo backend + optional adapters
  geometry.py        # SE(3), calibration, projection
  fk.py              # Panda FK, explicit tip and joint convention
  sync.py            # frame-to-joint alignment
  fusion.py
  evaluate.py
  visualize.py
scripts/run_experiment.sh
scripts/bootstrap.sh
tests/
  test_geometry.py
  test_fk.py
  test_sync.py
  test_depth.py
  test_fusion.py
  test_metrics.py
assets/              # small verified URDF / calibration assets and attribution
external/            # optional source checkouts, gitignored
data/               # downloaded data and caches, gitignored
outputs/             # large experiment artifacts, gitignored
reports/
  SOURCES.md
  EXPERIMENT_REPORT.md
```

Expose an actual installed entry point `droid-fusion` or an equivalent `python -m droid_fusion.cli`. The commands below are the **required user-facing interface**, implement them and test the README examples (not upstream commands):

```bash
# From project root; bootstrap must be safe, idempotent, non-root.
bash scripts/bootstrap.sh
uv run pytest -q

# Auto-discover a real episode and perform the complete MVP.
bash scripts/run_experiment.sh

# Equivalent explicit CLI examples (implement arguments consistently).
uv run droid-fusion inspect --config configs/default.yaml --episode-dir /path/to/episode
uv run droid-fusion run --config configs/default.yaml --episode-dir /path/to/episode --output outputs/local_run
uv run droid-fusion run --config configs/default.yaml --episode-uri gs://gresearch/robotics/droid_raw/1.0.1/ACTUAL_EPISODE_PATH --output outputs/remote_run
uv run droid-fusion run --config configs/default.yaml --auto --output outputs/demo
```

The `ACTUAL_EPISODE_PATH` example is a placeholder, not a real URI; README must additionally include the exact real URI/command used for the actual run, if successful. Default script should use `--auto` or a cached verified manifest; forward optional args for overrides. Provide flags for seed, frame window/stride, max frames, download cap, stereo backend, voxel size, ROI, reference evaluation, cache, device and output directory. A single end-to-end command should produce all core outputs. Make runs resumable and avoid overwriting prior results by default; cache keys must include episode UUID, backend, calibration, frame index and relevant parameter hashes. Fail with actionable messages and nonzero exit codes for invalid inputs or blocked real data. Optional outputs may fail independently without losing successful core results.

Each run directory must contain at least:

```text
run_manifest.json           # resolved config, source files, UUID, seed, versions, git revision
schema.json                 # resolved HDF5 paths, shapes, camera metadata
frame_selection.csv         # image index/time, matched state indices/time, sync status
calibration.json            # K, baseline, T_E_C, conventions, source, tip
pose_diagnostics.csv        # FK vs recorded positions and angles, per-frame transforms or paths
camera_poses.npz
metrics.json                # machine-readable metrics by method, units, null for missing
metrics.csv                 # method/episode metrics
per_frame_metrics.csv
runtime.json
clouds/single.ply
clouds/no_motion.ply
clouds/fk.ply
clouds/fk_001.ply           # snapshots as available
clouds/fk_005.ply
clouds/reference.ply        # only when obtained; no placeholder
figures/rgb_depth.png
figures/pose_trajectory.png
figures/fusion_comparison.png
figures/progressive_fusion.png
figures/evaluation.png
logs/run.log
```

`reports/EXPERIMENT_REPORT.md`: include a short research-meeting-ready summary (prefer Korean prose with technical terms in English), actual experiment setup, selected episode and frames, method, comparison table, linked figures, limitations, failure analysis, and the next small experiment. Include concrete numbers read from generated results, not placeholders. If blocked, include actual test outcomes, precise blocker, and minimal resume command instead. `README.md`: exact setup/run commands, how to inspect data, coordinate conventions, how to view PLY, how to reproduce metrics, known limitations, and citations. Keep implementation modular, typed where helpful, and practical. Do not add heavy services or abstractions for a one-week research baseline.

## 9. Test plan and acceptance gates

Implement automated tests and actually execute them:

- Transform direction/composition and inverse round-trip using known translations and rotations, including a non-commuting composition.
- Depth unprojection and projection round-trip with known K; depth unit conversion; invalid pixels, resize/crop and positive-Z handling.
- Synthetic rectified stereo/disparity conversion with known focal/baseline/depth; validate principal point offsets if supported.
- Panda FK at known or independently verified configurations, explicit joint order, tip transform; compare against an upstream implementation/reference if feasible. Do not use expected values generated by the same implementation as an independent check.
- Timestamp interpolation and mismatched/dropout rejection; HDF5 schema fixture distinguishes measured state from action.
- Two synthetic cameras observing a known static surface: FK/known-pose fusion aligns, intentional fixed-pose baseline does not; voxel aggregation is deterministic.
- Chamfer on identical and translated known point sets, F1 thresholds, empty sets, held-out split leakage, and projection/z-buffer behavior.
- Headless output smoke test, valid PLY headers/counts, non-empty finite metric point arrays and JSON/CSV schema. Synthetic outputs clearly use a `synthetic` label and separate path.

**Definition of done for a successful real-data MVP:**

1. Isolated setup succeeds and automated tests pass (or specific non-core optional tests are documented).
2. At least one verified real DROID episode is acquired within budget; source paths and IDs are recorded.
3. At least 10 usable synchronized wrist RGB-D frames with nontrivial camera motion are processed (target 20–30). If fewer, mark as partial and report why.
4. FK uses observed joints and calibrated hand-eye; pose diagnostics and known-transform tests are available. No silent frame/units assumptions remain.
5. Nonempty metric single/no-motion/FK PLYs and progressive visual outputs exist; static scene selection and masking limitations documented.
6. At least one meaningful held-out or overlap geometry metric is computed with valid counts; exterior-reference metrics when feasible, otherwise clearly unavailable. No fake ground truth or fabricated performance.
7. README's main command is runnable; report includes actual figures, numbers, provenance and exact command. A failed geometry hypothesis is acceptable if data and implementation are correct and the outcome is honestly reported; missing real data or calibration is a blocked/partial experiment, not success.

## 10. Work order and final agent response

Execute in this order to minimize time to a useful result:

1. Inspect repo/environment, verify upstream sources, discover bounded real episode candidates, inspect metadata/HDF5 before large video downloads. Record blockers immediately and switch to a sensible fallback if needed.
2. Scaffold the minimal package, set up `uv`, implement geometry/FK and schema/metrics tests while acquisition is feasible. Run tests, fix failures.
3. Decode one real wrist stereo frame, verify metric depth/K and camera pose; save debug previews before attempting fusion. Check tip/hand-eye and timestamp conventions against recorded poses.
4. Process one short static window; produce all required variants, plots and wrist-only metrics. Inspect generated figures/point ranges for mistakes and rerun if necessary. Keep the first successful configuration for reproducibility.
5. Attempt exterior pseudo-reference and a second/third episode only if acquisition limits permit and core result is sound. Do not let optional work prevent delivery of MVP.
6. Finalize documentation, manifest, report, run command, and tests. Check `git status` and avoid committing data, secrets or massive outputs. Do not push or publish anything without explicit permission.

In your final response to the user, report: (a) what was implemented, (b) exact commands to rerun, (c) actual tests and real episodes processed, (d) key measured results with units and reference limitations, (e) paths to the PLYs/figures/report, (f) any blockers or assumptions, and (g) a short recommendation for what to show the mentor. Do not merely say that the code should work. Run it and show evidence, or explicitly state which execution could not be completed and why.

**Start now: inspect the repository and environment, verify the DROID data route, and implement the smallest end-to-end experiment.**
