# Architecture

The CLVR experiment uses the same prepared wrist RGB-D input and held-out views for every map. The [research plan](PLAN_1222.md) gives the experiment design in §4 and the [experiment guide](EXPERIMENTS.md) gives reproduction commands.

```mermaid
flowchart TD
    subgraph baseline["baseline/ · droid-fusion (scripts/prepare_frames.sh)"]
        SVO["CLVR wrist SVO<br/>1280x720 stereo"] --> SGBM["rectify + StereoSGBM<br/>axial depth (m)"]
        H5["trajectory.h5<br/>measured joints q"] --> FK["FK(q) @ T_E_C<br/>hand–eye"]
        SGBM --> FR["frames/*.npz<br/>RGB · depth · K"]
        FK --> POSE["camera_poses.npz<br/>T_B_C, T_B_E"]
        SPLIT["frame_selection.csv<br/>19 fusion / 4 held-out"]
    end

    FR --> BP["back-project + base frame<br/>row mask · tabletop AABB"]
    POSE --> BP
    SPLIT --> BP
    BP --> PC["common XYZRGB cloud<br/>(fusion frames)"]

    subgraph action["action input → ROI"]
        BOX["B · manual box<br/>(cup + approach space)"]
        PATH["C · executed TCP path ⊕ gripper width<br/>offline oracle"]
        SHIFT["D · path shifted sideways"]
        POSE --> PATH --> SHIFT
    end

    PC --> UNI["A · uniform 5 mm voxels"]
    UNI -->|point budget N| BUD["budget matching ±5%<br/>shared inner voxel, outer by bisection"]
    PC --> BUD
    BOX --> BUD
    PATH --> BUD
    SHIFT --> BUD
    BUD --> ADA["adaptive maps B, C, D<br/>inner voxel in ROI, outer voxel outside"]

    UNI --> EV["held-out reprojection<br/>same K, FK pose, z-buffer, splat"]
    ADA --> EV
    FR -->|held-out views| EV
    EVROI["fixed evaluation ROI<br/>(default: manual box)"] --> EV
    EV --> OUT["ROI MAE · common-pixel MAE · ROI / outside coverage<br/>points · map bytes · peak RSS"]
```

## Design decisions (first experiment)

| Item | Choice |
| --- | --- |
| Observation input | Rectified left RGB plus aligned stereo depth, intrinsics, and the measured joints and hand–eye transform for each frame. All of these come from a baseline run directory and are never recomputed in `ia3r`. |
| Action input | B is a manual 3D box. C is the executed approach path with the gripper width. The path is an offline oracle and is labeled so. At deployment the input would be a planner path or a goal pose. |
| Image encoding | XYZ and the ROI decide the resolution. RGB is only the point color and is used for visualization. |
| Representation | Sparse base-frame XYZRGB (float32 XYZ, uint8 RGB). All grids are anchored at the base origin, and each point is assigned once, to either the inside or the outside of its ROI. |
| Units | Meters throughout. Depth is stored as float32 meters. No per-scene normalization is applied. |
| Output | The sampled XYZRGB map, the ROI definition, the inner and outer voxel sizes, the total points and the array bytes. Evaluation adds the reprojected depth and a valid-pixel mask for each held-out view. |

ROIs for map building and the ROI for evaluation are kept separate. Every map is evaluated in the same evaluation ROI, so no method is scored on the region it happened to densify.
