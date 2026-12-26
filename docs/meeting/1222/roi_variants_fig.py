"""Where each ROI-adaptive placement puts its 2 mm points (12/22 meeting). One thin scene of the --roi-variants
run, re-simulated (replay.py); the ROI boxes are rebuilt from the saved candidates exactly as harder_study.py
builds them and drawn translucent into an external view. Every map has the same point count as uniform.

    MUJOCO_GL=egl uv run --group sim --group gpu python docs/meeting/1222/roi_variants_fig.py  # macOS: no MUJOCO_GL
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from replay import PINCH, Replay  # noqa: E402

from ia3r.decisions import GripperBody  # noqa: E402

FAMILY, INDEX = "thin", 100


def boxes(R):
    """name → (poses, lo, hi) in the flange frame, as harder_study.py (--roi-variants)."""
    st, rule = R.cfg["study"], R.cfg["study"]["rules"]
    d = R.npz
    K = len(d["conf"])
    cands = d["cands"][:K]
    pad_half = np.asarray([0.022, 0.085, 0.0375]) / 2
    pinch = np.array([0.0, 0.0, PINCH])
    half = pad_half + st["rois"]["contact_margin_m"]
    other, sup = d["uniform_other"][:K], d["uniform_support"][:K]
    unseen = d["unknown"][:K].sum(axis=1) / int(d["lattice"])
    observed = unseen <= rule["unseen_max"]
    passed = (other >= rule["margin_m"]) & (sup >= -rule["support_allow_m"]) & observed
    ranked = list(np.flatnonzero(passed)) + list(np.flatnonzero(~passed))
    top = np.array(ranked[: st["rois"]["top_k"]])
    assert np.array_equal(top, d["top"]), "ranking differs from the run"
    tip_z, m = PINCH + pad_half[2], st["rois"]["tip_margin_m"]
    band = st["rois"]["uncertain_band_m"]
    unsure = ((np.abs(other - rule["margin_m"]) < band) | (np.abs(sup + rule["support_allow_m"]) < band)) & observed
    pick = np.flatnonzero(unsure)[: st["rois"]["top_k"]]
    body = GripperBody(R.scene.hull_boxes(R.cfg["grasp"]["body_slab_m"]))
    grow, travel = st["rois"]["approach_margin_m"], R.cfg["execute"]["pregrasp_m"]
    return {
        "contact (top 3)": (cands[np.array(ranked[:3])], pinch - half, pinch + half),
        "contact (top 10)": (cands[top], pinch - half, pinch + half),
        "contact (top 30)": (cands[np.array(ranked[:30])], pinch - half, pinch + half),
        "fingertip (top 10)": (
            cands[top],
            np.array([-pad_half[0] - m, -pad_half[1] - 0.011 - m, tip_z - 0.012 - m]),
            np.array([pad_half[0] + m, pad_half[1] + 0.011 + m, tip_z + 0.015 + m]),
        ),
        "approach path (top 3)": (
            cands[top[: st["rois"]["approach_k"]]],
            body.lo - [grow, grow, travel + grow],
            body.hi + grow,
        ),
        f"uncertain ({len(pick)} of {int(unsure.sum())})": (cands[pick], pinch - half, pinch + half),
    }


def render(R, cam, poses, lo, hi, rgba=(0.12, 0.37, 0.75, 0.22)):
    R.scene.restore(R.state)
    R.scene.set_ee(np.array([[1, 0, 0, 0.55], [0, 1, 0, 0], [0, 0, 1, 1.2], [0, 0, 0, 1.0]]))
    r = mujoco.Renderer(R.scene.model, 420, 640)
    r.update_scene(R.scene.data, camera=cam)
    scn = r.scene
    for p in poses:
        if scn.ngeom >= scn.maxgeom:
            break
        centre = p[:3, :3] @ ((lo + hi) / 2) + p[:3, 3]
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_BOX,
            (hi - lo) / 2,
            centre,
            p[:3, :3].ravel(),
            np.asarray(rgba, dtype=np.float32),
        )
        scn.ngeom += 1
    img = r.render().copy()
    r.close()
    return img


def main():
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    plt.rcParams["font.size"] = 11
    R = Replay("roi_variants", FAMILY, INDEX)
    cam = R.camera(0.62, 200, -58)
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.4), layout="constrained")
    for ax, (name, (poses, lo, hi)) in zip(axes.ravel(), boxes(R).items(), strict=True):
        ax.imshow(render(R, cam, poses, lo, hi)[40:-20, 60:-60])
        ax.set_title(name, fontsize=11.5)
        ax.axis("off")
    fig.savefig(HERE / "roi_variants.png", dpi=170)
    R.scene.close()


if __name__ == "__main__":
    main()
