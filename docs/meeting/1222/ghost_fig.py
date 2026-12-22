"""Dynamic scene picture (12/22 meeting): the target is pushed halfway through the 12 wrist frames. Stale map = all
frames fused (the target appears twice); update = only frames after the push. Re-simulated from the study seed
(replay.py), clouds and chosen candidates from the dynamic run.

    MUJOCO_GL=egl uv run --group sim --group gpu python docs/meeting/1222/ghost_fig.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from replay import GRIPPER, Replay  # noqa: E402

from ia3r import scenes as Y  # noqa: E402

FAMILY, INDEX = "thin", 102


def main():
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 11
    R = {c: Replay("dynamic", FAMILY, INDEX, condition=f"ideal_{c}", dynamic=True) for c in ("stale", "update")}
    r = R["update"]
    cam = r.camera(0.55, 200, -55)
    before = r.still(cam, state=r.before)
    after = r.still(cam)
    true = Y.transform(r.scene.object_pose(r.scene.target.name), Y.surface(r.scene.target.asset))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.25, 1.25, 1, 1]))
    for ax, img, title in ((axes[0], before, "before the push (frames 1–6)"),
                           (axes[1], after, "after the push (frames 7–12)")):
        ax.imshow(img[30:-30, 40:-40])
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
    lo = None
    for ax, c, title in ((axes[2], "stale", "stale map: all 12 frames"), (axes[3], "update", "update: frames 7–12")):
        rp = R[c]
        row = rp.row("uniform", "R1")
        cloud = rp.npz["target_cloud"]
        ax.scatter(true[:, 0], true[:, 1], s=0.2, c="#c8c8c8", rasterized=True)
        ax.scatter(cloud[:, 0], cloud[:, 1], s=0.4, c="#e08a1e", rasterized=True)
        g = rp.pose(row["choice"])
        for a, b in GRIPPER[1:]:
            pa, pb = g[:3, :3] @ a + g[:3, 3], g[:3, :3] @ b + g[:3, 3]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], c="#1f5fbf", lw=2)
        res = "lifted" if row["lifted"] else "not lifted"
        ax.set_title(f"{title}\nuniform R1 grasp → {res}", fontsize=10.5)
        ax.set_aspect("equal")
        if lo is None:
            pts = np.concatenate([cloud[:, :2], true[:, :2]])
            lo, hi = pts.min(axis=0) - 0.03, pts.max(axis=0) + 0.03
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xticks([])
        ax.set_yticks([])
    from matplotlib.lines import Line2D

    axes[3].legend(handles=[Line2D([], [], ls="", marker="o", c="#e08a1e", label="target points in the map"),
                            Line2D([], [], ls="", marker="o", c="#c8c8c8", label="target now (truth)"),
                            Line2D([], [], c="#1f5fbf", label="chosen grasp (top view)")],
                   loc="lower right", fontsize=8, frameon=True)
    fig.savefig(HERE / "ghost.png", dpi=170)
    for rp in R.values():
        rp.scene.close()


if __name__ == "__main__":
    main()
