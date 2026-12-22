"""Execution pictures for the 12/22 meeting, re-simulated from the study seeds (replay.py). Every execution is
checked against the outcome the study recorded.

    pipeline.png     clutter_100: wrist view, the 100 GraspGenX candidates checked on the uniform map (R2), the
                     chosen one closing and lifting
    film_clutter.png clutter_100: most confident candidate (no check) vs uniform-map R2 choice
    film_shelf.png   shelf_120: most confident = uniform R1 choice (through the top board) vs R2 choice
    film_thin.png    thin_136 (deep run): uniform-map vs contact-ROI choice, close-up on the fingertips

    MUJOCO_GL=egl uv run --group sim --group gpu python docs/meeting/1222/film_fig.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from replay import Replay, verdict_r2  # noqa: E402

plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["font.size"] = 11
GREEN, RED, GOLD = (0.18, 0.62, 0.34, 0.9), (0.85, 0.15, 0.15, 0.55), (1.0, 0.75, 0.0, 1.0)


def check(R, row, out):
    """Assert the replay matches the study; returns the approach hits (non-target, non-support) by YCB name."""
    assert bool(out["lifted"]) == bool(row["lifted"]), (row, out)
    ycb = {it.name: it.ycb.split("_", 1)[1].replace("_", " ") for it in R.scene.items}
    return ", ".join(sorted(ycb.get(h, h.replace("_", " ")) for h in out["approach_contacts"]
                            if h != R.scene.target.name and h not in R.support))


def strip(rows, path, width=12.5):
    """rows: [(label, [(caption, image)])] → one figure, one row per execution."""
    n = max(len(r[1]) for r in rows)
    h, w = rows[0][1][0][1].shape[:2]
    fig, axes = plt.subplots(len(rows), n, figsize=(width, width / n * h / w * len(rows) + 0.35 * len(rows)),
                             layout="constrained", squeeze=False)
    for i, (label, frames) in enumerate(rows):
        for j in range(n):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j < len(frames):
                ax.imshow(frames[j][1])
                ax.set_title(frames[j][0], fontsize=13)
        axes[i, 0].set_ylabel(label, fontsize=13.5)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def frames_of(shots, hit_caption):
    first = ("approach: " + hit_caption, shots["hit"]) if "hit" in shots else ("approach: clear", shots["entry"])
    return [first, ("closed", shots["closed"]), ("after lift", shots["lifted"])]


def outcome(out, hits):
    return "lifted" if out["lifted"] else ("hit " + hits if hits else "not lifted")


def pipeline_and_clutter():
    R = Replay("main", "clutter", 100)
    rules = R.cfg["study"]["rules"]
    ok = verdict_r2(R.npz, rules)
    top, r2 = R.row("top", "none"), R.row("uniform", "R2")
    cam = R.camera(0.62, 200, -42)
    # wrist view: last observation frame with the target outlined
    rgb, _, _ = R.scene.render(R.poses[-1], stereo=False)
    seg = R.scene.segment(R.poses[-1])
    mask = seg == R.scene.target.name
    edge = mask & ~(np.roll(mask, 2, 0) & np.roll(mask, -2, 0) & np.roll(mask, 2, 1) & np.roll(mask, -2, 1))
    wrist = rgb.copy()
    wrist[edge] = [0, 230, 230]
    grippers = [(R.pose(i), GREEN if ok[i] else RED) for i in range(len(ok))]
    every = R.still(cam, grippers)
    chosen = R.still(cam, [(R.pose(r2["choice"]), GOLD)])
    shots, out = R.film(R.pose(r2["choice"]), cam)
    check(R, r2, out)
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.75), layout="constrained")
    panels = [(wrist[40:-40, 60:-60], "① observe: 12 wrist frames\n(last frame, target outlined)"),
              (every, f"② GraspGenX: 100 candidates\n"
                      f"map check (R2): {ok.sum()} pass (green), {(~ok).sum()} fail (red)"),
              (chosen, f"③ choose: most confident that passes\n(rank {r2['choice'] + 1} by confidence)"),
              (shots["lifted"], "④ execute in physics\nlifted")]
    for ax, (img, title) in zip(axes, panels, strict=True):
        ax.imshow(img)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
    fig.savefig(HERE / "pipeline.png", dpi=170)
    plt.close(fig)

    rows = []
    for label, row in ((f"no check\n(most confident, #{top['choice'] + 1})", top),
                       (f"uniform map · R2\n(#{r2['choice'] + 1})", r2)):
        shots, out = R.film(R.pose(row["choice"]), cam)
        hits = check(R, row, out)
        rows.append((label + "\n→ " + outcome(out, hits), frames_of(shots, "hits " + hits)))
    strip(rows, HERE / "film_clutter.png", width=11)
    R.scene.close()


def shelf():
    R = Replay("main", "shelf", 120)
    top, r1, r2 = R.row("top", "none"), R.row("uniform", "R1"), R.row("uniform", "R2")
    assert top["choice"] == r1["choice"]
    cam = R.camera(1.0, 45, -10, lookat=R.centre + [-0.1, 0, 0.08])
    rows = []
    for label, row in ((f"no check = uniform R1\n(same candidate, #{r1['choice'] + 1})", r1),
                       (f"uniform map · R2\n(#{r2['choice'] + 1})", r2)):
        shots, out = R.film(R.pose(row["choice"]), cam)
        hits = check(R, row, out)
        rows.append((label + "\n→ " + outcome(out, hits), frames_of(shots, "hits " + hits)))
    strip(rows, HERE / "film_shelf.png", width=11)
    R.scene.close()


def thin():
    R = Replay("deep", "thin", 136)
    u, c = R.row("uniform+deep", "R2"), R.row("contact+deep", "R2")
    rows = []
    g = R.pose(u["choice"])
    side = np.degrees(np.arctan2(g[1, 1], g[0, 1]))  # one camera for both rows, normal to the first closing axis
    cam = R.camera(0.36, side + 90, -8, lookat=R.centre)
    first = u["choice"]  # the uniform choice: what each map measured for it (fingertip to table, rule ≥ −5 mm)
    est = {m: R.npz[f"{m}_support"][first] * 1000 for m in ("uniform", "contact")}
    true = R.npz["gt_support"][first] * 1000
    print(f"thin_136 #{first + 1}: uniform map {est['uniform']:+.1f} mm, contact ROI {est['contact']:+.1f} mm, "
          f"truth {true:+.1f} mm; contact choice #{c['choice'] + 1} truth {c['chosen_true_support_mm']:+.1f} mm")
    for label, row in (("uniform 5 mm map", u), ("contact ROI map", c)):
        assert row["depth_mm"] == 0.0
        shots, out = R.film(R.pose(row["choice"]), cam)
        check(R, row, out)
        result = "lifted" if out["lifted"] else "not lifted"
        rows.append((f"{label}\nchooses #{row['choice'] + 1} → {result}",
                     [("closed", shots["closed"][20:330]), ("after lift", shots["lifted"][20:330])]))
    strip(rows, HERE / "film_thin.png", width=8.5)
    R.scene.close()


if __name__ == "__main__":
    pipeline_and_clutter()
    shelf()
    thin()
