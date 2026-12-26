"""Simulation scene for the 12/15 meeting: an outside view (gripper at the nominal pregrasp), the wrist view with the
contact ROI, and close-ups of the uniform 5 mm, contact-ROI and shifted-ROI maps over the true surfaces.
The maps use ideal or stereo depth at the same budget.

    uv run python docs/meeting/1215/sim_fig.py docs/meeting/1215/sim.png --scene 4   # → sim_scene.png, sim_cloud.png
    uv run python docs/meeting/1215/sim_fig.py docs/meeting/1215/sim_stereo.png --scene 4 --depth stereo
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

EN = False


def tr(ko, en):
    return en if EN else ko


ROOT = Path(__file__).resolve().parents[3]


def capture(index, depth="ideal"):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "scripts"))
    import simulate_scenario_a as S

    import ia3r.sim as sim
    from ia3r import gpu

    cfg = yaml.safe_load(Path("configs/scenario_a_sim.yaml").read_text())
    cfg["depth"] = [depth]
    comparison = yaml.safe_load(Path(cfg["comparison_config"]).read_text())
    baseline = yaml.safe_load(Path(cfg["baseline_config"]).read_text())
    evaluation = yaml.safe_load(Path(cfg["evaluation_config"]).read_text())
    settings = yaml.safe_load(Path(cfg["labels"]).read_text())["settings"]
    envelope = dict(
        lo=np.asarray(evaluation["gripper"]["open_envelope_lo_m"]),
        hi=np.asarray(evaluation["gripper"]["open_envelope_hi_m"]),
        margin=evaluation["passage_margin_m"],
    )
    kept = {}
    sample, noisy, build, assess = sim.sample_scene, S.noisy, S.build_maps, S.assess

    def sample_scene(*args, **kwargs):
        scene, attempts = sample(*args, **kwargs)
        kept["scene"], kept["state"] = scene, scene.snapshot()
        return scene, attempts

    def nominal(*args):
        kept["nominal"] = noisy(*args)
        return kept["nominal"]

    def build_maps(xyz, rgb, rois, *args, **kwargs):
        out = build(xyz, rgb, rois, *args, **kwargs)
        kept["maps"], kept["rois"] = out[0], rois
        return out

    def record(xyz, poses, body, travel, reach, closing, target=None, use_gpu=False):
        if target is not None:
            kept["truth"], kept["target"] = np.asarray(xyz).copy(), target
        return assess(xyz, poses, body, travel, reach, closing, target, use_gpu)

    sim.sample_scene, S.noisy, S.build_maps, S.assess = sample_scene, nominal, build_maps, record
    S.simulate(index, cfg, comparison, baseline, settings, envelope, use_gpu=gpu.available())
    kept["cfg"], kept["tcp"] = cfg, settings["tcp_offset_m"]
    return kept


def render_outside(scene, state, ee, cfg):
    import mujoco

    scene.restore(state)
    scene.set_ee(ee)
    renderer = mujoco.Renderer(scene.model, 720, 960)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = np.asarray(cfg["crock"]["centre_m"]) + [0, 0, 0.18]
    camera.distance, camera.azimuth, camera.elevation = 0.75, 205, -28
    option = mujoco.MjvOption()
    renderer.update_scene(scene.data, camera=camera, scene_option=option)
    return renderer.render().copy()


def draw(index, output, depth="ideal"):
    kept = capture(index, depth)
    scene, cfg = kept["scene"], kept["cfg"]
    nominal = kept["nominal"]
    pregrasp = nominal.copy()
    pregrasp[:3, 3] -= nominal[:3, 2] * cfg["grasp"]["pregrasp_m"]
    outside = render_outside(scene, kept["state"], pregrasp, cfg)
    scene.restore(kept["state"])
    wrist, _, _ = scene.render(pregrasp, stereo=False)
    roi = kept["rois"]["contact"]
    centre, half = (roi.lo + roi.hi) / 2, (roi.hi - roi.lo) / 2
    grasp = roi.poses[0]
    k, t_b_c = scene.k, pregrasp @ scene.t_e_c
    corners = np.array(np.meshgrid(*zip(roi.lo, roi.hi, strict=True), indexing="ij")).reshape(3, -1).T
    world = corners @ grasp[:3, :3].T + grasp[:3, 3]
    cam = (world - t_b_c[:3, 3]) @ t_b_c[:3, :3]
    cu, cv = (cam @ k.T)[:, 0] / cam[:, 2], (cam @ k.T)[:, 1] / cam[:, 2]
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(corners[i] != corners[j]) == 1]

    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    plt.rcParams["font.size"] = 9
    fig, scene_axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    _, cloud_axes = plt.subplots(1, 3, figsize=(9.0, 2.9), layout="constrained")
    axes = list(scene_axes) + list(cloud_axes)
    axes[0].imshow(outside)
    axes[0].set_title(tr("MuJoCo 장면 (그리퍼는 pregrasp)", "MuJoCo scene (gripper at pregrasp)"), fontsize=9)
    axes[1].imshow(wrist)
    for i, j in edges:
        axes[1].plot(cu[[i, j]], cv[[i, j]], color="#ffb000", lw=1.3)
    axes[1].set_xlim(0, wrist.shape[1])
    axes[1].set_ylim(wrist.shape[0], 0)
    axes[1].set_title(tr("손목 영상과 접촉 ROI", "wrist image + contact ROI"), fontsize=9)
    margin = 0.012
    truth = (kept["truth"].astype(float) - grasp[:3, 3]) @ grasp[:3, :3] - centre
    tnear = np.all(np.abs(truth) <= half + margin, axis=1) & kept["target"]
    map_panels = [
        (tr("균일 5 mm", "uniform 5 mm"), "uniform"),
        (tr("접촉 ROI", "contact ROI"), "contact"),
        (tr("옮긴 ROI (대조군)", "shifted ROI (control)"), "shifted_contact"),
    ]
    for ax, (title, name) in zip(axes[2:], map_panels, strict=True):
        m = kept["maps"][name]
        local = (m.xyz.astype(float) - grasp[:3, 3]) @ grasp[:3, :3] - centre
        near = np.all(np.abs(local) <= half + margin, axis=1)
        inside = np.all(np.abs(local) <= half, axis=1)
        ax.scatter(truth[tnear, 1] * 1000, truth[tnear, 2] * 1000, s=0.3, c="#d9dce1", linewidths=0, rasterized=True)
        ax.scatter(local[near, 1] * 1000, local[near, 2] * 1000, s=3, c="#1f5fbf", linewidths=0)
        hy, hz = half[1] * 1000, half[2] * 1000
        ax.plot([-hy, hy, hy, -hy, -hy], [-hz, -hz, hz, hz, -hz], color="#ffb000", lw=1.3)
        ax.set_xlim(-hy - margin * 1000, hy + margin * 1000)
        ax.set_ylim(hz + margin * 1000, -hz - margin * 1000)
        ax.set_aspect("equal")
        counts = tr("\n상자 안 {:,}점 (전체 {:,}점)", "\n{:,} pts in box ({:,} total)")
        ax.set_title(title + counts.format(int(inside.sum()), len(m)), fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    scene_axes[0].figure.savefig(output.with_name(output.stem + "_scene.png"), dpi=200)
    cloud_axes[0].figure.savefig(output.with_name(output.stem + "_cloud.png"), dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=int, default=4)
    parser.add_argument("--depth", choices=["ideal", "stereo"], default="ideal")
    parser.add_argument("--en", action="store_true", help="English labels")
    args = parser.parse_args()
    global EN
    EN = args.en
    draw(args.scene, args.output.resolve(), args.depth)


if __name__ == "__main__":
    main()
