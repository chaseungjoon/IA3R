"""Re-simulate a study scene from its seed and film executions (12/22 meeting pictures).

A scene of ``outputs/harder_scenarios/study/<run>`` is rebuilt exactly as harder_study.py samples it; the state after
the observation is the settled scene (rendering only moves the flange, executions restore and set it). The chosen
candidate is read back from the scene's npz, so the replay executes the same grasp and is checked against the
recorded outcome. Frames come from a free external camera; candidate grippers can be drawn into it.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scenario_smoke import FAMILIES, load_config  # noqa: E402

from ia3r import scenes as Y  # noqa: E402
from ia3r import sim as S  # noqa: E402

STUDY = ROOT / "outputs" / "harder_scenarios" / "study"
PINCH = 0.1583
# open 2F-85 in the flange frame (closing along y, approach along z): stem, palm, two fingers to the pad tips
GRIPPER = [((0, 0, 0.06), (0, 0, 0.12)), ((0, -0.0425, 0.12), (0, 0.0425, 0.12)),
           ((0, -0.0425, 0.12), (0, -0.0425, PINCH + 0.019)), ((0, 0.0425, 0.12), (0, 0.0425, PINCH + 0.019))]


class Replay:
    def __init__(self, run, family, index, condition="ideal", pick_place=False, dynamic=False):
        cfg = load_config(ROOT / "configs" / "harder_scenarios.yaml")
        self.cfg = dict(cfg, _pick_place=pick_place)
        tag = ("_pp" if pick_place else "") + ("_dyn" if dynamic else "")
        self.sid = f"{family}{tag}_{index:03d}"
        self.family, self.fam = family, cfg["families"][family]
        path = STUDY / run / "scenes"
        self.rows = json.loads((path / f"{self.sid}.json").read_text())["rows"]
        self.npz = np.load(path / f"{self.sid}_{condition}.npz")
        self.condition = condition
        rng = np.random.default_rng([cfg["seed"], 7, FAMILIES.index(family), int(pick_place), int(dynamic), index])
        self.scene, _ = Y.sample(rng, family, self.cfg, cfg["menagerie"])
        tgt = self.scene.target.name
        self.centre = Y.transform(self.scene.object_pose(tgt), Y.surface(self.scene.target.asset)).mean(axis=0)
        _, rotation = Y.approach_frame(rng, self.fam, cfg)
        self.poses = Y.observation_poses(rng, self.centre, rotation, cfg["observe"])
        self.scene.set_ee(self.poses[-1])
        if dynamic:  # the push is the only later draw from rng (harder_study.py, mid-observation)
            self.before = self.scene.snapshot()
            Y.push(rng, self.scene, cfg["dynamic"])
        self.state = self.scene.snapshot()
        self.support = set(self.fam["support_parts"])

    def row(self, planner, rule):
        return next(r for r in self.rows if r["condition"] == self.condition and r["planner"] == planner
                    and r["rule"] == rule)

    def pose(self, choice, depth_m=0.0):
        p = np.array(self.npz["cands"][choice % len(self.npz["cands"])], dtype=float)
        p[:3, 3] += p[:3, 2] * depth_m
        return p

    def camera(self, distance=0.75, azimuth=200.0, elevation=-35.0, lookat=None):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = self.centre if lookat is None else lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        return cam

    def still(self, cam, grippers=(), size=(640, 420), park=True, state=None):
        """The settled scene with ``grippers`` [(flange pose, rgba)] drawn as thin capsules."""
        self.scene.restore(self.state if state is None else state)
        if park:
            self.scene.set_ee(np.array([[1, 0, 0, 0.55], [0, 1, 0, 0], [0, 0, 1, 1.2], [0, 0, 0, 1.0]]))
        r = mujoco.Renderer(self.scene.model, size[1], size[0])
        r.update_scene(self.scene.data, camera=cam)
        for pose, rgba in grippers:
            draw(r.scene, pose, rgba)
        img = r.render()
        r.close()
        return img

    def film(self, grasp, cam, size=(640, 420)):
        """Execute ``grasp`` from the observation start; frames at the pregrasp, the first approach hit (if any),
        the end of the entry, closed, and after the lift. Returns (frames dict, execute result)."""
        scene, renderer = self.scene, mujoco.Renderer(self.scene.model, size[1], size[0])
        shots, segment, tgt = {}, [0], scene.target.name

        def shot(name):
            renderer.update_scene(scene.data, camera=cam)
            shots[name] = renderer.render().copy()

        def drive(start, end, seconds, ctrl, log):
            k = segment[0]
            segment[0] += 1
            steps = max(1, int(round(seconds / scene.model.opt.timestep)))
            path = S.interpolate_poses(start, end, steps + 1)[1:]
            hit_at = None
            for i, pose in enumerate(path):
                scene.data.mocap_pos[scene.mocap] = pose[:3, 3]
                q = S.Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
                scene.data.mocap_quat[scene.mocap] = q
                scene.data.ctrl[0] = ctrl(i / steps)
                mujoco.mj_step(scene.model, scene.data)
                if log is not None:
                    log.update(scene.contacts())
                    if k == 1 and hit_at is None and any(scene.geom_owner[o] not in (tgt, *self.support)
                                                         for _, o in log):
                        hit_at = i
                if hit_at is not None and i == min(hit_at + 60, len(path) - 1) and "hit" not in shots:
                    shot("hit")
            shot({0: "pregrasp", 1: "entry", 2: "closed"}.get(k, "lifted"))

        scene._drive = drive
        try:
            retreat = self.cfg["execute"]["shelf_retreat_m"] if self.fam["approach"] == "front" else None
            out = scene.execute(self.state, self.poses[0], grasp, self.cfg, retreat=retreat)
        finally:
            del scene._drive
            renderer.close()
        return shots, out


def draw(scn, pose, rgba, width=0.0022):
    for a, b in GRIPPER:
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.asarray(rgba, dtype=np.float32))
        pa = pose[:3, :3] @ np.asarray(a) + pose[:3, 3]
        pb = pose[:3, :3] @ np.asarray(b) + pose[:3, 3]
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, pa, pb)
        scn.ngeom += 1


def verdict_r2(npz, rules, map_name="uniform"):
    """Rule R2 on map ``map_name`` from the saved per-candidate clearances and unseen counts."""
    unseen = npz["unknown"].sum(axis=1) / int(npz["lattice"])
    return ((npz[f"{map_name}_other"] >= rules["margin_m"]) & (npz[f"{map_name}_support"] >= -rules["support_allow_m"])
            & (unseen <= rules["unseen_max"]))


def crop(img, frac=(0.0, 1.0, 0.0, 1.0)):
    h, w = img.shape[:2]
    return img[int(frac[0] * h):int(frac[1] * h), int(frac[2] * w):int(frac[3] * w)]
