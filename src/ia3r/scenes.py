"""Harder YCB scenes for the next simulation study (configs/harder_scenarios.yaml; PLAN.md §10).

Families: ``clutter`` (pile on the table), ``shelf`` (target in the back row of a compartment, horizontal approach
under a board), ``bin`` (deep bin, steep approach past the walls) and ``thin`` (flat objects lying on the table).
Modifiers: ``pick_place`` (carry the target to a tray) and ``dynamic`` (the target is pushed in the middle of the
observation). Objects are YCB scans (scripts/download_ycb.py) with CoACD convex pieces for collision and the
textured scan for rendering (scripts/prepare_ycb_assets.py); shelf, bin and tray are boxes. The gripper, wrist
stereo rig and physics are the scenario-A sim's (ia3r.sim), so the map, ROI and planner code applies unchanged.

The true surface of each object is its dense scan samples (``surface.npy``, ~1 mm) moved to the object's pose, and
of each fixture its box faces. Segmentation renders give per-pixel object ids, so the target's observed points
(the input GraspGenX needs) come without a learned segmenter; that is the oracle part of this setup.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import sim as S

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Item:
    name: str  # instance name in the model (obj0, obj1, ...)
    ycb: str
    pose: np.ndarray  # initial world pose of the scan frame
    target: bool = False
    asset: dict = field(default_factory=dict)


def load_asset(assets, ycb):
    folder = Path(assets) / ycb
    info = json.loads((folder / "asset.json").read_text())
    info["folder"] = folder
    info["collision"] = sorted((folder / "collision").glob("*.obj"))
    return info


def surface(info):
    if "_surface" not in info:
        info["_surface"] = np.load(info["folder"] / "surface.npy")
    return info["_surface"]


def transform(pose, xyz):
    return np.asarray(xyz) @ pose[:3, :3].T + pose[:3, 3]


def pose_from(rotation, position):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, position
    return pose


# ---------------------------------------------------------------------------------------------------------------
# fixtures


def fixtures(family, cfg, rng):
    """Static boxes of the family (besides the table) and the support height / region the objects go on."""
    boxes = []
    if family["support"] == "shelf":
        s = family["shelf"]
        h = rng.uniform(*s["height_m"])
        t, x0, d, w, z0 = s["board_m"], s["front_x_m"], s["depth_m"], s["width_m"], s["bottom_z_m"]
        cx = x0 + d / 2
        eye = np.eye(3)
        boxes += [
            S.Box("shelf_bottom", np.array([cx, 0, z0 - t / 2]), eye, np.array([d / 2, w / 2 + t, t / 2])),
            S.Box("shelf_top", np.array([cx, 0, z0 + h + t / 2]), eye, np.array([d / 2, w / 2 + t, t / 2])),
            S.Box(
                "shelf_back", np.array([x0 + d + t / 2, 0, z0 + h / 2]), eye, np.array([t / 2, w / 2 + t, h / 2 + t])
            ),
            S.Box("shelf_left", np.array([cx, w / 2 + t / 2, z0 + h / 2]), eye, np.array([d / 2, t / 2, h / 2])),
            S.Box("shelf_right", np.array([cx, -w / 2 - t / 2, z0 + h / 2]), eye, np.array([d / 2, t / 2, h / 2])),
            S.Box("shelf_leg", np.array([cx, 0, z0 / 2 - t / 2]), eye, np.array([d / 2, w / 2, z0 / 2 - t / 2])),
        ]
        support = dict(
            z=z0,
            front=(x0 + 0.02, x0 + d * 0.45),
            back=(x0 + d * 0.55, x0 + d - 0.02),
            y=(-w / 2 + 0.02, w / 2 - 0.02),
            height=h,
        )
    elif family["support"] == "bin":
        b = family["bin"]
        h = rng.uniform(*b["height_m"])
        boxes += open_box("bin", np.asarray(b["centre_m"]), np.asarray(b["inner_m"]) / 2, h, b["wall_m"])
        half = np.asarray(b["inner_m"]) / 2 - 0.02
        support = dict(
            z=b["wall_m"],
            x=(b["centre_m"][0] - half[0], b["centre_m"][0] + half[0]),
            y=(b["centre_m"][1] - half[1], b["centre_m"][1] + half[1]),
            height=h,
        )
    else:
        r = family["region_m"]
        support = dict(
            z=0.0,
            x=(r["centre"][0] - r["half"][0], r["centre"][0] + r["half"][0]),
            y=(r["centre"][1] - r["half"][1], r["centre"][1] + r["half"][1]),
        )
    return boxes, support


def open_box(name, centre_xy, half_inner, height, wall):
    """Bottom + four walls of an open container on the table (z = 0)."""
    cx, cy = centre_xy
    hx, hy = half_inner
    eye = np.eye(3)
    return [
        S.Box(f"{name}_bottom", np.array([cx, cy, wall / 2]), eye, np.array([hx + wall, hy + wall, wall / 2])),
        S.Box(
            f"{name}_wallx0",
            np.array([cx - hx - wall / 2, cy, height / 2]),
            eye,
            np.array([wall / 2, hy + wall, height / 2]),
        ),
        S.Box(
            f"{name}_wallx1",
            np.array([cx + hx + wall / 2, cy, height / 2]),
            eye,
            np.array([wall / 2, hy + wall, height / 2]),
        ),
        S.Box(
            f"{name}_wally0", np.array([cx, cy - hy - wall / 2, height / 2]), eye, np.array([hx, wall / 2, height / 2])
        ),
        S.Box(
            f"{name}_wally1", np.array([cx, cy + hy + wall / 2, height / 2]), eye, np.array([hx, wall / 2, height / 2])
        ),
    ]


# ---------------------------------------------------------------------------------------------------------------
# placement


def footprint(info, rotation):
    """xy centre offset and radius of the scan rotated by ``rotation`` (about its own origin), and its lowest z."""
    p = surface(info) @ rotation.T
    lo, hi = p.min(axis=0), p.max(axis=0)
    c = (lo[:2] + hi[:2]) / 2
    return c, float(np.linalg.norm(p[:, :2] - c, axis=1).max()), float(lo[2])


def flat_rotation(info, yaw):
    """Rotation laying the object on its largest face: OBB axes ordered by the scan's spread along them (largest →
    world x, smallest → world z), then turned ``yaw`` about z."""
    obb = np.asarray(info["obb_transform"])
    local = (surface(info) - obb[:3, 3]) @ obb[:3, :3]
    axes = obb[:3, :3][:, np.argsort(np.ptp(local, axis=0))[::-1]].copy()
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return S.rotz(yaw) @ axes.T


def place(rng, family, support, infos, cfg):
    """Initial poses for every object. ``drop``: random orientation, staggered heights above the region (the
    physics settles them into a pile). ``upright``/``flat``: resting orientation and non-overlapping footprints."""
    mode, poses, discs = family["placement"], [], []
    if mode == "drop":
        z = support["z"] + 0.02
        for info in infos:
            r = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
            c, radius, low = footprint(info, r)
            xy = [rng.uniform(*support["x"]), rng.uniform(*support["y"])] - c
            poses.append(pose_from(r, [*xy, z - low]))
            z += float(np.ptp((surface(info) @ r.T)[:, 2])) + 0.01
        return poses
    rows = None
    if family["support"] == "shelf":
        rows = ["front"] * (len(infos) - family["_back"]) + ["back"] * family["_back"]
    for i, info in enumerate(infos):
        for _ in range(200):
            yaw = rng.uniform(0, 2 * np.pi)
            r = S.rotz(yaw) if mode == "upright" else flat_rotation(info, yaw)
            c, radius, low = footprint(info, r)
            xr = support[rows[i]] if rows else support["x"]
            xy = np.array([rng.uniform(*xr), rng.uniform(*support["y"])])
            if family["support"] == "shelf" and float(np.ptp((surface(info) @ r.T)[:, 2])) > support["height"] - 0.03:
                break  # too tall for this compartment
            if all(np.linalg.norm(xy - q) > radius + rq + 0.006 for q, rq in discs):
                discs.append((xy, radius))
                poses.append(pose_from(r, [*(xy - c), support["z"] - low + 0.002]))
                break
        else:
            poses.append(None)
        if len(poses) == i:
            poses.append(None)
    return poses


# ---------------------------------------------------------------------------------------------------------------
# model


def build(items, boxes, cfg, menagerie, gripper=True):
    spec = S.new_spec(cfg)
    world = spec.worldbody
    tex = cfg["texture_m"]
    S._add_box(spec, world, S.table_box(cfg["table"]), "table", tex)
    for box in boxes:
        S._add_box(spec, world, box, "crock", tex)
    o = cfg["object"]
    for item in items:
        info = item.asset
        texture = spec.add_texture(
            name=f"{item.name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(ROOT / info["texture"])
        )
        material = spec.add_material(name=f"{item.name}_mat")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
        body = world.add_body(
            name=item.name,
            pos=item.pose[:3, 3],
            quat=Rotation.from_matrix(item.pose[:3, :3]).as_quat(scalar_first=True),
        )
        body.add_freejoint()
        density = info["mass_kg"] / max(info["hull_volume_m3"], 1e-7)
        for k, path in enumerate(info["collision"]):
            mesh = spec.add_mesh(name=f"{item.name}_hull{k}", file=str(path))
            g = body.add_geom(
                name=f"{item.name}_hull{k}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh.name,
                group=3,
                density=density,
            )
            g.friction = o["friction"]
            g.condim = o["condim"]  # 6: rolling friction too, so round fruit and balls come to rest
        visual = spec.add_mesh(name=f"{item.name}_visual", file=str(ROOT / info["visual"]))
        body.add_geom(
            name=f"{item.name}_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=visual.name,
            material=material.name,
            contype=0,
            conaffinity=0,
            group=0,
            density=0,
        )
    if gripper:
        S.add_gripper(spec, cfg, menagerie)
    return spec


class YcbScene(S.Scene):
    """Same flange, cameras, rendering and gripper bookkeeping as ia3r.sim.Scene, with YCB objects."""

    def __init__(self, items, boxes, cfg, menagerie):
        self.items, self.fixture_boxes, self.cfg = items, boxes, cfg
        self.model = build(items, boxes, cfg, menagerie).compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        m = self.model
        self.k = S.intrinsics(cfg["camera"])
        self.t_e_c = np.asarray(cfg["camera"]["T_E_C"], dtype=float)
        self.ee_qpos = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ee")]
        self.mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mocap")]
        self.body = {it.name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, it.name) for it in items}
        self.qpos = {n: m.jnt_qposadr[m.body_jntadr[b]] for n, b in self.body.items()}
        self.qvel = {n: m.jnt_dofadr[m.body_jntadr[b]] for n, b in self.body.items()}
        self.set_target(next(it.name for it in items if it.target))
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee")
        bodies = {b for b in range(m.nbody) if self._under(b, root)}
        self.gripper_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies}
        self.pad_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{S.PREFIX}{s}_pad{i}")
            for s in ("left", "right")
            for i in (1, 2)
        }
        self.geom_owner = np.array([self._owner(g) for g in range(m.ngeom)], dtype=object)
        self.renderer = None
        self.seg_renderer = None

    def set_target(self, name):
        """Make object instance ``name`` the target: what execute lifts and checks pad contact with, and what
        contacts are not counted against (table clearing picks one object after another)."""
        m = self.model
        self.target = next(it for it in self.items if it.name == name)
        self.target_body = self.body[name]
        self.target_dof = self.qvel[name]
        self.target_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.target_body}

    def _owner(self, g):
        b = int(self.model.geom_bodyid[g])
        if g in self.gripper_geoms:
            return "gripper"
        for name, body in self.body.items():
            if body == b:
                return name
        # fixture part: table, shelf_bottom, shelf_top, bin_wallx0, tray_bottom, ... (collision box or its visual)
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g).removesuffix("_visual")

    def object_pose(self, name):
        b = self.body[name]
        return pose_from(self.data.xmat[b].reshape(3, 3), self.data.xpos[b])

    def settle(self, seconds, hold=()):
        """Step ``seconds``; bodies in ``hold`` are pinned at their current pose (used while dropping one by one)."""
        pinned = {n: self.data.qpos[self.qpos[n] : self.qpos[n] + 7].copy() for n in hold}
        for _ in range(int(seconds / self.model.opt.timestep)):
            for n, q in pinned.items():
                self.data.qpos[self.qpos[n] : self.qpos[n] + 7] = q
                self.data.qvel[self.qvel[n] : self.qvel[n] + 6] = 0
            mujoco.mj_step(self.model, self.data)
        return max(
            float(np.linalg.norm(self.data.qvel[self.qvel[n] : self.qvel[n] + 6])) for n in self.body if n not in pinned
        )

    def true_surface(self, spacing):
        """Dense true surface (N, 3) of every object and fixture at the current state, and the owner of each
        (object instance or fixture part, as in ``segment``)."""
        xyz, owner = [], []
        for it in self.items:
            p = transform(self.object_pose(it.name), surface(it.asset))
            xyz.append(p)
            owner += [it.name] * len(p)
        for box in self.fixture_boxes + [S.table_box(self.cfg["table"])]:
            p = S.box_surface(box, spacing)
            xyz.append(p)
            owner += [box.name] * len(p)
        return np.concatenate(xyz).astype(np.float32), np.array(owner)

    def segment(self, pose):
        """Per-pixel owner name (object instance, fixture, table, gripper or '') at flange pose ``pose``."""
        if self.renderer is None:
            self.render(pose, stereo=False)
        # the RGB context, switched to segmentation: every GL context holds its own copy of all YCB textures
        r = self.renderer
        self.set_ee(pose)
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera="left")
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        ids = seg[..., 0]
        geom = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
        out = np.full(ids.shape, "", dtype=object)
        out[geom] = self.geom_owner[ids[geom]]
        return out

    def close(self):
        for r in (self.renderer, getattr(self, "depth_renderer", None), self.seg_renderer):
            if r is not None:
                r.close()
        self.renderer = self.seg_renderer = None

    def execute(self, state, start, grasp, cfg, place=None, retreat=None):
        """From ``state`` with the flange at ``start``: move to the pregrasp ``pregrasp_m`` back along the grasp's
        approach, go straight in, close, lift ``lift_m`` straight up (world z) and hold. With ``retreat`` (shelf)
        lift only ``shelf_lift_m`` and then back out ``retreat`` m along the approach. Lifted = both pads on the
        target and the target carried ``success_lift_m``. With ``place`` (pick_place goal) then carry above the
        tray and open. Contacts are with anything but the target."""
        e, phys = cfg["execute"], cfg["physics"]
        self.restore(state)
        self.set_ee(start)
        p0 = self.object_pose(self.target.name)[:3, 3].copy()
        pre = grasp.copy()
        pre[:3, 3] -= grasp[:3, 2] * e["pregrasp_m"]
        up = grasp.copy()
        up[2, 3] += e["lift_m"] if retreat is None else e["shelf_lift_m"]
        lift = up.copy()
        if retreat is not None:  # under a shelf board: a little up, then back out along the approach
            lift[:3, 3] -= grasp[:3, 2] * retreat
        approach, closing = set(), set()
        self._drive(start, pre, phys["move_s"], lambda t: 0.0, approach)
        self._drive(pre, grasp, e.get("descend_s", phys["descend_s"]), lambda t: 0.0, approach)
        pushed = float(np.linalg.norm(self.object_pose(self.target.name)[:3, 3] - p0))
        self._drive(grasp, grasp, phys["close_s"], lambda t: 255.0 * min(1.0, 1.5 * t), closing)
        self._drive(grasp, up, phys["lift_s"], lambda t: 255.0, None)
        if retreat is not None:
            self._drive(up, lift, phys["lift_s"], lambda t: 255.0, None)
        self._drive(lift, lift, phys["hold_s"], lambda t: 255.0, None)
        p1 = self.object_pose(self.target.name)[:3, 3]
        rise, moved = float(p1[2] - p0[2]), float(np.linalg.norm(p1 - p0))
        pads = self.pad_touch()
        name = lambda g: self.geom_owner[g]  # noqa: E731
        out = dict(
            approach_contacts=sorted({name(o) for _, o in approach}),
            close_contacts=sorted({name(o) for _, o in closing}),
            pushed_m=pushed,
            rise_m=rise,
            moved_m=moved,
            pads_touching=len(pads),
            lifted=bool(len(pads) == 2 and moved >= e["success_lift_m"] and rise > 0.01),
        )
        if place is not None and out["lifted"]:
            goal = np.asarray(place["goal"]["centre_m"], dtype=float)
            carry = lift.copy()
            carry[2, 3] = place["carry_z_m"]
            over = carry.copy()
            over[:2, 3] += goal - (lift[:3, :3] @ [0, 0, 0.158] + lift[:3, 3])[:2]
            self._drive(lift, carry, phys["move_s"], lambda t: 255.0, None)
            self._drive(carry, over, phys["move_s"] * 2, lambda t: 255.0, None)
            self._drive(over, over, place["release_s"], lambda t: 255.0 * (1 - min(1.0, 2 * t)), None)
            self.settle(1.0)
            p = self.object_pose(self.target.name)[:3, 3]
            half = np.asarray(place["goal"]["half_m"])
            out["placed"] = bool(np.all(np.abs(p[:2] - goal) <= half) and p[2] < place["goal"]["height_m"] + 0.05)
        return out


# ---------------------------------------------------------------------------------------------------------------
# sampling


def sample(rng, name, cfg, menagerie, attempts=20):
    """A settled scene of family ``name``. Returns (scene, info dict)."""
    family = dict(cfg["families"][name])
    pool = family["pool"]
    targets = pool if family["target_pool"] == "same" else family["target_pool"]
    for attempt in range(1, attempts + 1):
        boxes, support = fixtures(family, cfg, rng)
        if cfg.get("_pick_place"):
            g = cfg["pick_place"]["goal"]
            boxes += open_box("tray", np.asarray(g["centre_m"]), np.asarray(g["half_m"]), g["height_m"], g["wall_m"])
        if family["support"] == "shelf":
            front = int(rng.integers(family["rows"]["front"][0], family["rows"]["front"][1] + 1))
            back = int(rng.integers(family["rows"]["back"][0], family["rows"]["back"][1] + 1))
            family["_back"] = back
            target_ycb = str(rng.choice(targets))
            names = [str(n) for n in rng.choice(pool, front + back - 1, replace=True)]
            names.insert(front, target_ycb)  # first back-row slot
            target_index = front
        else:
            count = int(rng.integers(family["count"][0], family["count"][1] + 1))
            target_ycb = str(rng.choice(targets))
            others = [n for n in pool if n != target_ycb]
            names = [target_ycb] + [str(n) for n in rng.choice(others, count - 1, replace=len(others) < count - 1)]
            target_index = 0
        infos = [load_asset(cfg["assets"], n) for n in names]
        poses = place(rng, family, support, infos, cfg)
        if poses[target_index] is None:
            continue
        items = [
            Item(f"obj{i}", n, p, i == target_index, info)
            for i, (n, p, info) in enumerate(zip(names, poses, infos, strict=True))
            if p is not None
        ]
        scene = settle_scene(items, boxes, cfg, menagerie, family["placement"] == "drop")
        if scene is None:  # the target left its support
            continue
        target_pose = scene.object_pose(scene.target.name)
        if in_support(target_pose[:3, 3], family, support):
            return scene, dict(
                family=name,
                attempts=attempt,
                objects=[it.ycb for it in scene.items],
                dropped=len(items) - len(scene.items),
                target=scene.target.ycb,
                support={k: v for k, v in support.items() if not isinstance(v, np.ndarray)},
            )
        scene.close()
    raise RuntimeError(f"no settled {name} scene in {attempts} attempts")


def settle_scene(items, boxes, cfg, menagerie, drop):
    """Compile and settle; objects that left the table (fell off or rolled away) are removed and the rest rebuilt
    at their settled poses and settled again. None if the target left, or the scene does not come to rest."""
    o, table = cfg["object"], cfg["table"]
    for _ in range(3):
        scene = YcbScene(items, boxes, cfg, menagerie)
        scene.set_ee(pose_from(np.eye(3), cfg["physics"]["park_m"]))
        if drop:  # one by one, the rest pinned in the air
            order = [it.name for it in items]
            for k in range(len(order)):
                scene.settle(o["settle_s"] / 2, hold=order[k + 1 :])
            drop = False
        speed = scene.settle(o["settle_s"])
        poses = {it.name: scene.object_pose(it.name) for it in items}
        on = {
            n
            for n, p in poses.items()
            if p[2, 3] > -0.01
            and np.all(p[:2, 3] >= np.asarray(table["lo_m"][:2]))
            and np.all(p[:2, 3] <= np.asarray(table["hi_m"][:2]))
        }
        if scene.target.name not in on:
            scene.close()
            return None
        if len(on) == len(items):
            if speed < o["max_speed"]:
                return scene
            scene.close()
            return None
        scene.close()
        items = [Item(it.name, it.ycb, poses[it.name], it.target, it.asset) for it in items if it.name in on]
    return None


def in_support(p, family, support):
    if family["support"] == "shelf":
        return support["front"][0] - 0.02 <= p[0] <= support["back"][1] + 0.02 and p[2] > support["z"] - 0.01
    return support["x"][0] - 0.05 <= p[0] <= support["x"][1] + 0.05 and p[2] > support["z"] - 0.01


# ---------------------------------------------------------------------------------------------------------------
# observation


def approach_frame(rng, family, cfg):
    """Unit approach direction (flange +z) and flange rotation: from above (``top``) or through the shelf opening
    (``front``), tilted up to ``tilt_deg`` in a random direction; the closing axis is random about the approach
    for ``top`` and horizontal for ``front``."""
    tilt = np.radians(rng.uniform(0, family["tilt_deg"]))
    phi = rng.uniform(0, 2 * np.pi)
    if family["approach"] == "front":
        base = np.array([1.0, 0, 0])
        d = Rotation.from_rotvec(np.array([0, np.sin(phi), np.cos(phi)]) * tilt).apply(base)
        y = np.cross([0, 0, 1.0], d)
        y /= np.linalg.norm(y)
    else:
        d = np.array([np.sin(tilt) * np.cos(phi), np.sin(tilt) * np.sin(phi), -np.cos(tilt)])
        a = rng.uniform(0, 2 * np.pi)
        y = np.cross(d, [np.cos(a), np.sin(a), 0.0])
        y /= np.linalg.norm(y)
    return d, np.column_stack((np.cross(y, d), y, d))


def observation_poses(rng, centre, rotation, observe, pinch_m=0.1583):
    """Flange poses whose pinch point moves from ``back_m`` (plus a sideways offset) to ``stop_m`` from
    ``centre`` along the approach direction."""
    d = rotation[:, 2]
    side = rotation @ [*(rng.normal(size=2)), 0]
    side *= observe["side_m"] / max(np.linalg.norm(side), 1e-9)
    start = pose_from(rotation, centre - d * (observe["back_m"] + pinch_m) + side)
    end = pose_from(rotation, centre - d * (observe["stop_m"] + pinch_m))
    return S.interpolate_poses(start, end, observe["frames"])


def push(rng, scene, dynamic):
    """Dynamic modifier: move the target in the table plane and turn it, then settle."""
    name = scene.target.name
    q = scene.qpos[name]
    angle = rng.uniform(0, 2 * np.pi)
    scene.data.qpos[q : q + 2] += rng.uniform(*dynamic["move_m"]) * np.array([np.cos(angle), np.sin(angle)])
    scene.data.qpos[q + 2] += 0.005
    turn = Rotation.from_euler("z", rng.uniform(-1, 1) * dynamic["yaw_deg"], degrees=True)
    current = Rotation.from_quat(scene.data.qpos[q + 3 : q + 7], scalar_first=True)
    scene.data.qpos[q + 3 : q + 7] = (turn * current).as_quat(scalar_first=True)
    scene.data.qvel[scene.qvel[name] : scene.qvel[name] + 6] = 0
    mujoco.mj_forward(scene.model, scene.data)
    scene.settle(1.0)
