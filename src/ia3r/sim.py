"""MuJoCo stand-in for scenario A with known geometry (PLAN.md §8.3 step 6).

A utensil crock on a table holds one free target tool and static neighbours (head + handle boxes). A Robotiq 2F-85
(MuJoCo Menagerie) hangs from a free-floating flange in panda_link8 coordinates, welded to a mocap body, with the
DROID wrist stereo pair rigidly mounted at T_E_C. Every collision shape of the scene is a box, so the true surface
is sampled exactly. Rendered depth is axial (OpenCV z); pixel (u, v) looks along K⁻¹(u, v, 1).
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from .frames import View  # noqa: E402

GRIPPER_ROOT = "base_mount"
PREFIX = "gripper/"


@dataclass
class Box:
    name: str
    centre: np.ndarray  # world (m)
    rotation: np.ndarray  # 3×3, columns = box axes in world
    half: np.ndarray  # half sizes along the box axes (m)


@dataclass
class Tool:
    name: str
    foot: np.ndarray  # bottom centre of the head (world)
    axis: np.ndarray  # unit, head → handle top
    across: np.ndarray  # unit ⊥ axis: handle thickness direction
    head: np.ndarray  # (width, thickness, length) m
    handle: np.ndarray  # (width, thickness, length) m
    target: bool = False

    @property
    def rotation(self):
        x = np.cross(self.across, self.axis)
        return np.column_stack((x, self.across, self.axis))

    def boxes(self):
        r = self.rotation
        head_c = self.foot + self.axis * self.head[2] / 2
        handle_c = self.foot + self.axis * (self.head[2] + self.handle[2] / 2)
        return [
            Box(f"{self.name}_head", head_c, r, self.head / 2),
            Box(f"{self.name}_handle", handle_c, r, self.handle / 2),
        ]

    @property
    def top(self):
        return self.foot + self.axis * (self.head[2] + self.handle[2])


def rotz(angle):
    return Rotation.from_euler("z", angle).as_matrix()


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def crock_boxes(cfg):
    c = np.asarray(cfg["centre_m"], dtype=float)
    r, t, h, n = cfg["inner_radius_m"], cfg["wall_m"], cfg["height_m"], cfg["segments"]
    half_chord = (r + t) * np.tan(np.pi / n) + 1e-3
    boxes = [Box("crock_bottom", c + [0, 0, t / 2], np.eye(3), np.array([r + t, r + t, t / 2]))]
    for i in range(n):
        a = 2 * np.pi * i / n
        rot = rotz(a)  # x radial
        boxes.append(
            Box(
                f"crock_wall{i}", c + rot[:, 0] * (r + t / 2) + [0, 0, h / 2], rot, np.array([t / 2, half_chord, h / 2])
            )
        )
    return boxes


def table_box(cfg):
    lo, hi = np.asarray(cfg["lo_m"], dtype=float), np.asarray(cfg["hi_m"], dtype=float)
    return Box("table", (lo + hi) / 2, np.eye(3), (hi - lo) / 2)


def sample_tools(rng, cfg, crock):
    """Tools fanned out like a utensil crock: feet spread around the centre (azimuths evenly spaced + jitter), each
    leaning roughly outward, at most as far as keeps its axis inside the rim, flat faces roughly toward the centre.
    Tool 0 is the target."""
    count = cfg["count"]
    centre = np.asarray(crock["centre_m"], dtype=float)
    radius, height = crock["inner_radius_m"], crock["height_m"]
    offset = rng.uniform(0, 2 * np.pi)
    tools = []
    for i in range(count):
        azimuth = offset + 2 * np.pi * i / count + rng.normal(0, np.radians(cfg["azimuth_jitter_deg"]))
        rho = rng.uniform(*cfg["foot_radius_m"])
        direction = azimuth + rng.normal(0, np.radians(cfg["lean_jitter_deg"]))
        head = np.array(
            [
                rng.uniform(*cfg["head_width_m"]),
                rng.uniform(*cfg["head_thickness_m"]),
                rng.uniform(*cfg["head_length_m"]),
            ]
        )
        handle = np.array(
            [
                rng.uniform(*cfg["handle_width_m"]),
                rng.uniform(*cfg["handle_thickness_m"]),
                rng.uniform(*cfg["handle_length_m"]),
            ]
        )
        foot_xy = rho * np.array([np.cos(azimuth), np.sin(azimuth)])
        heading = np.array([np.cos(direction), np.sin(direction)])
        # largest lean whose axis stays inside the rim (minus the handle half width) at the rim height
        room = radius - cfg["rim_clearance_m"] - max(head[0], handle[0]) / 2
        b = foot_xy @ heading
        reach = -b + np.sqrt(max(b**2 - (foot_xy @ foot_xy - room**2), 0.0))
        max_lean = np.degrees(np.arctan2(reach, height - crock["wall_m"]))
        lean = np.radians(rng.uniform(cfg["lean_deg"][0], max(cfg["lean_deg"][0], min(cfg["lean_deg"][1], max_lean))))
        axis = np.array([*(np.sin(lean) * heading), np.cos(lean)])
        # thickness direction roughly radial (flat faces toward the centre), jittered about the axis
        radial = unit(np.array([*heading, 0.0]) - axis * (axis @ [*heading, 0.0]))
        across = Rotation.from_rotvec(axis * rng.normal(0, np.radians(cfg["roll_jitter_deg"]))).apply(radial)
        lift = crock["wall_m"] + (head[0] + head[1]) / 2 * np.sin(lean) + cfg["min_distance_m"] + 1e-3
        tools.append(Tool(f"tool{i}", centre + [*foot_xy, lift], axis, across, head, handle, i == 0))
    return tools


def _box_mesh(spec, name, half, texture_m):
    """Box mesh with per-face UVs at world scale (one texture repeat per ``texture_m``): MuJoCo's automatic
    mapping stretches or collapses textures on thin boxes, which would leave stereo nothing to match."""
    vertices, uvs, faces = [], [], []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            base = len(vertices)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                v = np.zeros(3)
                v[axis], v[a], v[b] = sign * half[axis], du * half[a], dv * half[b]
                vertices.append(v)
                uvs.append([(v[a] + 7 * axis) / texture_m, (v[b] + 3 * sign) / texture_m])
            quad = [(0, 1, 2), (0, 2, 3)]
            normal = np.zeros(3)
            normal[axis] = sign
            outward = np.cross(vertices[base + 1] - vertices[base], vertices[base + 2] - vertices[base]) @ normal > 0
            faces += [[base + i, base + (j if outward else k), base + (k if outward else j)] for i, j, k in quad]
    mesh = spec.add_mesh(name=name)
    mesh.uservert = np.asarray(vertices, dtype=float).ravel()
    mesh.usertexcoord = np.asarray(uvs, dtype=float).ravel()
    mesh.userface = np.asarray(faces).ravel()
    mesh.userfacetexcoord = np.asarray(faces).ravel()
    return mesh


def _add_box(spec, body, box, material, texture_m, local=None):
    """Collision box (hidden, group 3) plus a textured visual mesh at the same pose."""
    centre, rotation = (box.centre, box.rotation) if local is None else local
    quat = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
    geom = body.add_geom(name=box.name, type=mujoco.mjtGeom.mjGEOM_BOX, size=box.half, pos=centre, quat=quat, group=3)
    mesh = _box_mesh(spec, f"{box.name}_mesh", box.half, texture_m)
    body.add_geom(
        name=f"{box.name}_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name,
        pos=centre,
        quat=quat,
        material=material,
        contype=0,
        conaffinity=0,
        group=0,
        density=0,
    )
    return geom


def new_spec(cfg):
    """Empty MjSpec with the shared physics options, offscreen size, random-dot materials and light."""
    spec = mujoco.MjSpec()
    spec.option.timestep = cfg["physics"]["timestep_s"]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = cfg["camera"]["size"]
    spec.visual.quality.shadowsize = 4096
    for name, rgb1, rgb2 in cfg["materials"]:
        texture = spec.add_texture(
            name=name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            mark=mujoco.mjtMark.mjMARK_RANDOM,
            random=0.35,
            width=512,
            height=512,
            rgb1=rgb1,
            rgb2=rgb2,
            markrgb=[min(1.0, c * 1.8 + 0.1) for c in rgb1],
        )
        material = spec.add_material(name=name)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    light = spec.worldbody.add_light(pos=cfg["light"]["pos_m"], dir=cfg["light"]["dir"], castshadow=True)
    light.diffuse = [0.7, 0.7, 0.7]
    light.ambient = [0.35, 0.35, 0.35]
    return spec


def build_spec(tools, cfg, menagerie, gripper=True):
    """MjSpec of the scene. The target tool is a free body; neighbours, crock and table are static."""
    spec = new_spec(cfg)
    world = spec.worldbody
    texture_m = cfg["texture_m"]
    _add_box(spec, world, table_box(cfg["table"]), "table", texture_m)
    for box in crock_boxes(cfg["crock"]):
        _add_box(spec, world, box, "crock", texture_m)
    for tool in tools:
        if tool.target:
            body = world.add_body(
                name=tool.name, pos=tool.foot, quat=Rotation.from_matrix(tool.rotation).as_quat(scalar_first=True)
            )
            body.add_freejoint()
            for box in tool.boxes():
                local = (tool.rotation.T @ (box.centre - tool.foot), np.eye(3))
                g = _add_box(spec, body, box, "target", texture_m, local=local)
                g.density = cfg["tools"]["density_kg_m3"]
                g.friction = [cfg["tools"]["friction"], 0.005, 0.0001]
        else:
            for box in tool.boxes():
                _add_box(spec, world, box, "neighbour", texture_m)
    if gripper:
        add_gripper(spec, cfg, menagerie)
    return spec


def add_gripper(spec, cfg, menagerie):
    """Free flange (welded to a mocap body) carrying the DROID wrist stereo pair at T_E_C and the Menagerie
    Robotiq 2F-85 (base at flange z = mount_z_m + 0.0108 m, closing along flange y)."""
    world = spec.worldbody
    world.add_body(name="mocap", mocap=True, pos=cfg["physics"]["park_m"])
    ee = world.add_body(name="ee", pos=cfg["physics"]["park_m"], gravcomp=1)
    ee.add_freejoint(name="ee")
    t_e_c = np.asarray(cfg["camera"]["T_E_C"], dtype=float)
    k = intrinsics(cfg["camera"])
    fovy = np.degrees(2 * np.arctan(cfg["camera"]["size"][1] / 2 / k[1, 1]))
    for name, offset in (("left", 0.0), ("right", cfg["camera"]["baseline_m"])):
        # OpenCV (x right, y down, z forward) → MuJoCo camera (x right, y up, looks along −z)
        cam = ee.add_camera(name=name, pos=t_e_c[:3, 3] + offset * t_e_c[:3, 0], fovy=fovy)
        cam.quat = Rotation.from_matrix(t_e_c[:3, :3] @ np.diag([1, -1, -1])).as_quat(scalar_first=True)
    mount = cfg["gripper"]
    frame = ee.add_frame(
        pos=[0, 0, mount["mount_z_m"]], quat=Rotation.from_euler("z", 90, degrees=True).as_quat(scalar_first=True)
    )
    gripper = mujoco.MjSpec.from_file(str(Path(menagerie) / "robotiq_2f85" / "2f85.xml"))
    frame.attach_body(gripper.body(GRIPPER_ROOT), PREFIX, "")
    for body in spec.bodies:
        if body.name.startswith(PREFIX):
            body.gravcomp = 1
    weld = spec.add_equality(
        name="flange", type=mujoco.mjtEq.mjEQ_WELD, name1="mocap", name2="ee", objtype=mujoco.mjtObj.mjOBJ_BODY
    )
    weld.solref = cfg["physics"]["weld_solref"]


def intrinsics(camera):
    width, height = camera["size"]
    f = camera["focal_px"]
    return np.array([[f, 0, width / 2 - 0.5], [0, f, height / 2 - 0.5], [0, 0, 1]])


def overlapping(tools, cfg):
    """True when any tool box is closer than ``min_distance_m`` to another tool or the crock."""
    model = build_spec(tools, cfg, None, gripper=False).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(model.ngeom)]
    owner = [
        n.split("_")[0] if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else "visual" for g, n in enumerate(names)
    ]
    limit = cfg["tools"]["min_distance_m"]
    for a in range(model.ngeom):
        if not owner[a].startswith("tool"):
            continue
        for b in range(model.ngeom):
            if b == a or owner[b] in (owner[a], "table", "visual") or (owner[b].startswith("tool") and b < a):
                continue
            if mujoco.mj_geomDistance(model, data, a, b, limit + 0.01, None) < limit:
                return True
    return False


def sample_scene(rng, cfg, menagerie, attempts=200):
    """Rejection-sample tools that do not overlap, settle the target and keep it if it stays in the crock with its
    handle above the rim. Returns (scene, attempts used)."""
    t = cfg["tools"]
    rim = cfg["crock"]["centre_m"][2] + cfg["crock"]["height_m"]
    for attempt in range(1, attempts + 1):
        tools = sample_tools(rng, t, cfg["crock"])
        if overlapping(tools, cfg):
            continue
        scene = Scene(tools, cfg, menagerie)
        start = scene.target_pose()
        settled = scene.settle(t["settle_s"])
        moved = np.linalg.norm(settled[:3, 3] - start[:3, 3])
        speed = np.linalg.norm(scene.data.qvel[scene.target_dof : scene.target_dof + 6])
        if moved < t["max_settle_move_m"] and speed < 1e-2 and scene.handle()[0][2] > rim + t["min_protrusion_m"]:
            return scene, attempt
    raise RuntimeError("no stable scene found")


class Scene:
    def __init__(self, tools, cfg, menagerie):
        self.tools, self.cfg = tools, cfg
        self.model = build_spec(tools, cfg, menagerie).compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.k = intrinsics(cfg["camera"])
        self.t_e_c = np.asarray(cfg["camera"]["T_E_C"], dtype=float)
        m = self.model
        self.ee_qpos = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ee")]
        self.mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mocap")]
        self.target = next(t for t in tools if t.target)
        self.target_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.target.name)
        self.target_dof = m.jnt_dofadr[m.body_jntadr[self.target_body]]
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee")
        bodies = {b for b in range(m.nbody) if self._under(b, root)}
        self.gripper_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies}
        self.pad_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}{s}_pad{i}")
            for s in ("left", "right")
            for i in (1, 2)
        }
        self.target_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.target_body}
        self.renderer = None

    def _under(self, body, root):
        while body:
            if body == root:
                return True
            body = self.model.body_parentid[body]
        return False

    def set_ee(self, pose, mocap=True):
        q = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
        self.data.qpos[self.ee_qpos : self.ee_qpos + 3] = pose[:3, 3]
        self.data.qpos[self.ee_qpos + 3 : self.ee_qpos + 7] = q
        self.data.qvel[self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee")] :][:6] = 0
        if mocap:
            self.data.mocap_pos[self.mocap] = pose[:3, 3]
            self.data.mocap_quat[self.mocap] = q
        mujoco.mj_forward(self.model, self.data)

    def ee_pose(self):
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee")
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[body].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[body]
        return pose

    def settle(self, seconds):
        for _ in range(int(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        return self.target_pose()

    def target_pose(self):
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[self.target_body].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[self.target_body]
        return pose

    def snapshot(self):
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, state, spec)
        return state

    def restore(self, state):
        mujoco.mj_setState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)

    def _drive(self, start, end, seconds, ctrl, log):
        steps = max(1, int(round(seconds / self.model.opt.timestep)))
        path = interpolate_poses(start, end, steps + 1)[1:]
        for i, pose in enumerate(path):
            self.data.mocap_pos[self.mocap] = pose[:3, 3]
            self.data.mocap_quat[self.mocap] = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
            self.data.ctrl[0] = ctrl(i / steps)
            mujoco.mj_step(self.model, self.data)
            if log is not None:
                log.update(self.contacts())

    def execute(self, state, start, grasp, physics):
        """From settled ``state`` with the flange at ``start``: move to the pregrasp above ``grasp``, descend straight,
        close, lift along −z of the grasp and hold. Returns contact/outcome flags."""
        self.restore(state)
        self.set_ee(start)
        top0 = self.handle()[0]
        pre = grasp.copy()
        pre[:3, 3] -= grasp[:3, 2] * physics["pregrasp_m"]
        lift = grasp.copy()
        lift[:3, 3] -= grasp[:3, 2] * physics["lift_m"]
        approach, closing = set(), set()
        self._drive(start, pre, physics["move_s"], lambda t: 0.0, approach)
        self._drive(pre, grasp, physics["descend_s"], lambda t: 0.0, approach)
        pushed = float(np.linalg.norm(self.handle()[0] - top0))
        self._drive(grasp, grasp, physics["close_s"], lambda t: 255.0 * min(1.0, 1.5 * t), closing)
        self._drive(grasp, lift, physics["lift_s"], lambda t: 255.0, None)
        self._drive(lift, lift, physics["hold_s"], lambda t: 255.0, None)
        rise = float(self.handle()[0][2] - top0[2])
        pads = self.pad_touch()
        name = lambda g: mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)  # noqa: E731
        return dict(
            approach_contacts=sorted({name(o) for _, o in approach}),
            close_contacts=sorted({name(o) for _, o in closing}),
            pushed_m=pushed,
            rise_m=rise,
            pads_touching=len(pads),
            success=bool(rise >= physics["success_lift_m"] and len(pads) == 2),
        )

    def handle(self):
        """Target handle top, axis (head → top) and thickness direction at the current state (world)."""
        t, pose = self.target, self.target_pose()
        r = pose[:3, :3] @ t.rotation.T
        return r @ (t.top - t.foot) + pose[:3, 3], r @ t.axis, r @ t.across

    def boxes(self):
        """Every collision box of the scene at the current state (world frame)."""
        out = []
        for g in range(self.model.ngeom):
            if g in self.gripper_geoms or self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            out.append(
                Box(
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g),
                    self.data.geom_xpos[g].copy(),
                    self.data.geom_xmat[g].reshape(3, 3).copy(),
                    self.model.geom_size[g].copy(),
                )
            )
        return out

    def render(self, pose, stereo=True):
        """Left RGB, left axial depth (m) and, for stereo, the side-by-side BGR pair at flange pose ``pose``."""
        if self.renderer is None:
            width, height = self.cfg["camera"]["size"]
            self.renderer = mujoco.Renderer(self.model, height, width)
            self.depth_renderer = self.renderer
            samples = self.cfg["camera"].get("depth_offsamples")
            if samples is not None:
                # The multisampled depth buffer puts silhouette pixels up to ~2 cm in front of every surface. The
                # context reads offsamples when it is made, so depth gets its own context with ``samples``.
                default = self.model.vis.quality.offsamples
                self.model.vis.quality.offsamples = samples
                self.depth_renderer = mujoco.Renderer(self.model, height, width)
                self.model.vis.quality.offsamples = default
        self.set_ee(pose)
        r = self.renderer
        r.disable_depth_rendering()
        r.update_scene(self.data, camera="left")
        left = r.render().copy()
        d = self.depth_renderer
        d.enable_depth_rendering()
        d.update_scene(self.data, camera="left")
        depth = d.render().copy()
        d.disable_depth_rendering()
        pair = None
        if stereo:
            r.update_scene(self.data, camera="right")
            right = r.render().copy()
            pair = np.concatenate((left, right), axis=1)[:, :, ::-1].copy()
        return left, depth, pair

    def camera_pose(self, ee):
        return ee @ self.t_e_c

    def ideal_view(self, observation, pose, rgb, depth, max_depth):
        valid = np.isfinite(depth) & (depth > 0) & (depth < max_depth)
        return View(
            observation, rgb, np.where(valid, depth, np.nan).astype(np.float32), valid, self.k, self.camera_pose(pose)
        )

    def contacts(self):
        """(gripper geom, other geom) pairs in contact now, excluding the target."""
        pairs = []
        for c in self.data.contact[: self.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.gripper_geoms) == (b in self.gripper_geoms):
                continue
            other = b if a in self.gripper_geoms else a
            if other not in self.target_geoms and c.dist < 0:
                pairs.append((a if a in self.gripper_geoms else b, other))
        return pairs

    def hull_boxes(self, slab):
        """Planner body from the open gripper's collision shapes (flange frame): per shape, the exact bounding box
        of each ``slab``-thick z slice of its convex hull (MuJoCo collides meshes as their convex hulls). A
        superset of the gripper that follows slanted links far more tightly than one box per link."""
        from scipy.spatial import ConvexHull

        m, d, state = self.model, self.data, self.snapshot()
        self.set_ee(np.eye(4))
        ee = self.ee_pose()
        boxes = {}
        for g in sorted(self.gripper_geoms):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                v = np.array(np.meshgrid(*[[-h, h] for h in m.geom_size[g]])).reshape(3, -1).T
            else:
                raise ValueError(f"geom {g}: only mesh and box collision shapes are supported")
            v = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - ee[:3, 3]) @ ee[:3, :3]
            edges = {
                tuple(sorted((a, b)))
                for s in ConvexHull(v).simplices
                for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2]))
            }
            a, b = v[[e[0] for e in edges]], v[[e[1] for e in edges]]
            lo, hi = v[:, 2].min(), v[:, 2].max()
            cuts = np.append(np.arange(lo, hi, slab), hi)
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
            for k, (z0, z1) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
                pts = [v[(v[:, 2] >= z0) & (v[:, 2] <= z1)]]
                for z in (z0, z1):  # hull edges crossing the slice planes
                    t = (z - a[:, 2]) / np.where(a[:, 2] == b[:, 2], np.nan, b[:, 2] - a[:, 2])
                    ok = (t >= 0) & (t <= 1)
                    pts.append(a[ok] + t[ok, None] * (b[ok] - a[ok]))
                p = np.concatenate(pts)
                boxes[f"{name.removeprefix(PREFIX)}_{k}"] = [p.min(axis=0).tolist(), p.max(axis=0).tolist()]
        self.restore(state)
        return boxes

    def pad_touch(self):
        touching = set()
        for c in self.data.contact[: self.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            for pad, other in ((a, b), (b, a)):
                if pad in self.pad_geoms and other in self.target_geoms:
                    touching.add(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, pad).split("_")[0])
        return touching


def box_surface(box, spacing):
    """Points on the six faces of ``box`` on a grid of ``spacing`` (world frame)."""
    points = []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        grids = [
            np.linspace(-box.half[a], box.half[a], max(2, int(np.ceil(2 * box.half[a] / spacing)) + 1)) for a in others
        ]
        u, v = np.meshgrid(*grids, indexing="ij")
        for sign in (-1, 1):
            local = np.zeros((u.size, 3))
            local[:, others[0]], local[:, others[1]] = u.ravel(), v.ravel()
            local[:, axis] = sign * box.half[axis]
            points.append(local)
    local = np.concatenate(points)
    return local @ box.rotation.T + box.centre


def interpolate_poses(start, end, count):
    rotations = Rotation.from_matrix(np.stack([start[:3, :3], end[:3, :3]]))
    from scipy.spatial.transform import Slerp

    slerp = Slerp([0, 1], rotations)
    out = np.repeat(np.eye(4)[None], count, axis=0)
    s = np.linspace(0, 1, count)
    out[:, :3, :3] = slerp(s).as_matrix()
    out[:, :3, 3] = start[:3, 3] + s[:, None] * (end[:3, 3] - start[:3, 3])
    return out
