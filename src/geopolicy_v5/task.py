"""Two-candidate Panda placement with a single optional wrist RGB-D read."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from geopolicy.sensors import deproject
from geopolicy.v3.metrics import Tracker
from geopolicy.v3.stages import TwoObjectsOneGoal
from geopolicy.environment import CAMERAS
from robosuite.environments.manipulation.lift import Lift
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
import mujoco


CONDITIONS = ("nominal", "fixed_partial", "fixed_blocked", "both_blocked")
RESOLUTION = 192
MAX_STEPS = 190
STABILITY = {
    "minimum_seconds": 1.0,
    "minimum_previous_lift_m": 0.89,
    "cube_half_extent_m": 0.021,
    "tray_inner_half_xy_m": [0.063, 0.06],
    "containment_margin_m": 0.001,
    "center_height_m": [0.816, 0.855],
    "minimum_finger_width_m": 0.045,
    "maximum_linear_speed_m_s": 0.02,
    "maximum_angular_speed_rad_s": 0.25,
}


@dataclass(frozen=True)
class Scene:
    scene_id: int
    positions: np.ndarray
    goal: np.ndarray
    target: int
    condition: str
    mask_offset: float


def scene(scene_id: int) -> Scene:
    if not isinstance(scene_id, (int, np.integer)) or scene_id < 0:
        raise ValueError("A scene ID must be a nonnegative integer")
    rng = np.random.default_rng(np.random.SeedSequence([5036205, scene_id]))
    positions = np.array([[0.045, -0.084, 0.821], [0.045, 0.084, 0.821]])
    positions = positions[rng.permutation(2)]
    positions[:, :2] += rng.uniform([-0.025, -0.021], [0.025, 0.021], (2, 2))
    goal = np.array([-0.10, rng.choice([-0.188, 0.188]), 0.825])
    goal[:2] += rng.uniform([-0.022, -0.012], [0.022, 0.012])
    return Scene(
        int(scene_id),
        positions,
        goal,
        int(scene_id // len(CONDITIONS) % 2),
        CONDITIONS[scene_id % len(CONDITIONS)],
        float(rng.uniform(-1, 1)),
    )


class BenchPlace(TwoObjectsOneGoal):
    def __init__(self):
        self.spec = scene(0)
        super().__init__(cameras=False)

    def _reset_internal(self):
        Lift._reset_internal(self)
        for obj, position in zip((self.cube, self.other), self.spec.positions):
            self.sim.data.set_joint_qpos(obj.joints[0], np.r_[position, [1, 0, 0, 0]])
        self.goal_positions[0] = self.spec.goal
        self.sim.model.body_pos[self.goal_body_ids[0]] = [*self.spec.goal[:2], 0.8]
        self.sim.forward()
        self.phase = self.phase_ticks = 0
        self.max_lift = 0.0
        self.collision_steps = 0
        self.wrong_object_lifted = False

    def step(self, action):
        obs, reward, done, info = Lift.step(self, np.clip(action, -1, 1))
        heights = self.object_positions()[:, 2]
        self.max_lift = max(self.max_lift, float(heights[self.target_object]))
        self.wrong_object_lifted |= bool(
            heights[1 - self.target_object] > STABILITY["minimum_previous_lift_m"]
        )
        self.collision_steps += int(self.forbidden_contact())
        info.update(self.metrics())
        return obs, reward, done, info


def _projection(xyz, intrinsic, world_from_camera):
    xyz_camera = (xyz - world_from_camera[:3, 3]) @ world_from_camera[:3, :3]
    return (xyz_camera[:2] / xyz_camera[2]) * intrinsic.diagonal()[:2] + intrinsic[:2, 2]


def _occlude(rgb, spec, view, intrinsic, extrinsic):
    if spec.condition == "nominal" or (view == "wrist" and spec.condition != "both_blocked"):
        return
    if spec.condition == "both_blocked":
        rgb[:] = 0
        return
    xy = _projection(spec.positions[spec.target], intrinsic, extrinsic)
    if spec.condition == "fixed_partial":
        x = int(np.clip(round(xy[0] + 4 * spec.mask_offset), 0, RESOLUTION))
        y = int(round(xy[1]))
        rgb[max(0, y - 16) : y + 17, max(0, x - 16) : x] = 0
    else:
        x, y = np.round(xy).astype(int)
        rgb[max(0, y - 17) : y + 18, max(0, x - 17) : x + 18] = 0


def _detections(rgb, depth, intrinsic, extrinsic):
    cloud = deproject(rgb, depth, intrinsic, extrinsic)
    x, y, z, red, green, blue = cloud.T
    # Known table/cube dimensions and a workspace crop filter fingertips and tray.
    workspace = (x > -0.015) & (x < 0.12) & (abs(y) < 0.14) & (z > 0.81) & (z < 0.854)
    masks = (
        (red > 0.22) & (red > 1.45 * green) & (red > 1.45 * blue),
        (green > 0.22) & (green > 1.45 * red) & (green > 1.45 * blue),
    )
    detections = []
    for mask in masks:
        points = cloud[mask & workspace, :3]
        # Estimate XY from the top surface rather than a mixture of visible side faces.
        top = points[points[:, 2] > 0.836]
        support = len(top)
        xyz = None
        if support:
            xy = (top[:, :2].min(axis=0) + top[:, :2].max(axis=0)) / 2
            xyz = [float(xy[0]), float(xy[1]), 0.821]
        detections.append({"xyz": xyz, "pixels": support})
    return detections


class Task:
    """Owns an environment; the offscreen renderer is created on first camera read."""

    def __init__(self):
        self.env = BenchPlace()
        self.renderer = None
        self._spec = None
        self._obs = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.renderer is not None:
            self.renderer.close()
        self.env.close()

    def reset(self, spec):
        self.env.spec = spec
        self._obs = self.env.reset_scene(spec.scene_id, spec.target)
        self._spec = spec
        return self._obs

    def observe(self, spec, view):
        if view not in ("fixed", "wrist"):
            raise ValueError("view must be fixed or wrist")
        if spec is not self._spec:
            self.reset(spec)
        env = self.env
        if self.renderer is None:
            self.renderer = mujoco.Renderer(env.sim.model._model, RESOLUTION, RESOLUTION)
        name = CAMERAS[view == "wrist"]
        self.renderer.update_scene(env.sim.data._data, camera=name)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render()
        intrinsic = get_camera_intrinsic_matrix(env.sim, name, RESOLUTION, RESOLUTION)
        extrinsic = get_camera_extrinsic_matrix(env.sim, name)
        _occlude(rgb, spec, view, intrinsic, extrinsic)
        return _detections(rgb, depth, intrinsic, extrinsic)

    def rollout(self, spec, pick_xyz, *, offsets=None):
        started = perf_counter()
        if spec is not self._spec:
            self.reset(spec)
        obs = self._obs
        self._spec = None  # The next rollout always starts from the original state.
        if pick_xyz is None:
            return {
                "physical_success": False,
                "strict_v2_success": False,
                "failure_stage": "no_detection",
                "sim_time_s": 0.0,
                "step_count": 0,
                "collision_steps": 0,
                "wall_s": perf_counter() - started,
                "waypoints": None,
            }
        pick = np.asarray(pick_xyz, dtype=float)
        if pick.shape != (3,) or not np.isfinite(pick).all():
            raise ValueError("pick_xyz must be three finite world coordinates")
        if offsets is None:
            offsets = np.zeros((8, 3))
        offsets = np.asarray(offsets, dtype=float)
        if offsets.shape != (8, 3) or not np.isfinite(offsets).all():
            raise ValueError("offsets must have shape (8, 3) and be finite")
        points = waypoints(pick, spec.goal) + offsets
        tracker = Tracker(STABILITY)
        phase = ticks = 0
        initial_time = self.env.sim.data.time
        for step in range(1, MAX_STEPS + 1):
            eef = obs["robot0_eef_pos"]
            command = np.clip((points[phase] - eef) / 0.05, -0.8, 0.8)
            grip = -1.0 if phase in (0, 1, 6, 7) else 1.0
            action = np.r_[command, [0.0, 0.0, 0.0], grip].astype(np.float32)
            obs, _, _, info = self.env.step(action)
            tracker.update(self.env, obs, action, info)
            if tracker.physical.success:
                break
            ticks += 1
            distance = np.linalg.norm(points[phase] - obs["robot0_eef_pos"])
            reached = distance < (0.012 if phase in (1, 5) else 0.022)
            if phase in (2, 6):
                reached = ticks >= 12
            if phase < 7 and reached:
                phase += 1
                ticks = 0
        outcome = tracker.summary()
        if not outcome["lifted"] and self.env.wrong_object_lifted:
            outcome["failure_stage"] = "wrong_object_lifted"
        outcome.update(
            step_count=step,
            sim_time_s=float(self.env.sim.data.time - initial_time),
            wall_s=perf_counter() - started,
            collision_steps=self.env.collision_steps,
            waypoints=points.tolist(),
        )
        return outcome


def waypoints(pick, goal):
    return np.stack(
        (
            pick + [0, 0, 0.14],
            pick + [0, 0, 0.002],
            pick + [0, 0, 0.002],
            np.array([pick[0], pick[1], 0.99]),
            goal + [0, 0, 0.165],
            goal + [0, 0, 0.013],
            goal + [0, 0, 0.013],
            goal + [0, 0, 0.17],
        )
    )
