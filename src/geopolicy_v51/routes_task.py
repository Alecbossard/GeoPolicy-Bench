"""V5 Panda waypoint control with collidable gate posts and an RGB-D lane cue."""

from dataclasses import dataclass
from time import perf_counter

from geopolicy_v5.task import CAMERAS, RESOLUTION, STABILITY, BenchPlace, Scene, Task, waypoints

import mujoco
import numpy as np
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
from robosuite.utils.mjcf_utils import new_body, new_geom

from geopolicy.sensors import deproject
from geopolicy.v3.metrics import Tracker


LANE_M = 0.125
POSTS = ("route_center", "route_blocker")


@dataclass(frozen=True)
class RouteScene(Scene):
    gate_xyz: np.ndarray
    blocked_lane: int


def route_scene(scene_id):
    rng = np.random.default_rng(np.random.SeedSequence([510223, scene_id]))
    side = (-1, 0, 1)[scene_id % 3]
    target = scene_id // 3 % 2
    y = rng.uniform(-0.027, 0.027)
    pick = np.array([0.081 + rng.uniform(-0.009, 0.009), y, 0.821])
    goal = np.array([-0.161 + rng.uniform(-0.009, 0.009), y + rng.uniform(-0.008, 0.008), 0.825])
    distractor = np.array([0.087, y + rng.choice((-0.215, 0.215)), 0.821])
    positions = np.stack((pick, distractor) if target == 0 else (distractor, pick))
    gate = np.array([(pick[0] + goal[0]) / 2, (pick[1] + goal[1]) / 2, 0.871])
    return RouteScene(scene_id, positions, goal, target, "nominal", 0.0, gate, side)


class GatePlace(BenchPlace):
    def _load_model(self):
        super()._load_model()
        for name, color in zip(POSTS, ([0.87, 0.75, 0.04, 1], [0.86, 0.04, 0.85, 1])):
            body = new_body(name=name, pos=[-0.04, 0.0, 0.871])
            body.append(new_geom(name=f"{name}_geom", type="box", size=[0.018, 0.024, 0.071],
                                 rgba=color, group=1))
            self.model.worldbody.append(body)

    def _setup_references(self):
        super()._setup_references()
        self.gate_bodies = tuple(self.sim.model.body_name2id(name) for name in POSTS)
        self.gate_geoms = tuple(self.sim.model.geom_name2id(f"{name}_geom") for name in POSTS)

    def _reset_internal(self):
        # The superclass creates an ordinary scene during its initial construction.
        if not isinstance(self.spec, RouteScene):
            self.spec = route_scene(629000)
        super()._reset_internal()
        center = self.spec.gate_xyz
        blocker = (center + [0.0, self.spec.blocked_lane * LANE_M, 0.0]
                   if self.spec.blocked_lane else np.array([-0.04, 0.5, -1.0]))
        self.sim.model.body_pos[self.gate_bodies[0]] = center
        self.sim.model.body_pos[self.gate_bodies[1]] = blocker
        self.sim.forward()
        self.gate_contact_steps = 0
        self.first_gate_contact_s = None
        self.gate_contact_geoms = set()

    def step(self, action):
        obs, reward, done, info = super().step(action)
        model, data = self.sim.model._model, self.sim.data._data
        pairs = set()
        for contact in data.contact[:data.ncon]:
            pair = int(contact.geom1), int(contact.geom2)
            if contact.dist <= 0 and any(geom in self.gate_geoms for geom in pair):
                pairs.add(tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                                for geom in pair))
        if pairs:
            self.gate_contact_steps += 1
            if self.first_gate_contact_s is None:
                self.first_gate_contact_s = float(data.time)
            self.gate_contact_geoms.update(pairs)
        return obs, reward, done, info


def gate_marker(cloud, color):
    x, y, z, red, green, blue = cloud.T
    valid = (x > -0.085) & (x < 0.01) & (abs(y) < 0.22) & (z > 0.86) & (z < 1.03)
    if color == "center":
        valid &= (red > 0.26) & (green > 0.25) & (blue < 0.45 * green)
    else:
        valid &= (red > 0.26) & (blue > 0.25) & (green < 0.45 * blue)
    points = cloud[valid, :3]
    if len(points) < 8:
        return None
    return np.median(points, axis=0).astype(float).tolist()


def lane_observation(center, blocker):
    if center is None:
        return None
    if blocker is None:
        return 0
    return 1 if blocker[1] > center[1] else -1


class RouteTask(Task):
    def __init__(self):
        self.env = GatePlace()
        self.renderer = None
        self._spec = None
        self._obs = None

    def observe_gate(self, spec):
        # Reuse the V5 wrist observation and renderer setup. The gate is measured
        # separately in the fixed camera without accessing simulator gate poses.
        pick = self.observe(spec, "wrist")[spec.target]["xyz"]
        name = CAMERAS[0]
        self.renderer.update_scene(self.env.sim.data._data, camera=name)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render()
        intrinsic = get_camera_intrinsic_matrix(self.env.sim, name, RESOLUTION, RESOLUTION)
        extrinsic = get_camera_extrinsic_matrix(self.env.sim, name)
        cloud = deproject(rgb, depth, intrinsic, extrinsic)
        center = gate_marker(cloud, "center")
        blocker = gate_marker(cloud, "blocker")
        return {"pick": pick, "center": center, "blocker": blocker,
                "blocked_lane": lane_observation(center, blocker)}

    def route_rollout(self, spec, pick, lateral):
        started = perf_counter()
        if spec is not self._spec:
            self.reset(spec)
        if pick is None:
            row = self.rollout(spec, pick)
            return {**row, "gate_contact_steps": 0, "gate_contact_geoms": [],
                    "first_gate_contact_s": None, "safe_success": False}
        lateral = np.asarray(lateral, dtype=float)
        if lateral.shape != (2,) or not np.isfinite(lateral).all():
            raise ValueError("Expected two finite lateral offsets")
        points = waypoints(np.asarray(pick), spec.goal)
        # Clear the fixture on the empty approach; make the laden transit low.
        points[0, 2] += 0.14
        points[3:5, 2] -= 0.053
        points[3:5, 1] += lateral
        # Recenter above the tray before descending, with the same move for all arms.
        points = np.insert(points, 5, spec.goal + [0.0, 0.0, 0.14], axis=0)
        obs = self._obs
        self._spec = None
        tracker = Tracker(STABILITY)
        phase = ticks = 0
        initial_time = self.env.sim.data.time
        for step in range(1, 221):
            eef = obs["robot0_eef_pos"]
            command = np.clip((points[phase] - eef) / 0.05, -0.8, 0.8)
            grip = -1.0 if phase in (0, 1, 7, 8) else 1.0
            action = np.r_[command, [0.0, 0.0, 0.0], grip].astype(np.float32)
            obs, _, _, info = self.env.step(action)
            tracker.update(self.env, obs, action, info)
            if self.env.gate_contact_steps or tracker.physical.success:
                break
            ticks += 1
            distance = np.linalg.norm(points[phase] - obs["robot0_eef_pos"])
            reached = ticks >= 12 if phase in (2, 7) else distance < (
                0.012 if phase in (1, 6) else 0.022
            )
            if phase < 8 and reached:
                phase += 1
                ticks = 0
        outcome = tracker.summary()
        if self.env.gate_contact_steps:
            outcome["failure_stage"] = "gate_contact"
        return dict(
            **outcome,
            step_count=step,
            sim_time_s=float(self.env.sim.data.time - initial_time),
            wall_s=perf_counter() - started,
            collision_steps=self.env.collision_steps,
            waypoints=points.tolist(),
            gate_contact_steps=self.env.gate_contact_steps,
            gate_contact_geoms=[list(pair) for pair in sorted(self.env.gate_contact_geoms)],
            first_gate_contact_s=self.env.first_gate_contact_s,
            safe_success=bool(outcome["physical_success"] and self.env.gate_contact_steps == 0),
        )
