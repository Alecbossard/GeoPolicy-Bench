"""Replay the source episodes and measure same-state action interventions in MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from geopolicy.runtime import setup

setup()

import mujoco
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix

from geopolicy.environment import SelectPlace
from geopolicy.sensors import student_state


TRAIN_SCENES = range(1000, 1250)
DEV_SCENES = range(100000, 100008)
TEST_SCENES = range(100008, 100024)
HISTORY = 6
HORIZON = 8
POSE_TOLERANCE = 2e-6
WRIST = "robot0_eye_in_hand"
ARENA_BYTES = 32 * 1024 * 1024


class ReplaySelectPlace(SelectPlace):
    def edit_model_xml(self, xml_str):
        # The default reserves over 1 GiB per data instance on Windows.
        model = ET.fromstring(super().edit_model_xml(xml_str))
        size = model.find("size")
        if size is None:
            size = ET.SubElement(model, "size")
        # MuJoCo's explicit arena replaces the legacy sizing hints.
        for attribute in ("njmax", "nstack"):
            size.attrib.pop(attribute, None)
        size.set("memory", str(ARENA_BYTES))
        return ET.tostring(model, encoding="unicode")


@dataclass
class Episode:
    metadata: dict
    actions: np.ndarray
    robot: np.ndarray
    wrist_in_world: np.ndarray
    timestamp: np.ndarray

    @classmethod
    def read(cls, root, scene):
        path = root / f"episode_{scene:06d}.h5"
        with h5py.File(path) as source:
            meta = json.loads(source.attrs["metadata"])
            episode = cls(
                meta,
                source["action"][:],
                source["state"][:],
                source["world_from_base"][:] @ source[f"{WRIST}/base_from_camera"][:],
                source["timestamp_s"][:],
            )
        if meta["scene_seed"] != scene or meta["episode_id"] != scene:
            raise ValueError(f"Episode identity mismatch in {path}")
        expected_split = "train" if scene in TRAIN_SCENES else "validation"
        if meta["split"] != expected_split or meta["control_hz"] != 20:
            raise ValueError(f"Unexpected source split or frequency in {path}")
        return episode

    def reset(self, env):
        meta = self.metadata
        return env.reset_scene(meta["scene_seed"], meta["object_id"], meta["goal_id"])

    def position(self, env):
        return env.object_positions()[self.metadata["object_id"]]


def integration_fingerprint(env):
    model, data = env.sim.model._model, env.sim.data._data
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, signature), dtype=np.float64)
    mujoco.mj_getState(model, data, state, signature)
    # Include scene-specific static transforms and task counters alongside MuJoCo data.
    identity = np.r_[state, model.body_pos.ravel(), env.phase, env.phase_ticks, env.timestep]
    return hashlib.sha256(identity.astype("<f8", copy=False).tobytes()).hexdigest()


def replay_episode(env, episode, read_grasp=False):
    obs = episode.reset(env)
    positions, contacts = [], []
    camera_max = 0.0
    obj = [env.cube, env.other][episode.metadata["object_id"]]
    for frame, action in enumerate(episode.actions):
        if not np.array_equal(student_state(obs), episode.robot[frame]):
            raise RuntimeError(f"Robot replay mismatch in scene {env.scene_seed}, frame {frame}")
        if abs(env.sim.data.time - episode.timestamp[frame]) > 1e-9:
            raise RuntimeError(f"Timestamp replay mismatch in scene {env.scene_seed}, frame {frame}")
        wrist = get_camera_extrinsic_matrix(env.sim, WRIST)
        camera_max = max(camera_max, float(np.max(np.abs(wrist - episode.wrist_in_world[frame]))))
        positions.append(episode.position(env))
        if read_grasp:
            contacts.append(env._check_grasp(env.robots[0].gripper, obj))
        obs, _, _, info = env.step(action)
    if camera_max > POSE_TOLERANCE or info["success"] != episode.metadata["success"]:
        raise RuntimeError(f"Camera pose or success replay mismatch in scene {env.scene_seed}")
    position_error = abs(info["placement_error_m"] - episode.metadata["placement_error_m"])
    if position_error > POSE_TOLERANCE:
        raise RuntimeError(f"Final placement replay mismatch in scene {env.scene_seed}")
    return np.asarray(positions), np.asarray(contacts), camera_max, float(position_error)


def label_chunk(root, scenes):
    env = ReplaySelectPlace(cameras=False)
    try:
        labels, audit = {}, []
        for scene in scenes:
            episode = Episode.read(root, scene)
            positions, _, camera_error, placement_error = replay_episode(env, episode)
            labels[f"episode_{scene:06d}"] = positions
            audit.append({
                "episode_id": scene,
                "frames": len(positions),
                "max_wrist_transform_element_difference": camera_error,
                "final_placement_distance_difference_m": placement_error,
                "peak_arena_bytes": env.sim.data._data.maxuse_arena,
            })
        return labels, audit
    finally:
        env.close()


def action_plans(actions):
    """Use the logged plan and change one interpretable part of it per intervention."""
    hold = actions.copy()
    hold[:, :6] = 0
    positive_y = actions.copy()
    positive_y[:, 1] = np.clip(actions[:, 1] + 0.45, -1, 1)
    negative_y = actions.copy()
    negative_y[:, 1] = np.clip(actions[:, 1] - 0.45, -1, 1)
    open_gripper = actions.copy()
    open_gripper[:, 6] = -1
    return {"recorded": actions, "hold_motion": hold, "plus_y": positive_y,
            "minus_y": negative_y, "open_gripper": open_gripper}


def branch_frames(positions, contacts):
    """Choose anchors from the factual task phase before evaluating any predictions."""
    grasp_frames = np.flatnonzero(contacts)
    lifted_frames = np.flatnonzero(contacts & (positions[:, 2] >= 0.925))
    if not len(grasp_frames) or not len(lifted_frames):
        raise ValueError("The episode does not contain a grasp and subsequent transport")
    candidates = {"approach": max(HISTORY - 1, int(grasp_frames[0]) - 4),
                  "transport": int(lifted_frames[0])}
    for frame in candidates.values():
        if frame + HORIZON >= len(positions):
            raise ValueError("An anchor cannot be checked on the recorded action suffix")
    return candidates


def measured_group(env, episode, phase, frame, factual_positions):
    start_fingerprint, branches = None, []
    recorded = episode.actions[frame:frame + HORIZON]
    for name, plan in action_plans(recorded).items():
        obs = episode.reset(env)
        # Replay the prefix rather than restoring qpos/qvel alone. The prefix also
        # reconstructs robosuite's controller, gripper and task state.
        for action in episode.actions[:frame]:
            obs, _, _, _ = env.step(action)
        fingerprint = integration_fingerprint(env)
        if start_fingerprint is None:
            start_fingerprint = fingerprint
        if fingerprint != start_fingerprint:
            raise RuntimeError("The integration state at the intervention changed across branches")
        if (not np.array_equal(episode.position(env), factual_positions[frame])
                or not np.array_equal(student_state(obs), episode.robot[frame])):
            raise RuntimeError("The intervention's initial cube or robot state changed")
        positions = []
        for action in plan:
            env.step(action)
            positions.append(episode.position(env))
        if name == "recorded" and not np.array_equal(
            positions, factual_positions[frame + 1:frame + HORIZON + 1]
        ):
            raise RuntimeError("Factual branch diverged from the full replay")
        branches.append({"name": name, "actions": plan.tolist(),
                         "positions_m": np.asarray(positions).tolist(),
                         "peak_arena_bytes": env.sim.data._data.maxuse_arena,
                         "initial_integration_sha256": fingerprint,
                         "identical_actions_to_recorded": bool(np.array_equal(plan, recorded))})
    return {"episode_id": episode.metadata["episode_id"], "frame": frame, "phase": phase,
            "initial_position_m": factual_positions[frame].tolist(),
            "initial_integration_sha256": start_fingerprint, "branches": branches}


def branch_chunk(root, scenes):
    env = ReplaySelectPlace(cameras=False)
    try:
        groups, exclusions = [], []
        for scene in scenes:
            episode = Episode.read(root, scene)
            positions, contacts, _, _ = replay_episode(env, episode, read_grasp=True)
            try:
                frames = branch_frames(positions, contacts)
            except ValueError as exc:
                exclusions.append({"episode_id": scene, "reason": str(exc)})
                continue
            for phase, frame in frames.items():
                groups.append(measured_group(env, episode, phase, frame, positions))
        return groups, exclusions
    finally:
        env.close()


def run_chunks(fn, root, scenes, workers):
    if workers == 1:
        return [fn(root, scenes)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fn, root, scenes[i::workers]) for i in range(workers)]
        return [job.result() for job in jobs]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=("all", "labels", "branches"), default="all")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least one")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.part in ("all", "labels"):
        scenes = [*TRAIN_SCENES, *DEV_SCENES, *TEST_SCENES]
        labels, audit = {}, []
        for chunk_labels, chunk_audit in run_chunks(label_chunk, args.dataset, scenes, args.workers):
            labels.update(chunk_labels)
            audit.extend(chunk_audit)
        with (args.out / "positions.tmp").open("wb") as handle:
            np.savez_compressed(handle, **dict(sorted(labels.items())))
        (args.out / "positions.tmp").replace(args.out / "positions.npz")
        write_json(args.out / "replay_audit.json", {
            "scene_count": len(audit),
            "frame_count": sum(row["frames"] for row in audit),
            "robot_state_exact_per_frame": True,
            "success_exact_per_episode": True,
            "timestamp_absolute_tolerance_s": 1e-9,
            "arena_capacity_bytes": ARENA_BYTES,
            "episodes": sorted(audit, key=lambda row: row["episode_id"]),
        })
        print(f"Verified factual replay for {len(labels)} episodes.", flush=True)
    if args.part in ("all", "branches"):
        groups, exclusions = [], []
        for chunk_groups, chunk_exclusions in run_chunks(
            branch_chunk, args.dataset, list(TEST_SCENES), args.workers
        ):
            groups.extend(chunk_groups)
            exclusions.extend(chunk_exclusions)
        if not groups:
            raise RuntimeError("No valid paired action groups were measured")
        write_json(args.out / "branches.json", {
            "horizon": HORIZON, "history_frames": HISTORY, "coordinate_frame": "world",
            "control_hz": 20, "requested_scenes": list(TEST_SCENES),
            "recorded_suffix_exact": True,
            "arena_capacity_bytes": ARENA_BYTES,
            "groups": sorted(groups, key=lambda group: (group["episode_id"], group["frame"])),
            "exclusions": sorted(exclusions, key=lambda row: row["episode_id"]),
        })
        print(f"Verified matched intervention groups: {len(groups)} ({len(exclusions)} exclusions).",
              flush=True)


if __name__ == "__main__":
    main()
