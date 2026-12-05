"""Replay annotations and controlled RGB-D occlusion for the SAM 2 benchmark."""

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from geopolicy.sensors import deproject, student_state

CAMERA = "agentview"
PRE_FRAMES = 8
GAP_FRAMES = 12
POST_FRAMES = 8
MIN_MASK_PIXELS = 4
CUBE_HALF_SIDE_M = 0.021


@dataclass(frozen=True)
class Clip:
    episode_id: int
    frames: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    intrinsic: np.ndarray
    base_from_camera: np.ndarray
    centers_base: np.ndarray
    masks: np.ndarray
    natural_audit: dict
    source_path: Path


def clip_indices(actions):
    """Anchor a fixed-length clip to the first four sustained close commands."""
    closing = actions[:, -1] > 0
    starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(closing, 4).all(axis=1))
    if not len(starts) or starts[0] + PRE_FRAMES + GAP_FRAMES + POST_FRAMES > len(actions):
        raise ValueError("The episode has no sustained close followed by a full clip")
    return np.arange(starts[0], starts[0] + PRE_FRAMES + GAP_FRAMES + POST_FRAMES)


def replay_clip(path, expected_id):
    """Read model inputs from HDF5 and annotate their time-aligned simulation states."""
    from geopolicy.environment import CAMERAS, SelectPlace
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_real_depth_map

    with h5py.File(path) as episode:
        metadata = json.loads(episode.attrs["metadata"])
        if metadata["episode_id"] != expected_id or metadata["split"] != "validation":
            raise ValueError(f"{path} does not match the reserved validation episode {expected_id}")
        actions = episode["action"][:]
        frames = clip_indices(actions)
        originals = {
            camera: (episode[camera]["rgb"][:], episode[camera]["depth_m"][:])
            for camera in CAMERAS
        }
        source = episode[CAMERA]
        rgb, depth = (array[frames] for array in originals[CAMERA])
        intrinsic = source["intrinsic"][frames]
        base_from_camera = source["base_from_camera"][frames]
        world_from_base = episode["world_from_base"][:]
        states = episode["state"][:]
    h, w = depth.shape[-2:]
    if h != w:
        raise ValueError("SelectPlace video replay expects square RGB-D frames")
    env = SelectPlace(cameras=True, resolution=h)
    centers = []
    masks = []
    count_by_camera = {camera: [] for camera in CAMERAS}
    rgb_max = depth_max = state_max = pose_max = 0.0
    try:
        obs = env.reset_scene(metadata["scene_seed"], metadata["object_id"], metadata["goal_id"])
        body = env.object_ids[metadata["object_id"]]
        geoms = np.flatnonzero(env.sim.model.geom_bodyid == body)
        for i, action in enumerate(actions):
            state_max = max(state_max, float(np.max(np.abs(states[i] - student_state(obs)))))
            for camera in CAMERAS:
                replay_rgb = obs[camera + "_image"][::-1]
                replay_depth = get_real_depth_map(
                    env.sim, obs[camera + "_depth"]
                )[::-1].squeeze()
                original_rgb, original_depth = originals[camera]
                rgb_max = max(rgb_max, float(np.max(np.abs(
                    replay_rgb.astype(np.int16) - original_rgb[i].astype(np.int16)
                ))))
                depth_max = max(depth_max, float(np.max(np.abs(replay_depth - original_depth[i]))))
                # The renderer returns element IDs in channel 1, in bottom-up order.
                seg = env.sim.render(
                    camera_name=camera, width=w, height=h, depth=False, segmentation=True
                )[::-1, :, 1]
                mask = np.isin(seg, geoms)
                count_by_camera[camera].append(int(mask.sum()))
                if camera == CAMERA and frames[0] <= i <= frames[-1]:
                    masks.append(mask)
                    base_from_world = np.linalg.inv(world_from_base[i])
                    point = env.sim.data.body_xpos[body]
                    centers.append(base_from_world[:3, :3] @ point + base_from_world[:3, 3])
                    replay_pose = base_from_world @ get_camera_extrinsic_matrix(env.sim, camera)
                    pose_max = max(pose_max, float(np.max(np.abs(
                        replay_pose - base_from_camera[i - frames[0]]
                    ))))
            if i + 1 < len(actions):
                obs, *_ = env.step(action)
    finally:
        env.close()
    if rgb_max > 2 or depth_max > 1e-4 or state_max > 1e-5 or pose_max > 1e-5:
        raise ValueError(
            f"Episode {expected_id} annotation failed replay alignment "
            f"(rgb={rgb_max}, depth={depth_max}, state={state_max}, pose={pose_max})"
        )
    audit = {
        camera: {
            "frames": len(counts),
            "fully_hidden_frames": counts.count(0),
            "min_visible_pixels": min(counts),
        }
        for camera, counts in count_by_camera.items()
    }
    audit["replay_max_abs"] = {
        "rgb_8bit": rgb_max, "depth_m": depth_max, "robot_state": state_max, "clip_camera_pose": pose_max,
    }
    return Clip(
        expected_id, frames, rgb, depth, intrinsic, base_from_camera, np.array(centers),
        np.array(masks), audit, Path(path),
    )


def mask_box(mask, padding=0):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("Cannot box an empty mask")
    h, w = mask.shape
    return np.array([
        max(0, x.min() - padding), max(0, y.min() - padding),
        min(w - 1, x.max() + padding), min(h - 1, y.max() + padding),
    ], dtype=np.int32)


def controlled_occlusion(clip):
    """Insert a stationary fronto-parallel plane covering the full cube path in the gap."""
    gap = slice(PRE_FRAMES, PRE_FRAMES + GAP_FRAMES)
    x0, y0, x1, y1 = mask_box(clip.masks[gap].any(axis=0), padding=4)
    region = (gap, slice(y0, y1 + 1), slice(x0, x1 + 1))
    rgb, depth, masks = clip.rgb.copy(), clip.depth.copy(), clip.masks.copy()
    valid_depth = depth[region]
    valid_depth = valid_depth[np.isfinite(valid_depth) & (valid_depth > 0)]
    plane_depth = float(valid_depth.min() - 0.04)
    if plane_depth <= 0:
        raise ValueError("No positive depth for the foreground plane")
    rgb[region] = [71, 82, 91]
    depth[region] = plane_depth
    masks[region] = False
    if masks[gap].any():
        raise ValueError("The controlled occluder did not fully hide the cube")
    return rgb, depth, masks, {"box_xyxy": [int(v) for v in (x0, y0, x1, y1)], "depth_m": plane_depth}


def cube_center(mask, depth, intrinsic, base_from_camera):
    """Estimate the center from the median visible surface and known cube scale."""
    masked_depth = np.where(mask, depth, 0)
    points = deproject(np.zeros((*depth.shape, 3), dtype=np.uint8), masked_depth,
                       intrinsic, base_from_camera)[:, :3]
    if len(points) < MIN_MASK_PIXELS:
        return None
    surface = np.median(points, axis=0)
    view_ray = surface - base_from_camera[:3, 3]
    return surface + CUBE_HALF_SIDE_M * view_ray / np.linalg.norm(view_ray)
