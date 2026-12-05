"Local RGB-D and robot observation features for the world model."

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np


CAMERAS = ("agentview", "robot0_eye_in_hand")
FEATURE_VERSION = 2
TRAIN_SCENES = range(1000, 1250)
TUNE_SCENES = range(100000, 100008)
TEST_SCENES = range(100008, 100024)


def episode_records(dataset_root):
    """Split by scene, reserving part of the original validation partition for test."""
    manifest_path = dataset_root / "manifest.json"
    records = sorted(json.loads(manifest_path.read_text(encoding="utf-8")), key=lambda r: r["episode_id"])
    scenes = {split: set() for split in ("train", "tune", "test")}
    files = []
    for row in records:
        seed = int(row["scene_seed"])
        if row["split"] == "train" and seed in TRAIN_SCENES:
            split = "train"
        elif row["split"] == "validation" and seed in TUNE_SCENES:
            split = "tune"
        elif row["split"] == "validation" and seed in TEST_SCENES:
            split = "test"
        else:
            continue
        path = dataset_root / f"episode_{row['episode_id']:06d}.h5"
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append((path, row, split))
        scenes[split].add(seed)
    expected = {"train": set(TRAIN_SCENES), "tune": set(TUNE_SCENES), "test": set(TEST_SCENES)}
    if scenes != expected or len(files) != sum(map(len, expected.values())):
        raise ValueError("The manifest must contain one episode for each frozen train/tune/test scene")
    return files, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def color_depth_descriptor(rgb, depth, intrinsic, world_from_camera, object_id):
    """Return a world-space surface estimate, extent and pixel count."""
    # Color selects the instructed cube. The fixed workspace rejects background.
    rgb = rgb.astype(np.float32) / 255
    own = rgb[:, :, object_id]
    other = np.maximum(rgb[:, :, 1 - object_id], rgb[:, :, 2])
    v, u = np.nonzero(
        (own > 0.18) & (own > 1.5 * other + 0.02) & np.isfinite(depth) & (depth > 0) & (depth < 2)
    )
    z = depth[v, u]
    camera = np.stack(
        (
            (u - intrinsic[0, 2]) * z / intrinsic[0, 0],
            (v - intrinsic[1, 2]) * z / intrinsic[1, 1],
            z,
        ),
        axis=1,
    )
    world = camera @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
    keep = (
        (np.abs(world[:, 0]) < 0.30)
        & (np.abs(world[:, 1]) < 0.32)
        & (world[:, 2] > 0.795)
        & (world[:, 2] < 1.12)
    )
    world = world[keep]
    if len(world) < 8:
        return np.zeros(7, dtype=np.float32)
    low, middle, high = np.quantile(world, [0.05, 0.50, 0.95], axis=0)
    # Correct the dominant top-face depth by the nominal cube half-height.
    estimate = np.array([(low[0] + high[0]) / 2, middle[1], high[2] - 0.021])
    return np.r_[estimate, high - low, np.log1p(len(world))].astype(np.float32)


def read_observations(path, record):
    """Use only the current frame and earlier estimates at each timestamp."""
    object_id = int(record["object_id"])
    if object_id not in (0, 1):
        raise ValueError(f"Unsupported cube ID {object_id} in {path}")
    with h5py.File(path) as episode:
        metadata = json.loads(episode.attrs["metadata"])
        for field in ("episode_id", "scene_seed", "object_id", "frames"):
            if metadata[field] != record[field]:
                raise ValueError(f"Episodes and manifest disagree about {field} in {path}")
        state = episode["state"][:]
        actions = episode["action"][:]
        world_from_base = episode["world_from_base"][:]
        views = []
        for camera in CAMERAS:
            group = episode[camera]
            rgb, depth = group["rgb"][:], group["depth_m"][:]
            intrinsic = group["intrinsic"][:]
            world_from_camera = world_from_base @ group["base_from_camera"][:]
            views.append(
                np.stack(
                    [
                        color_depth_descriptor(*frame, object_id)
                        for frame in zip(rgb, depth, intrinsic, world_from_camera, strict=True)
                    ]
                )
            )
    estimate = np.empty((len(state), 3), dtype=np.float32)
    # The tabletop origin is an explicit fallback for a missing first detection.
    last = np.array([0, 0, 0.83], dtype=np.float32)
    for i, (fixed, wrist) in enumerate(zip(*views, strict=True)):
        if fixed[-1] and wrist[-1]:
            close = np.linalg.norm(fixed[:3] - wrist[:3]) < 0.08
            last = (fixed[:3] + 2 * wrist[:3]) / 3 if close else fixed[:3]
        elif fixed[-1]:
            last = fixed[:3]
        elif wrist[-1]:
            last = wrist[:3]
        estimate[i] = last
    eef = state[:, 14:17]
    features = np.concatenate((estimate, *views, eef, eef - estimate, state[:, 21:23]), axis=1)
    return features, actions


def load_observations(files, manifest_hash, cache_dir, workers, rebuild=False):
    """Validate cached visual features against the actual episode files."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def cached(row):
        path, record, _ = row
        stat = path.stat()
        identity = f"{FEATURE_VERSION}:{manifest_hash}:{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
        destination = cache_dir / f"{path.stem}.npz"
        if destination.exists() and not rebuild:
            with np.load(destination, allow_pickle=False) as data:
                if data["identity"].item() == identity:
                    return path.stem, (data["features"], data["actions"])
        features, actions = read_observations(path, record)
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, identity=identity, features=features, actions=actions)
        temporary.replace(destination)
        return path.stem, (features, actions)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(cached, files))
