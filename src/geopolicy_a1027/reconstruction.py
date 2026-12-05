"""Reconstruct static workspace geometry and evaluate novel-view metric depth."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np


WRIST = "robot0_eye_in_hand"
FIXED = "agentview"
TEST_SEEDS = tuple(range(100008, 100024))
WRIST_TEST_FRACTIONS = (0.20, 0.50, 0.80)
TRAIN_STRIDE = 4
TEST_TEMPORAL_GAP = 4
MIN_WRIST_BASELINE_M = 0.02
VOXEL_M = 0.006
TRUNCATION_M = 0.024
INLIER_M = 0.010


@dataclass
class View:
    camera: str
    index: int
    rgb: np.ndarray
    depth: np.ndarray
    intrinsic: np.ndarray
    world_from_camera: np.ndarray
    alignment: dict


def camera_rays(height, width, intrinsic):
    """Use the logged pixel convention and z=1 rays, so ray t equals camera z."""
    rows, cols = np.indices((height, width))
    return np.stack(
        [
            (cols - intrinsic[0, 2]) / intrinsic[0, 0],
            (rows - intrinsic[1, 2]) / intrinsic[1, 1],
            np.ones((height, width)),
        ],
        axis=-1,
    )


def wrist_split(poses):
    """Reserve trajectory positions using poses and time alone."""
    count = len(poses)
    heldout = sorted({round((count - 1) * fraction) for fraction in WRIST_TEST_FRACTIONS})
    candidates = sorted(set(range(0, count, TRAIN_STRIDE)) | {count - 1})
    centres = poses[:, :3, 3].astype(np.float64)
    distances = np.linalg.norm(centres[:, None] - centres[heldout], axis=-1)
    train = [
        i
        for i in candidates
        if min(abs(i - j) for j in heldout) > TEST_TEMPORAL_GAP
        and np.all(distances[i] >= MIN_WRIST_BASELINE_M)
    ]
    if not train or len(heldout) != len(WRIST_TEST_FRACTIONS):
        raise ValueError(f"Trajectory with {count} poses cannot supply the reserved-view split")
    return train, heldout, distances[np.ix_(train, range(len(heldout)))].min(axis=0)


def load_views(path, expected_seed):
    """Replay actions for a simulator segmentation mask; use recorded RGB-D and poses."""
    from geopolicy.environment import SelectPlace
    from geopolicy.sensors import camera_packet
    from mujoco import mjtObj

    with h5py.File(path, "r") as episode:
        metadata = json.loads(episode.attrs["metadata"])
        if metadata["scene_seed"] != expected_seed or metadata["split"] != "validation":
            raise ValueError(f"Unexpected source episode metadata in {path}")
        train, heldout, deltas = wrist_split(episode[WRIST]["base_from_camera"][:])
        fixed_index = heldout[1]
        actions = episode["action"][:]
        labels = {index: [WRIST] for index in train + heldout}
        labels[fixed_index].append(FIXED)
        views = {}
        env = SelectPlace(cameras=True, resolution=metadata["resolution"])
        try:
            obs = env.reset_scene(expected_seed, metadata["object_id"], metadata["goal_id"])
            names = [env.sim.model.geom_id2name(i) or "" for i in range(env.sim.model.ngeom)]
            static_ids = [
                i
                for i, name in enumerate(names)
                if name in {"table_visual", "distractor_geom"}
                or name.startswith(("goal_floor_", "goal_wall_"))
            ]
            if len(static_ids) != 12:
                raise ValueError(f"Unexpected static workspace geometry: {static_ids}")

            for index in range(max(labels) + 1):
                if index in labels:
                    replay = camera_packet(env, obs, camera_names=labels[index])
                    for camera in labels[index]:
                        record = episode[camera]
                        depth = record["depth_m"][index]
                        rgb = record["rgb"][index]
                        height, width = depth.shape
                        pose_error = float(np.max(np.abs(
                            record["base_from_camera"][index] - replay[camera]["base_from_camera"]
                        )))
                        intrinsic_error = float(np.max(np.abs(
                            record["intrinsic"][index] - replay[camera]["intrinsic"]
                        )))
                        relative_depth_error = np.abs(depth - replay[camera]["depth_m"])
                        aligned = relative_depth_error <= 0.001
                        if pose_error > 0.0001 or intrinsic_error > 0.0001 or aligned.mean() < 0.99:
                            raise ValueError(f"Replay diverged in {path.name} {camera}[{index}]")
                        segmentation = env.sim.render(
                            camera_name=camera, width=width, height=height, segmentation=True
                        )[::-1]
                        static = (segmentation[..., 0] == mjtObj.mjOBJ_GEOM) & np.isin(
                            segmentation[..., 1], static_ids
                        )
                        valid = static & aligned & np.isfinite(depth) & (depth > 0) & (depth < 5)
                        alignment = {
                            "max_pose_matrix_delta": pose_error,
                            "max_intrinsic_matrix_delta": intrinsic_error,
                            "depth_pixels_within_1mm_fraction": float(aligned.mean()),
                            "max_depth_delta_m": float(relative_depth_error.max()),
                            "identical_rgb_pixel_fraction": float(
                                (rgb == replay[camera]["rgb"]).all(axis=-1).mean()
                            ),
                        }
                        views[camera, index] = View(
                            camera, index, rgb, np.where(valid, depth, 0).astype(np.float32),
                            record["intrinsic"][index].astype(np.float64),
                            episode["world_from_base"][index].astype(np.float64)
                            @ record["base_from_camera"][index].astype(np.float64),
                            alignment,
                        )
                if index < max(labels):
                    obs, *_ = env.step(actions[index])
        finally:
            env.close()

    training = [views[WRIST, index] for index in train]
    evaluation = [views[FIXED, fixed_index], *(views[WRIST, index] for index in heldout)]
    return training, evaluation, dict(zip(heldout, map(float, deltas), strict=True))


def fuse(training, o3d):
    """Fuse the same masked RGB-D rays as a TSDF volume and an unfiltered raw cloud."""
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=VOXEL_M,
        sdf_trunc=TRUNCATION_M,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        depth_sampling_stride=1,
    )
    clouds, colors = [], []
    for view in training:
        if not np.any(view.depth):
            continue
        height, width = view.depth.shape
        matrix = view.intrinsic
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width, height, matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
        )
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(view.rgb), o3d.geometry.Image(view.depth),
            depth_scale=1.0, depth_trunc=5.0, convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, np.linalg.inv(view.world_from_camera))
        valid = view.depth > 0
        xyz = camera_rays(height, width, matrix)[valid] * view.depth[valid, None]
        pose = view.world_from_camera
        clouds.append(xyz @ pose[:3, :3].T + pose[:3, 3])
        colors.append(view.rgb[valid] / 255.0)

    mesh = volume.extract_triangle_mesh()
    if not len(mesh.triangles):
        raise ValueError("TSDF fusion produced no triangles")
    mesh.compute_vertex_normals()
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(clouds)))
    cloud.colors = o3d.utility.Vector3dVector(np.concatenate(colors))
    return mesh, cloud


def mesh_depth(scene, view, o3d):
    size = view.depth.shape
    pose = view.world_from_camera
    directions = camera_rays(*size, view.intrinsic) @ pose[:3, :3].T
    origins = np.broadcast_to(pose[:3, 3], directions.shape)
    rays = o3d.core.Tensor(np.concatenate((origins, directions), axis=-1), o3d.core.Dtype.Float32)
    return scene.cast_rays(rays, nthreads=2)["t_hit"].numpy()


def cloud_depth(points, view, radius=0):
    """Project raw points using a nearest-depth z-buffer and optional pixel splats."""
    inverse = np.linalg.inv(view.world_from_camera)
    camera = points @ inverse[:3, :3].T + inverse[:3, 3]
    front = camera[camera[:, 2] > 0]
    depth = front[:, 2]
    k = view.intrinsic
    uv = np.floor(front[:, :2] / depth[:, None] * np.diag(k)[:2] + k[:2, 2] + 0.5)
    col, row = uv.astype(np.int64).T
    height, width = view.depth.shape
    zbuffer = np.full(height * width, np.inf, dtype=np.float64)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            xs, ys = col + dc, row + dr
            hit = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            np.minimum.at(zbuffer, ys[hit] * width + xs[hit], depth[hit])
    return zbuffer.reshape(height, width)


def error_stats(predicted, truth, support):
    error = predicted[support] - truth[support]
    return np.array([len(error), np.abs(error).sum(), np.square(error).sum(),
                     (np.abs(error) <= INLIER_M).sum()], dtype=np.float64)


def evaluate_view(truth, tsdf, raw, splat):
    valid = truth > 0
    if not np.any(valid):
        raise ValueError("No valid static pixels in a held-out view")
    predictions = {"tsdf": tsdf, "raw": raw, "raw_splat_r1": splat}
    supports = {name: valid & np.isfinite(prediction) & (prediction > 0)
                for name, prediction in predictions.items()}
    stats = {name: error_stats(prediction, truth, supports[name])
             for name, prediction in predictions.items()}
    for baseline in ("raw", "raw_splat_r1"):
        intersection = supports["tsdf"] & supports[baseline]
        stats[f"tsdf_on_{baseline}_common"] = error_stats(tsdf, truth, intersection)
        stats[f"{baseline}_on_common"] = error_stats(predictions[baseline], truth, intersection)
    return int(valid.sum()), stats


def summarize(static_pixels, totals):
    result = {"static_pixels": static_pixels}
    for name, values in totals.items():
        count, absolute, squared, inliers = values
        result[name] = {
            "covered_pixels": int(count),
            "coverage": count / static_pixels,
            "mae_m": absolute / count if count else None,
            "rmse_m": np.sqrt(squared / count) if count else None,
            "within_10mm_fraction_of_static_pixels": inliers / static_pixels,
        }
    return result


def save_diagnostic(path, diagnostics):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axs = plt.subplots(2, 6, figsize=(13, 4.8), layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="#272727")
    error_cmap = plt.get_cmap("magma").with_extremes(bad="#272727")
    titles = ("Image RGB", "Profondeur mesurée", "Maillage TSDF", "Nuage brut", "Erreur TSDF", "Erreur du nuage")
    for column, title in enumerate(titles):
        axs[0, column].set_title(title, fontsize=11)
    for row, (view, tsdf, raw) in enumerate(diagnostics):
        truth = np.where(view.depth > 0, view.depth, np.nan)
        low, high = np.nanpercentile(truth, [2, 98])
        axs[row, 0].imshow(view.rgb)
        axs[row, 0].set_ylabel(f"{'Fixe' if view.camera == FIXED else 'Poignet'} · vue {view.index}")
        for column, depth in enumerate((truth, tsdf, raw), start=1):
            axs[row, column].imshow(np.where(np.isfinite(truth), depth, np.nan),
                                    cmap=cmap, vmin=low, vmax=high)
        for column, depth in enumerate((tsdf, raw), start=4):
            error = np.abs(depth - truth) * 1000
            image = axs[row, column].imshow(error, cmap=error_cmap, vmin=0, vmax=30)
        for ax in axs[row]:
            ax.set(xticks=[], yticks=[])
    figure.colorbar(image, ax=axs[:, 4:], shrink=0.8, label="Erreur absolue (mm)")
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run_episode(path, seed, output, o3d):
    training, evaluation, deltas = load_views(path, seed)
    mesh, cloud = fuse(training, o3d)
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    prefix = f"scene_{seed}"
    if not o3d.io.write_triangle_mesh(str(output / f"{prefix}_tsdf.ply"), mesh):
        raise RuntimeError(f"Could not save mesh for {seed}")
    if not o3d.io.write_point_cloud(str(output / f"{prefix}_raw.ply"), cloud):
        raise RuntimeError(f"Could not save raw point cloud for {seed}")

    rows, diagnostics, raw_totals = [], [], []
    for view in evaluation:
        tsdf = mesh_depth(scene, view, o3d)
        raw = cloud_depth(np.asarray(cloud.points), view)
        splat = cloud_depth(np.asarray(cloud.points), view, radius=1)
        count, totals = evaluate_view(view.depth, tsdf, raw, splat)
        rows.append({
            "camera": view.camera, "frame": view.index,
            "nearest_fusion_view_translation_m": deltas.get(view.index) if view.camera == WRIST else None,
            "metrics": summarize(count, totals),
        })
        raw_totals.append((view.camera, count, totals))
        if view.camera == FIXED or view.index == evaluation[-1].index:
            diagnostics.append((view, tsdf, raw))
    save_diagnostic(output / f"{prefix}_depth.png", diagnostics)

    alignments = [view.alignment for view in training + evaluation]
    report = {
        "scene_seed": seed,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fusion_wrist_frames": [view.index for view in training],
        "mesh_vertices": len(mesh.vertices), "mesh_triangles": len(mesh.triangles),
        "raw_points": len(cloud.points), "heldout_views": rows,
        "replay_alignment": {
            key: (min if "fraction" in key else max)(item[key] for item in alignments)
            for key in alignments[0]
        },
    }
    return report, raw_totals


def run(dataset, seeds, output):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import open3d as o3d

    output.mkdir(parents=True, exist_ok=True)
    records, rows = [], []
    for seed in seeds:
        record, totals = run_episode(dataset / f"episode_{seed:06d}.h5", seed, output, o3d)
        records.append(record)
        rows.extend(totals)
        print(f"Scene {seed}: {record['mesh_triangles']} triangles, {len(totals)} held-out views", flush=True)

    aggregate = {}
    for group in (FIXED, WRIST, "all"):
        selected = [(count, totals) for camera, count, totals in rows if group in ("all", camera)]
        aggregate[group] = summarize(
            sum(count for count, _ in selected),
            {name: np.sum([totals[name] for _, totals in selected], axis=0)
             for name in selected[0][1]},
        )

    report = {
        "open3d_version": o3d.__version__, "seeds": list(seeds),
        "protocol": {
            "tsdf_voxel_m": VOXEL_M, "tsdf_truncation_m": TRUNCATION_M,
            "train_stride": TRAIN_STRIDE, "test_temporal_exclusion_frames": TEST_TEMPORAL_GAP,
            "min_wrist_baseline_m": MIN_WRIST_BASELINE_M, "wrist_test_fractions": WRIST_TEST_FRACTIONS,
            "raw_sensitivity_radius_pixels": 1,
            "static_surfaces": ["table", "both receptacles", "distractor"],
        },
        "aggregate": aggregate, "scenes": records,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/a1027/reconstruction"))
    parser.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    run(args.dataset, args.seeds, args.output)


if __name__ == "__main__":
    main()
