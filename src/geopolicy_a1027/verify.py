"""Verify the frozen local RGB-D corpus and audit the three generated experiments."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np
from PIL import Image


DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "configs" / "dataset_manifest.json"
SHA256 = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(literal):
    value = float(literal)
    require(math.isfinite(value), f"Nonfinite JSON number: {literal}")
    return value


def decode(contents):
    return json.loads(contents, parse_float=finite_number, parse_constant=finite_number)


def load_json(path):
    return decode(path.read_text(encoding="utf-8"))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def agree(actual, expected, label):
    """Check recomputed reports while allowing small differences in CPU arithmetic."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"Expected an object at {label}")
        missing, extra = expected.keys() - actual.keys(), actual.keys() - expected.keys()
        require(not (missing or extra), f"Keys differ at {label}: missing {sorted(missing)}, extra {sorted(extra)}")
        for key, value in expected.items():
            agree(actual[key], value, f"{label}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Length differs at {label}")
        for index, value in enumerate(expected):
            agree(actual[index], value, f"{label}[{index}]")
    elif isinstance(expected, (float, np.floating)):
        require(isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=2e-5, abs_tol=2e-5),
                f"Numerical mismatch at {label}: {actual} vs {expected}")
    else:
        require(actual == expected, f"Value differs at {label}: {actual} vs {expected}")


def verify_dataset(dataset, manifest):
    frozen = load_json(manifest)["episodes"]
    records = {row["episode_id"]: row for row in frozen}
    require(bool(records) and len(records) == len(frozen), "Invalid episode IDs in the frozen manifest")
    local = [row for row in load_json(dataset / "manifest.json") if row["episode_id"] in records]
    require(len(local) == len(frozen) and {row["episode_id"] for row in local} == records.keys(),
            "Local manifest must list each frozen episode exactly once")
    fields = ("scene_seed", "split", "frames", "resolution", "object_id", "goal_id", "control_hz", "success")
    for row in local:
        reference = records[row["episode_id"]]
        require(all(row[key] == reference[key] for key in fields),
                f"Local manifest metadata disagrees with frozen episode {row['episode_id']}")

    def check(row):
        filename = f"episode_{row['episode_id']:06d}.h5"
        path = dataset / filename
        require(Path(row["path"]).name == filename and path.stat().st_size == row["bytes"],
                f"Frozen file size or path differs: {path}")
        require(file_hash(path) == row["sha256"], f"Frozen SHA-256 differs: {path}")
        return row["bytes"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        size = sum(pool.map(check, frozen))
    return records, {"episodes": len(frozen), "bytes_hashed": size, "frozen_manifest_sha256": file_hash(manifest)}


def verify_image(path, expected_frames=1):
    with Image.open(path) as image:
        require(image.n_frames == expected_frames and min(image.size) > 0, f"Invalid demo image or frame count: {path}")
        for index in range(image.n_frames):
            image.seek(index)
            image.load()


def verify_ply(path, vertices, triangles=0):
    xyz = [(axis, "<f8") for axis in ("x", "y", "z")]
    normals = [(axis, "<f8") for axis in ("nx", "ny", "nz")] if triangles else []
    rgb = [(color, "u1") for color in ("red", "green", "blue")]
    vertex_type = np.dtype(xyz + normals + rgb)
    face_type = np.dtype([("length", "u1"), ("indices", "<u4", (3,))])
    fields = [
        f"property {'double' if dtype == '<f8' else 'uchar'} {name}"
        for name, dtype in xyz + normals + rgb
    ]
    if triangles:
        fields.extend([f"element face {triangles}", "property list uchar uint vertex_indices"])
    with path.open("rb") as stream:
        lines = [stream.readline(256).decode("ascii").strip() for _ in range(5 + len(fields))]
        require(lines[:2] == ["ply", "format binary_little_endian 1.0"] and lines[2].startswith("comment ")
                and lines[3:] == [f"element vertex {vertices}", *fields, "end_header"],
                f"PLY header is inconsistent with metrics: {path}")
        payload = stream.read()
    end = vertices * vertex_type.itemsize
    require(vertices > 0 and len(payload) == end + triangles * face_type.itemsize, f"Invalid PLY payload: {path}")
    values = np.frombuffer(payload, dtype=vertex_type, count=vertices)
    require(all(np.isfinite(values[name]).all() for name, _ in xyz + normals), f"Nonfinite PLY geometry: {path}")
    faces = np.frombuffer(payload, dtype=face_type, offset=end)
    require(np.all(faces["length"] == 3) and np.all(faces["indices"] < vertices), f"Invalid triangle indices: {path}")


def verify_reconstruction(dataset, output, records):
    from .reconstruction import (FIXED, MIN_WRIST_BASELINE_M, TEST_SEEDS, TEST_TEMPORAL_GAP, TRAIN_STRIDE,
                                 TRUNCATION_M, VOXEL_M, WRIST, WRIST_TEST_FRACTIONS, summarize, wrist_split)

    report = load_json(output / "metrics.json")
    agree(report["seeds"], list(TEST_SEEDS), "reconstruction.seeds")
    agree([scene["scene_seed"] for scene in report["scenes"]], list(TEST_SEEDS), "reconstruction.scenes")
    agree(report["protocol"], {
        "tsdf_voxel_m": VOXEL_M, "tsdf_truncation_m": TRUNCATION_M, "train_stride": TRAIN_STRIDE,
        "test_temporal_exclusion_frames": TEST_TEMPORAL_GAP, "min_wrist_baseline_m": MIN_WRIST_BASELINE_M,
        "wrist_test_fractions": list(WRIST_TEST_FRACTIONS), "raw_sensitivity_radius_pixels": 1,
        "static_surfaces": ["table", "both receptacles", "distractor"],
    }, "reconstruction.protocol")
    rows = []
    for scene in report["scenes"]:
        seed = scene["scene_seed"]
        prefix = f"scene_{seed}"
        agree(scene["source_sha256"], records[seed]["sha256"], prefix)
        with h5py.File(dataset / f"episode_{seed:06d}.h5", "r") as episode:
            train, test, deltas = wrist_split(episode[WRIST]["base_from_camera"][:])
        agree(scene["fusion_wrist_frames"], train, f"{prefix}.fusion_wrist_frames")
        views = scene["heldout_views"]
        require([(v["camera"], v["frame"]) for v in views] == [(FIXED, test[1]), *((WRIST, i) for i in test)],
                f"Held-out camera or frame differs for {prefix}")
        alignment = scene["replay_alignment"]
        require(0 <= alignment["max_pose_matrix_delta"] <= 0.0001
                and 0 <= alignment["max_intrinsic_matrix_delta"] <= 0.0001
                and 0.99 <= alignment["depth_pixels_within_1mm_fraction"] <= 1,
                f"Replay alignment threshold missed for {prefix}")
        for view in views:
            camera, frame, metrics = view["camera"], view["frame"], view["metrics"]
            delta = float(deltas[test.index(frame)]) if camera == WRIST else None
            agree(view["nearest_fusion_view_translation_m"], delta, f"{prefix}.{camera}.{frame}.baseline")
            static = metrics["static_pixels"]
            require(0 < static <= records[seed]["resolution"] ** 2, f"Bad static pixel count for {prefix}")
            totals = {}
            keys = ("tsdf", "raw", "raw_splat_r1", "tsdf_on_raw_common", "raw_on_common",
                    "tsdf_on_raw_splat_r1_common", "raw_splat_r1_on_common")
            for name in keys:
                values = metrics[name]
                count, mae, rmse = (values[key] for key in ("covered_pixels", "mae_m", "rmse_m"))
                share = values["within_10mm_fraction_of_static_pixels"]
                agree(values["coverage"], count / static, f"{prefix}.{camera}.{frame}.{name}.coverage")
                require(0 <= count <= static and 0 <= share <= count / static
                        and ((count == 0 and mae is None and rmse is None) or (count > 0 and 0 <= mae <= rmse + 1e-12)),
                        f"Invalid error statistics for {prefix}.{camera}.{frame}.{name}")
                totals[name] = np.array([count, (mae or 0) * count, (rmse or 0) ** 2 * count, share * static])
            for baseline in ("raw", "raw_splat_r1"):
                common = totals[f"tsdf_on_{baseline}_common"][0]
                require(common == totals[f"{baseline}_on_common"][0]
                        and common <= min(totals["tsdf"][0], totals[baseline][0]),
                        f"Unpaired common support for {prefix}.{camera}.{frame}.{baseline}")
            rows.append((camera, static, totals))
        require(scene["mesh_triangles"] > 0, f"Empty reconstruction for {prefix}")
        verify_ply(output / f"{prefix}_tsdf.ply", scene["mesh_vertices"], scene["mesh_triangles"])
        verify_ply(output / f"{prefix}_raw.ply", scene["raw_points"])
        verify_image(output / f"{prefix}_depth.png")
    for key in (FIXED, WRIST, "all"):
        group = [(pixels, totals) for camera, pixels, totals in rows if key in ("all", camera)]
        combined = {name: np.sum([row[name] for _, row in group], axis=0) for name in group[0][1]}
        agree(report["aggregate"][key], summarize(sum(pixels for pixels, _ in group), combined),
              f"reconstruction.aggregate.{key}")
    return {"scenes": len(TEST_SEEDS), "heldout_views": len(rows), "ply_files": 2 * len(TEST_SEEDS)}


def verify_video(dataset, output, records):
    from .video import DEFAULT_EPISODES, DEMO_EPISODE, SAM_CHECKPOINT_SHA256, SAM_REVISION, aggregate, score_masks
    from .video_protocol import CAMERA, GAP_FRAMES, PRE_FRAMES, Clip, clip_indices, controlled_occlusion

    report = load_json(output / "summary.json")
    agree([row["episode_id"] for row in report["episodes"]], list(DEFAULT_EPISODES), "video.episodes")
    agree(report["camera"], CAMERA, "video.camera")
    agree(report["control_hz"], 20, "video.control_hz")
    agree(report["gap_frames"], GAP_FRAMES, "video.gap_frames")
    agree(report["demo_episode"], DEMO_EPISODE, "video.demo_episode")
    agree(report["model"]["source_commit"], SAM_REVISION, "video.SAM_revision")
    agree(report["model"]["checkpoint_sha256"], SAM_CHECKPOINT_SHA256, "video.SAM_checkpoint")
    sam_directory = output.parent / "sam2"
    checkpoint = sam_directory / "sam2.1_hiera_tiny.pt"
    checkout = sam_directory / "source"
    if checkpoint.is_file():
        agree(file_hash(checkpoint), SAM_CHECKPOINT_SHA256, "video.local_SAM_checkpoint")
    if (checkout / ".git").exists():
        commit = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        agree(commit, SAM_REVISION, "video.local_SAM_checkout")
    gap = slice(PRE_FRAMES, PRE_FRAMES + GAP_FRAMES)
    actual_rows = [decode(line) for line in (output / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    expected_rows = []
    for row in report["episodes"]:
        seed = row["episode_id"]
        path = dataset / f"episode_{seed:06d}.h5"
        agree(row["source_file"], path.name, f"video.{seed}.source_file")
        agree(row["source_sha256"], records[seed]["sha256"], f"video.{seed}.source_sha256")
        audit = row["natural_occlusion_audit"]
        for camera in (CAMERA, "robot0_eye_in_hand"):
            key = f"video.{seed}.{camera}"
            natural = audit[camera]
            agree(natural["frames"], records[seed]["frames"], f"{key}.frames")
            require(0 <= natural["fully_hidden_frames"] <= natural["frames"]
                    and 0 <= natural["min_visible_pixels"] <= records[seed]["resolution"] ** 2
                    and (natural["min_visible_pixels"] == 0) == (natural["fully_hidden_frames"] > 0),
                    f"Invalid natural occlusion audit for {key}")
        for field, tolerance in (("rgb_8bit", 2), ("depth_m", 1e-4), ("robot_state", 1e-5), ("clip_camera_pose", 1e-5)):
            require(0 <= audit["replay_max_abs"][field] <= tolerance, f"Video replay mismatch for {seed}: {field}")
        with h5py.File(path, "r") as episode, np.load(output / f"masks_{seed}.npz", allow_pickle=False) as masks:
            frames = clip_indices(episode["action"][:])
            group = episode[CAMERA]
            truth = masks["truth_clean"]
            centers = masks["true_centers_base_m"]
            shape = (len(frames), records[seed]["resolution"], records[seed]["resolution"])
            require(truth.shape == shape and truth.dtype == np.bool_ and centers.shape == (len(frames), 3)
                    and np.isfinite(centers).all() and np.array_equal(frames, masks["frames"]),
                    f"Invalid video labels or crop for {seed}")
            agree(row["clip_start_frame"], int(frames[0]), f"video.{seed}.clip_start")
            agree(row["occlusion_start_frame"], int(frames[gap.start]), f"video.{seed}.occlusion_start")
            agree(row["recovery_start_frame"], int(frames[gap.stop]), f"video.{seed}.recovery_start")
            displacement = float(1e3 * np.linalg.norm(centers[gap.stop] - centers[gap.start - 1]))
            agree(row["cube_displacement_across_gap_mm"], displacement, f"video.{seed}.displacement")
            clip = Clip(seed, frames, group["rgb"][frames], group["depth_m"][frames], group["intrinsic"][frames],
                        group["base_from_camera"][frames], centers, truth, audit, path)
            _, occluded_depth, occluded_truth, plane = controlled_occlusion(clip)
            agree(row["synthetic_plane"], plane, f"video.{seed}.occluding_plane")
            require(np.array_equal(occluded_truth, masks["truth_controlled_occlusion"])
                    and not occluded_truth[gap].any() and occluded_truth[gap.stop].any(),
                    f"Controlled occlusion or reappearance is invalid for {seed}")
            for phase, depth, reference in (("clean", clip.depth, truth),
                                             ("controlled_occlusion", occluded_depth, occluded_truth)):
                for method in ("video", "framewise"):
                    predictions = masks[f"{method}_{phase}"]
                    require(predictions.shape == shape and predictions.dtype == np.bool_,
                            f"Invalid prediction masks for {seed}, {phase}, {method}")
                    expected_rows.extend(score_masks(clip, predictions, depth, reference, phase, method))
            clean = masks["framewise_clean"]
            hidden = masks["framewise_controlled_occlusion"]
            require(np.array_equal(clean[:gap.start], hidden[:gap.start])
                    and np.array_equal(clean[gap.stop:], hidden[gap.stop:]),
                    f"Framewise control differs across identical inputs for {seed}")
    agree(actual_rows, expected_rows, "video.frames")
    aggregate_rows = aggregate(expected_rows)
    agree({key: report[key] for key in aggregate_rows}, aggregate_rows, "video.aggregate")
    verify_image(output / "tracking.gif", len(frames))
    verify_image(output / "tracking.png")
    return {"scenes": len(DEFAULT_EPISODES), "scored_frame_rows": len(expected_rows), "demo_frames": len(frames),
            "local_sam_checkpoint_verified": checkpoint.is_file(), "local_sam_checkout_verified": (checkout / ".git").exists()}


def verify_world(dataset, output, reference, records):
    import torch

    from .world import (HISTORY, HORIZON, SEEDS, Forecast, concatenate_windows, factual_windows, forecast,
                        prepare_branches)
    from .world_features import TEST_SCENES, episode_records, read_observations
    from .world_reporting import counterfactual_report, forecast_report

    torch.set_num_threads(3)
    report = load_json(output / "metrics.json")
    protocol = report["protocol"]
    files, manifest_hash = episode_records(dataset)
    agree(protocol["training_seeds"], list(SEEDS), "world.training_seeds")
    agree(protocol["dataset_manifest_sha256"], manifest_hash, "world.local_manifest")
    agree(protocol["replay_labels_sha256"], file_hash(reference / "positions.npz"), "world.labels_sha256")
    agree(protocol["branches_sha256"], file_hash(reference / "branches.json"), "world.branches_sha256")
    agree(protocol["history_frames"], HISTORY, "world.history")
    agree(protocol["forecast_steps"], HORIZON, "world.horizon")
    agree(protocol["factual_stride_frames"], 2, "world.factual_stride")
    factual_scenes = [row for row in files if row[2] == "test"]
    audit = load_json(reference / "replay_audit.json")
    audit_by_id = {row["episode_id"]: row for row in audit["episodes"]}
    require(audit["robot_state_exact_per_frame"] and audit["success_exact_per_episode"]
            and len(audit_by_id) == len(audit["episodes"]) == audit["scene_count"] == len(records)
            and audit_by_id.keys() == records.keys()
            and sum(row["frames"] for row in records.values()) == audit["frame_count"],
            "Factual replay audit has inconsistent coverage")
    for key, row in records.items():
        trace = audit_by_id[key]
        require(trace["frames"] == row["frames"] and trace["max_wrist_transform_element_difference"] <= 2e-6
                and trace["final_placement_distance_difference_m"] <= 2e-6, f"Factual replay alignment failed for {key}")

    for split in ("train", "tune", "test"):
        selected = [row for _, row, name in files if name == split]
        agree(protocol["splits"][split], {
            "scene_seeds": [row["scene_seed"] for row in selected],
            "windows": sum(len(range(HISTORY - 1, row["frames"] - HORIZON, 2)) for row in selected),
        }, f"world.{split}.split")
    with np.load(reference / "positions.npz", allow_pickle=False) as labels:
        require(set(labels.files) == {path.stem for path, _, _ in files}, "Unexpected episode in replay labels")
        for path, row, _ in files:
            require(labels[path.stem].shape == (row["frames"], 3) and np.isfinite(labels[path.stem]).all(),
                    f"Invalid factual positions for {path.name}")
        observations = {path.stem: read_observations(path, row) for path, row, _ in factual_scenes}
        factual = concatenate_windows([
            factual_windows(*observations[path.stem], labels[path.stem].astype(np.float32), row["scene_seed"], stride=2)
            for path, row, _ in factual_scenes
        ])
        branch_reference = load_json(reference / "branches.json")
        agree(branch_reference["requested_scenes"], list(TEST_SCENES), "world.branches.scenes")
        groups = Counter(group["episode_id"] for group in branch_reference["groups"])
        exclusions = [item["episode_id"] for item in branch_reference["exclusions"]]
        require(not set(groups).intersection(exclusions) and len(set(exclusions)) == len(exclusions)
                and set(groups).union(exclusions) == set(TEST_SCENES) and set(groups.values()) == {2},
                "Branch states and exclusions do not partition the frozen held-out scenes")
        for group in branch_reference["groups"]:
            require(SHA256.fullmatch(group["initial_integration_sha256"]), "Invalid integration-state SHA-256")
            require({row["name"] for row in group["branches"]} == {
                "recorded", "hold_motion", "plus_y", "minus_y", "open_gripper",
            }, "Missing action intervention in world branch")
        branches, details = prepare_branches(branch_reference, files, observations, labels)

    data = {"test": factual, "branches": branches}
    predictions = {split: {"persistence": np.repeat(rows.anchor[:, None, :], HORIZON, axis=1)}
                   for split, rows in data.items()}
    checkpoint_count = 0
    for name in ("action_conditioned", "no_action"):
        predicted = {key: [] for key in data}
        for seed in SEEDS:
            checkpoint = output / "models" / f"{name}_{seed}.pt"
            model = Forecast(factual.history.shape[-1], use_actions=name == "action_conditioned")
            weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
            require(all(torch.isfinite(tensor).all().item() for tensor in weights.values()), f"Nonfinite checkpoint: {checkpoint}")
            model.load_state_dict(weights, strict=True)
            log = report["training"][name][str(seed)]
            require(1 <= log["best_epoch"] <= log["epochs"] == len(log["tune_h8_mean_mm"]) <= protocol["max_epochs"]
                    and log["parameters"] == sum(p.numel() for p in model.parameters()), f"Invalid training record: {checkpoint}")
            for key, rows in data.items():
                estimate = forecast(model, rows)
                require(np.isfinite(estimate).all(), f"Nonfinite model predictions from {checkpoint}")
                mean = float(np.linalg.norm(estimate[:, -1] - rows.target[:, -1], axis=-1).mean() * 1000)
                agree(report["single_model_h8_mean_mm"][name][str(seed)][key], mean, f"world.{name}.{seed}.{key}")
                predicted[key].append(estimate)
            checkpoint_count += 1
        for key in data:
            predictions[key][name] = np.mean(predicted[key], axis=0)
    agree(report["factual"], forecast_report(factual, predictions["test"]), "world.factual")
    measures, rows = counterfactual_report(branches, predictions["branches"], details)
    measures["excluded_scenes"] = branch_reference["exclusions"]
    agree(report["counterfactual"], measures, "world.counterfactual")
    agree(load_json(output / "branch_predictions.json"), rows, "world.branch_predictions")
    verify_image(output / "world.png")
    return {"factual_test_windows": len(factual.history), "same_start_groups": len(details),
            "branch_trajectories": len(branches.history), "alternative_actions": len(branches.history) - len(details),
            "checkpoints_replayed": checkpoint_count}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Root containing reconstruction/, video/, world/ and world_reference/")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-only", action="store_true", help="Verify only the existing local RGB-D corpus")
    args = parser.parse_args(argv)
    records, dataset_audit = verify_dataset(args.dataset, args.manifest)
    audit = {"dataset": dataset_audit}
    if not args.dataset_only:
        audit["reconstruction"] = verify_reconstruction(args.dataset, args.output / "reconstruction", records)
        audit["video"] = verify_video(args.dataset, args.output / "video", records)
        audit["world"] = verify_world(args.dataset, args.output / "world", args.output / "world_reference", records)
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
