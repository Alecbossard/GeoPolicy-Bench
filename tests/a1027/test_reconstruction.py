import numpy as np

from geopolicy_a1027.reconstruction import (
    MIN_WRIST_BASELINE_M,
    TEST_TEMPORAL_GAP,
    View,
    camera_rays,
    cloud_depth,
    evaluate_view,
    summarize,
    wrist_split,
)


def test_heldout_wrist_poses_are_disjoint_in_time_and_translation():
    poses = np.repeat(np.eye(4)[None], 60, axis=0)
    poses[:, 0, 3] = np.arange(len(poses)) * 0.008
    train, test, distances = wrist_split(poses)
    assert len(test) == 3
    assert min(abs(i - j) for i in train for j in test) > TEST_TEMPORAL_GAP
    assert (distances >= MIN_WRIST_BASELINE_M).all()


def test_raw_projection_hits_logged_pixel_and_respects_depth_order():
    intrinsic = np.array([[4, 0, 2], [0, 3, 1], [0, 0, 1]])
    pose = np.array([[0, -1, 0, 0.5], [1, 0, 0, 0.2], [0, 0, 1, 0.9], [0, 0, 0, 1]])
    view = View("fixture", 0, np.zeros((3, 5, 3)), np.zeros((3, 5)), intrinsic, pose, {})
    camera = np.array([camera_rays(3, 5, intrinsic)[0, 3] * z for z in [2, 1, -1]])
    points = camera @ pose[:3, :3].T + pose[:3, 3]
    depth = cloud_depth(points, view)
    assert np.isclose(depth[0, 3], 1.0)
    assert np.isfinite(depth).sum() == 1
    assert np.isfinite(cloud_depth(points, view, radius=1)).sum() == 6


def test_common_support_excludes_misses_and_nonstatic_pixels():
    count, stats = evaluate_view(
        np.array([[0, 1, 1, 1]]), np.array([[1, 1.003, np.inf, 1.02]]),
        np.array([[1, 1.006, 1.02, np.inf]]), np.array([[1, 1.008, 1.02, 1.03]]),
    )
    report = summarize(count, stats)
    assert report["static_pixels"] == 3
    assert report["tsdf"]["coverage"] == 2 / 3
    assert report["tsdf"]["within_10mm_fraction_of_static_pixels"] == 1 / 3
    for name, mae in (("tsdf_on_raw_common", 0.003), ("raw_on_common", 0.006)):
        assert report[name]["covered_pixels"] == 1
        assert np.isclose(report[name]["mae_m"], mae)
