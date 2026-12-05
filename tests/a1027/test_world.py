import numpy as np
import torch

from geopolicy_a1027.world import Forecast, HISTORY, HORIZON, factual_windows
from geopolicy_a1027.world_features import color_depth_descriptor


def test_factual_window_excludes_future_observations_and_aligns_next_state():
    time = np.arange(20, dtype=np.float32)[:, None]
    data = factual_windows(
        np.tile(time, (1, 5)), np.tile(time, (1, 7)), np.tile(time, (1, 3)), scene=1010, stride=2
    )
    np.testing.assert_array_equal(data.history[0, :, 0], np.arange(HISTORY))
    np.testing.assert_array_equal(data.plan[0, :, 0], np.arange(HISTORY - 1, HISTORY - 1 + HORIZON))
    np.testing.assert_array_equal(data.target[0, :, 0], np.arange(HISTORY, HISTORY + HORIZON))
    np.testing.assert_array_equal(data.initial[0], data.history[0, -1, :3])


def test_future_commands_are_causal_and_absent_from_the_control():
    torch.manual_seed(21)
    history = torch.randn(1, HISTORY, 10)
    first = torch.zeros(1, HORIZON, 7)
    second = first.clone()
    second[:, 4:, 1] = 0.6
    with torch.inference_mode():
        conditioned = Forecast(10, use_actions=True).eval()
        a = conditioned(history, first)
        b = conditioned(history, second)
        torch.testing.assert_close(a[:, :4], b[:, :4], rtol=0, atol=0)
        assert not torch.equal(a[:, 4:], b[:, 4:])
        control = Forecast(10, use_actions=False).eval()
        torch.testing.assert_close(control(history, first), control(history, second), rtol=0, atol=0)


def test_rgbd_descriptor_uses_the_world_camera_pose_and_preserves_depth_scale():
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    depth = np.full((4, 4), 0.35, dtype=np.float32)
    intrinsic = np.array([[100, 0, 1.5], [0, 100, 1.5], [0, 0, 1]], dtype=np.float32)
    world_from_camera = np.eye(4)
    world_from_camera[:3, 3] = [0.06, -0.07, 0.50]
    descriptor = color_depth_descriptor(rgb, depth, intrinsic, world_from_camera, object_id=0)
    np.testing.assert_allclose(descriptor[:3], [0.06, -0.07, 0.829], atol=1e-7)
    assert descriptor[-1] > 0
    assert not color_depth_descriptor(rgb, depth, intrinsic, world_from_camera, object_id=1).any()
