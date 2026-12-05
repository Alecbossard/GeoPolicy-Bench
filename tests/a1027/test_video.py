from pathlib import Path

import numpy as np

from geopolicy_a1027.video import RECOVERY_START, aggregate, color_reference, framewise_box
from geopolicy_a1027.video_protocol import Clip, PRE_FRAMES, controlled_occlusion


def test_occlusion_hides_whole_moving_cube_without_altering_reappearance():
    shape = (28, 16, 16)
    masks = np.zeros(shape, dtype=bool)
    masks[:14, 6:8, 3:5] = True
    masks[14:, 6:8, 8:10] = True
    original_depth = np.full(shape, 1.0, dtype=np.float32)
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    clip = Clip(0, np.arange(28), rgb, original_depth, np.zeros((28, 3, 3)),
                np.zeros((28, 4, 4)), np.zeros((28, 3)), masks, {}, Path("dummy.h5"))

    hidden_rgb, hidden_depth, hidden_masks, _ = controlled_occlusion(clip)

    assert not hidden_masks[PRE_FRAMES:RECOVERY_START].any()
    assert (hidden_depth[PRE_FRAMES:RECOVERY_START][masks[PRE_FRAMES:RECOVERY_START]] < 1).all()
    np.testing.assert_array_equal(hidden_masks[RECOVERY_START:], masks[RECOVERY_START:])
    np.testing.assert_array_equal(hidden_rgb[RECOVERY_START:], rgb[RECOVERY_START:])
    np.testing.assert_array_equal(hidden_depth[RECOVERY_START:], original_depth[RECOVERY_START:])


def test_framewise_prompt_finds_reappearing_color_after_displacement():
    rgb = np.full((16, 16, 3), 130, dtype=np.uint8)
    prompt = np.zeros((16, 16), dtype=bool)
    prompt[2:5, 2:5] = True
    rgb[prompt] = [220, 34, 24]
    reference = color_reference(rgb, prompt)
    another_rgb = np.full((16, 16, 3), 130, dtype=np.uint8)
    assert framewise_box(another_rgb, reference) is None
    another_rgb[9:12, 8:11] = [110, 17, 12]
    np.testing.assert_array_equal(framewise_box(another_rgb, reference), [6, 7, 12, 13])


def test_recovery_keeps_missed_centers_in_denominator():
    base = {"condition": "controlled_occlusion", "episode_id": 100008, "frame": 45,
            "clip_frame": RECOVERY_START, "iou": 0.9}
    rows = [
        {**base, "method": "video", "center_error_mm": None},
        {**base, "method": "framewise", "center_error_mm": 4.0},
    ]
    first = aggregate(rows)["recovery"]["controlled_occlusion"]["first_frame"]
    assert first["video"]["frames"] == first["framewise"]["frames"] == 1
    assert first["video"]["centers"] == first["common_center_frames"] == 0
    assert first["video"]["success_iou_0_5_and_center_50mm"] == 0
