from dataclasses import replace
from pathlib import Path
import os
import shutil
import subprocess

import numpy as np
import pytest

from geopolicy_v5.retrieval import (
    DemoIndex, Demonstration, direct_color, relevant_rank, word_errors,
)
from geopolicy_v5.speech import fir_python, load_native_fir, noisy_pcm
from geopolicy_v5.trajectories import condition, train


ROOT = Path(__file__).resolve().parents[2]


def test_scene_geometry_disambiguates_side_and_demonstration():
    demos = [
        Demonstration(610001, 0, "Move the red cube on the left into the tray.",
                      [0.05, 0.1, 0.82], [0.0, -0.2, 0.82], [[0.0] * 3] * 8),
        Demonstration(610002, 1, "Move the green cube on the left into the tray.",
                      [0.05, 0.1, 0.82], [0.0, 0.2, 0.82], [[0.0] * 3] * 8),
    ]
    index = DemoIndex(demos)
    goal = [0.0, 0.2, 0.82]
    detections = [{"xyz": [0.05, -0.1, 0.82]}, {"xyz": [0.05, 0.1, 0.82]}]
    phrase = "Could you deposit the block from the left lane?"
    assert direct_color(phrase, detections) == 1
    assert relevant_rank(index.rank(phrase), 1, "same_side") == 2
    assert relevant_rank(index.rank(phrase, detections, goal), 1, "same_side") == 1
    assert index.rank(phrase, detections, goal, exclude=610002) == []
    assert index.rank("put the block in the tray", detections, goal) == []
    assert index.rank("transfer the jade cube", detections, goal)[0].color == 1
    assert DemoIndex([replace(demos[0], caption="")]).rank("move the cube") == []


def test_noise_and_reference_filter_are_deterministic():
    waveform = np.sin(np.linspace(0, 100, 1600))
    clean = noisy_pcm(waveform, None, 4)
    noisy = noisy_pcm(waveform, 5, 6)
    assert np.array_equal(noisy_pcm(waveform, 5, 6), noisy)
    assert not np.array_equal(clean, noisy)
    assert noisy.dtype == np.int16
    assert np.array_equal(fir_python(np.array([-16, 0, 16], dtype=np.int16)), [-10, 0, 10])
    assert word_errors("In the tray, I'd like that.", "the tray i'd like this") == (2, 6)
    assert word_errors("pick a cube", "") == (3, 3)


def test_native_fir_matches_python_for_short_random_and_extreme_inputs(tmp_path):
    library = os.environ.get("GEOPOLICY_V5_FIR_LIBRARY")
    if library is None:
        compiler = shutil.which("cc") if os.name != "nt" else None
        if compiler is None:
            pytest.skip("Set GEOPOLICY_V5_FIR_LIBRARY to the compiled native FIR")
        library = tmp_path / "libaudiofir.so"
        subprocess.run(
            [compiler, "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
             "-o", str(library), str(ROOT / "native/v5/audio/fir.c")],
            check=True,
        )
    native = load_native_fir(library)
    rng = np.random.default_rng(12)
    values = [
        np.array([], dtype=np.int16), np.array([-32768], dtype=np.int16),
        np.array([-32768, 32767], dtype=np.int16),
        np.array([32767, -32768, 0, 32767, -32768], dtype=np.int16),
        rng.integers(-32768, 32768, size=8193, dtype=np.int16),
    ]
    for signal in values:
        assert np.array_equal(native(signal), fir_python(signal))


@pytest.mark.parametrize("kind", ["bc", "diffusion"])
def test_waypoint_policy_predicts_bounded_sequence_with_seed(kind):
    inputs = [condition([0.04, 0.08, 0.82], [-0.1, -0.2, 0.82])]
    offsets = np.zeros((1, 8, 3))
    model, curve = train(kind, inputs, offsets, seed=3, updates=2, batch_size=2)
    first, replay = model.predict(inputs, 73), model.predict(inputs, 73)
    assert first.shape == replay.shape == (1, 8, 3)
    np.testing.assert_array_equal(first, replay)
    assert np.max(np.abs(first)) <= 0.03
    assert len(curve) == 2
