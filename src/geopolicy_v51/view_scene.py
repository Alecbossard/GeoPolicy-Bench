"""V5.1 scene generation and physical measurements for view acquisition."""

from dataclasses import dataclass, replace
from itertools import product
from time import perf_counter

import numpy as np

from geopolicy_v5.selector import fuse
from geopolicy_v5.task import Scene, scene

from .view_policy import Observation


DESIGN = tuple(product((False, True), (False, True), (0, 1), (0, 1)))
SMOKE_LANES = (0, 3, 5, 6, 9, 10, 12, 15)


@dataclass(frozen=True)
class Scenario:
    scene: Scene
    target_visible: bool
    distractor_visible: bool
    partial_support: bool
    wrist_probe: int
    wrist_usable: bool
    price: float
    delay_s: float


def scenario(scene_id, index, config):
    """Use a balanced visible design and an independent hidden wrist draw."""

    lane = SMOKE_LANES[index % len(SMOKE_LANES)] if config["scope"] == "smoke" else index % len(DESIGN)
    seen, other_seen, probe, fee_index = DESIGN[lane]
    rng = np.random.default_rng(np.random.SeedSequence([config["sensor_seed"], scene_id]))
    target = int(rng.integers(2))
    partial = bool(rng.integers(2))
    wrist_usable = bool(rng.random() < (0.75 if probe else 0.25))
    return Scenario(
        scene=replace(scene(scene_id), target=target, condition="nominal"),
        target_visible=seen, distractor_visible=other_seen, partial_support=partial,
        wrist_probe=probe, wrist_usable=wrist_usable,
        price=config["announced_price_units"][fee_index],
        delay_s=config["announced_delay_s"][fee_index],
    )


def fixed_detection(raw, design_case):
    """Apply synthetic support loss after RGB-D centroid extraction."""

    visibility = [design_case.distractor_visible] * 2
    visibility[design_case.scene.target] = design_case.target_visible
    result = []
    for detection, visible in zip(raw, visibility):
        support = detection["pixels"]
        if visible:
            if design_case.partial_support:
                support = max(1, support // 4) if support else 0
            result.append({"xyz": detection["xyz"], "pixels": support})
        else:
            result.append({"xyz": None, "pixels": 0})
    return result


def wrist_detection(raw, design_case):
    """Model the optional packet becoming unusable despite a noisy probe."""

    if design_case.wrist_usable:
        return raw
    return [{"xyz": None, "pixels": 0} for _ in raw]


def available_before_ask(design_case, fixed):
    return Observation(
        target=design_case.scene.target,
        pixel_support=tuple(item["pixels"] for item in fixed),
        wrist_probe=design_case.wrist_probe,
        price=design_case.price,
    )


def capture_fixed(task, case):
    start = perf_counter()
    task.reset(case.scene)
    reset_wall_s = perf_counter() - start
    start = perf_counter()
    fixed = fixed_detection(task.observe(case.scene, "fixed"), case)
    fixed_wall_s = perf_counter() - start
    return fixed, available_before_ask(case, fixed), reset_wall_s, fixed_wall_s


def complete_pair(task, case, fixed, fixed_timing):
    """Collect the two physics outcomes, sharing only byte-equivalent picks."""

    task.reset(case.scene)
    start = perf_counter()
    wrist = wrist_detection(task.observe(case.scene, "wrist"), case)
    wrist_wall_s = perf_counter() - start
    paths = {}
    alternatives = []
    for asked, wrist_packet in enumerate((None, wrist)):
        pick = fuse(fixed, wrist_packet, case.scene.target)
        cache_key = tuple(pick) if pick is not None else None
        if cache_key not in paths:
            task.reset(case.scene)
            paths[cache_key] = task.rollout(case.scene, pick)
        result = paths[cache_key]
        elapsed = sum(fixed_timing) + result["wall_s"] + asked * wrist_wall_s
        alternatives.append({
            "ask": bool(asked), "pick_xyz": pick, "rollout": result,
            "assembled_total_wall_s": elapsed,
            "sim_task_plus_announced_delay_s": result["sim_time_s"] + asked * case.delay_s,
            "observed_acquisition_cost": asked * case.price,
        })
    return {
        "scene_id": case.scene.scene_id,
        "target": case.scene.target,
        "fixed": fixed,
        "wrist_post_acquisition": wrist,
        "latent_visibility": {
            "fixed_target": case.target_visible, "fixed_distractor": case.distractor_visible,
            "partial_support": case.partial_support, "wrist_usable": case.wrist_usable,
        },
        "announced_delay_s": case.delay_s,
        "observed_wall_s": {"reset": fixed_timing[0], "fixed": fixed_timing[1], "wrist": wrist_wall_s},
        "alternatives": alternatives,
        "unique_rollout_calls": len(paths),
        "nonempty_rollout_calls": sum(key is not None for key in paths),
    }
