"""Run the V5.1 gate-route study with physical validation before the reserved split."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .routes_model import KINDS, features, fit
from .routes_task import LANE_M, RouteTask, route_scene


ARMS = ("direct", "geometry", "replay_relevant", "replay_random")
CONTEXTS = ("none", "relevant", "random")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def implementation_hashes():
    source = Path(__file__).parent
    return {
        name: hashlib.sha256((source / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in ("routes.py", "routes_task.py", "routes_model.py")
    }


def split_ids(config):
    if config["profile"] not in {"smoke", "final"} or set(config["splits"]) != {"train", "validation", "test"}:
        raise ValueError("Expected a complete smoke or final split plan")
    ids = {}
    for split, (start, count) in config["splits"].items():
        if type(start) is not int or type(count) is not int or start < 0 or start % 6 or count < 6 or count % 6:
            raise ValueError("Each split must use complete six-scene blocks")
        ids[split] = list(range(start, start + count))
    all_ids = [scene_id for group in ids.values() for scene_id in group]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Scene IDs overlap")
    return ids


def caption(spec, obs):
    return {"scene_id": spec.scene_id, "target": spec.target, "blocked_lane": spec.blocked_lane,
            "goal_xyz": spec.goal.tolist(), "gate_xyz": spec.gate_xyz.tolist(), "observation": obs}


class Episode:
    def __init__(self, task, scene_id):
        self.spec = route_scene(scene_id)
        self.task = task
        self.obs = task.observe_gate(self.spec)
        self.cache = {}

    def run(self, lane):
        lateral = (LANE_M * np.asarray(lane, dtype=np.float64)).tolist()
        key = tuple(lateral)
        if key not in self.cache:
            self.cache[key] = self.task.route_rollout(self.spec, self.obs["pick"], lateral)
        return self.cache[key]

    def control(self):
        return [
            {**caption(self.spec, self.obs), "lane": [lane] * 2, "outcome": self.run([lane] * 2)}
            for lane in (-1, 0, 1)
        ]


def controls(task, scene_ids, out):
    rows = []
    for scene_id in scene_ids:
        rows.extend(Episode(task, scene_id).control())
    write(out, rows)
    for row in rows:
        lane = row["lane"][0]
        expected = lane != 0 and lane != row["blocked_lane"]
        sensed = row["observation"]["blocked_lane"] == row["blocked_lane"]
        observed = row["outcome"]["safe_success"] == expected
        contact = row["outcome"]["gate_contact_steps"] > 0
        if not (sensed and observed and contact != expected):
            raise RuntimeError(f"Gate validation failed for scene {row['scene_id']}, lane {lane}: {row}")
    return len(rows)


def retrieve(gallery, observation, goal, exclude=None):
    if observation["blocked_lane"] is None:
        return None
    context = features(observation, goal)[:4]
    eligible = [demo for demo in gallery
                if demo["scene_id"] != exclude and demo["sensed_lane"] == observation["blocked_lane"]]
    return min(eligible, key=lambda demo: np.linalg.norm(np.asarray(demo["context"]) - context),
               default=None)


def collect(task, scene_ids, output):
    rows, gallery = [], []
    for scene_id in scene_ids:
        trial = Episode(task, scene_id)
        for lane in (-1, 1):
            selected = [lane, lane]
            outcome = trial.run(selected)
            rows.append({**caption(trial.spec, trial.obs), "lane": selected, "outcome": outcome})
            if outcome["safe_success"] and trial.obs["blocked_lane"] is not None:
                gallery.append({
                    "id": f"{scene_id}:{lane}", "scene_id": scene_id, "lane": selected,
                    "sensed_lane": trial.obs["blocked_lane"],
                    "context": features(trial.obs, trial.spec.goal)[:4].tolist(),
                })
    write(output / "train_rollouts.json", rows)
    write(output / "gallery.json", gallery)
    if {entry["sensed_lane"] for entry in gallery} != {-1, 0, 1}:
        raise RuntimeError("Training gallery is missing a sensed lane stratum")
    return rows, gallery


def training_examples(rows, gallery):
    examples = []
    for row in rows:
        obs = row["observation"]
        if not row["outcome"]["safe_success"] or obs["blocked_lane"] is None:
            continue
        label = np.asarray(row["lane"], dtype=np.float32)
        demo = retrieve(gallery, obs, row["goal_xyz"], exclude=row["scene_id"])
        examples.append((features(obs, row["goal_xyz"]), label))
        if demo is not None:
            # In open scenes, the demonstration chooses a mode. The same geometry
            # appears with both labels in the unconditioned examples.
            if obs["blocked_lane"] == 0:
                label = np.asarray(demo["lane"], dtype=np.float32)
            examples.append((features(obs, row["goal_xyz"], demo), label))
    return examples


def evaluate(episode, seed, models, gallery):
    spec, obs = episode.spec, episode.obs
    blocked = obs["blocked_lane"]
    can_plan = obs["pick"] is not None and blocked is not None
    relevant = retrieve(gallery, obs, spec.goal) if can_plan else None
    sample = np.random.default_rng(np.random.SeedSequence([9251, spec.scene_id, seed]))
    random_demo = gallery[int(sample.integers(len(gallery)))]
    open_lane = -blocked if blocked else 1
    route_relevant = relevant["lane"] if relevant else [0, 0]
    choices = [
        ("direct", [0, 0], None, None),
        ("geometry", [open_lane] * 2 if can_plan else [0, 0], None, None),
        ("replay_relevant", route_relevant, relevant, None),
        ("replay_random", random_demo["lane"], random_demo, None),
    ]
    for kind, model in models.items():
        for context, demo in zip(CONTEXTS, (None, relevant, random_demo)):
            started = perf_counter()
            lane = model.predict([features(obs, spec.goal, demo)], seed * 1_000_000 + spec.scene_id
                                 )[0].tolist() if can_plan else [0, 0]
            choices.append((f"{kind}_{context}", lane, demo, perf_counter() - started))
    return [
        {**caption(spec, obs), "method": name, "seed": seed, "lane": lane,
         "demo_id": demo["id"] if demo else None, "prediction_s": inference,
         "outcome": episode.run(lane)}
        for name, lane, demo, inference in choices
    ]


def cell(records):
    timings = [row["prediction_s"] for row in records if row["prediction_s"] is not None]
    return {
        "rollouts": len(records),
        "safe_successes": sum(row["outcome"]["safe_success"] for row in records),
        "physical_successes": sum(row["outcome"]["physical_success"] for row in records),
        "gate_contact_failures": sum(bool(row["outcome"]["gate_contact_steps"]) for row in records),
        "median_prediction_ms": 1000 * median(timings) if timings else None,
        "failure_counters": dict(Counter(row["outcome"]["failure_stage"] for row in records
                                         if not row["outcome"]["safe_success"])),
    }


def summarize(rows, n_bootstrap=4000):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    index = {method: {(row["seed"], row["scene_id"]): row for row in group}
             for method, group in groups.items()}
    keys = set(index["direct"])
    if any(len(by_key) != len(groups[method]) or by_key.keys() != keys
           for method, by_key in index.items()):
        raise ValueError("Each method must have the same complete paired grid")
    conditions = {scene: index["direct"][seed, scene]["blocked_lane"] for seed, scene in keys}
    strata = [[scene for scene in sorted(conditions) if conditions[scene] == lane] for lane in (-1, 0, 1)]
    seeds = sorted({seed for seed, _ in keys})
    if any(not item for item in strata) or keys != {(seed, scene) for seed in seeds for scene in conditions}:
        raise ValueError("Every seed must run each scene with all three strata represented")
    rng = np.random.default_rng(515189)
    ordered_keys = [(seed, scene) for seed in seeds for group in strata for scene in group]
    draw_col = np.concatenate([
        rng.integers(start, start + len(group), (n_bootstrap, len(group)))
        for start, group in zip(np.cumsum([0, *map(len, strata)]), strata)
    ], axis=1)
    draw_seed = rng.integers(len(seeds), size=(n_bootstrap, len(seeds)))
    draw = draw_seed[:, :, None] * len(conditions) + draw_col[:, None, :]
    comparisons = {}
    for first, second in (
        ("replay_relevant", "direct"), ("replay_relevant", "replay_random"),
        ("bc_relevant", "bc_none"), ("bc_relevant", "bc_random"),
        ("diffusion_relevant", "diffusion_none"), ("diffusion_relevant", "diffusion_random"),
        ("diffusion_none", "bc_none"), ("diffusion_relevant", "bc_relevant"),
    ):
        delta = np.asarray([int(index[first][key]["outcome"]["safe_success"]) -
                            int(index[second][key]["outcome"]["safe_success"]) for key in ordered_keys])
        per_draw = delta[draw].mean(axis=(1, 2))
        comparisons[f"{first}_minus_{second}"] = {
            "difference": float(delta.mean()), "interval95": np.quantile(per_draw, [0.025, 0.975]).tolist()
        }
    return {
        "methods": {
            method: {
                "overall": cell(group),
                "by_blocked_lane": {str(lane): cell([r for r in group if r["blocked_lane"] == lane])
                                    for lane in (-1, 0, 1)},
                "by_seed": {str(seed): cell([r for r in group if r["seed"] == seed]) for seed in seeds},
            } for method, group in groups.items()
        },
        "paired": comparisons,
        "bootstrap_draws": n_bootstrap,
    }


def run(config_path, output):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ids = split_ids(config)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    torch.set_num_threads(1)
    frozen = {"config": config, "sources_lf_sha256": implementation_hashes(),
              "frozen_utc": datetime.now(timezone.utc).isoformat(),
              "lane_amplitude_m": LANE_M, "python": platform.python_version(),
              "torch": torch.__version__}
    write(output / "protocol.json", frozen)
    with RouteTask() as task:
        checked = controls(task, ids["validation"], output / "validation_controls.json")
        print(f"Validated {checked} physical control rollouts", flush=True)
        train_rows, gallery = collect(task, ids["train"], output)
        examples = training_examples(train_rows, gallery)
        print(f"Collected {len(gallery)} safe demonstrations and {len(examples)} inputs", flush=True)
        models = defaultdict(dict)
        training = []
        for seed in config["seeds"]:
            for kind in KINDS:
                started = perf_counter()
                model, curve = fit(kind, examples, seed=seed, updates=config["updates"],
                                   batch_size=config["batch_size"])
                models[seed][kind] = model
                checkpoint = output / f"{kind}_seed{seed}.pt"
                torch.save({"kind": kind, "weights": model.state_dict()}, checkpoint)
                training.append({
                    "method": kind, "seed": seed, "examples": len(examples),
                    "updates": config["updates"], "batch_size": config["batch_size"],
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "checkpoint": checkpoint.name, "checkpoint_sha256": checksum(checkpoint),
                    "duration_s": perf_counter() - started, "training_curve": curve,
                })
        write(output / "training.json", training)
        write(output / "test_gate.json", {
            "opened_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": checksum(output / "protocol.json"),
            "checkpoint_sha256": {row["checkpoint"]: row["checkpoint_sha256"] for row in training},
            "validation_controls": checked,
        })
        rows, counterfactual, unique = [], [], 0
        with (output / "rollouts.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for scene_id in ids["test"]:
                episode = Episode(task, scene_id)
                counterfactual.extend(episode.control())
                for seed in config["seeds"]:
                    new = evaluate(episode, seed, models[seed], gallery)
                    rows.extend(new)
                    for row in new:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                unique += sum(episode.obs["pick"] is not None for _ in episode.cache)
                print(f"Executed reserved scene {scene_id}, {len(episode.cache)} distinct route inputs", flush=True)
        write(output / "test_controls.json", counterfactual)
    report = summarize(rows)
    report.update(test_rows=len(rows), test_scene_count=len(ids["test"]),
                  physical_rollouts_including_controls=unique, gallery_size=len(gallery),
                  train_attempts=len(train_rows), validation_controls=checked)
    write(output / "summary.json", report)
    print(json.dumps({arm: metrics["overall"]["safe_successes"]
                      for arm, metrics in report["methods"].items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
