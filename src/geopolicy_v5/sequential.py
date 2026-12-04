"""Reproduce the optional-view learning study and replay a released Q table."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco
import numpy as np

from geopolicy_v5.selector import SUPPORT_THRESHOLDS, action, features, fuse
from geopolicy_v5.task import CONDITIONS, STABILITY, Task, scene


METHODS = (
    "fixed", "always_fuse", "heuristic", "rl", "dqn_costly_features",
    "random_equal_budget", "heuristic_equal_budget",
)


def _write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def split_ids(config):
    ids = {}
    if set(config["splits"]) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test splits")
    for split, entry in config["splits"].items():
        first, count = entry["first"], entry["count"]
        if type(first) is not int or type(count) is not int or first < 0 or count <= 0:
            raise ValueError("Split bounds must be positive integer ranges")
        if first % 8 or count % 8:
            raise ValueError("Each split must start and finish on an eight-scene block")
        ids[split] = list(range(first, first + count))
    all_ids = [identifier for split in ids.values() for identifier in split]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Scene splits overlap")
    return ids


def _cost(config):
    return config["query_compute_charge"] + (
        config["query_delay_seconds"] * config["reward_cost_per_second"]
    )


def _layout_record(spec):
    return {
        "scene_id": spec.scene_id,
        "condition": spec.condition,
        "target": spec.target,
        "positions_m": spec.positions.tolist(),
        "tray_m": spec.goal.tolist(),
    }


def validate(task, specs):
    controls = []
    for spec in specs:
        if np.linalg.norm(spec.positions[0, :2] - spec.positions[1, :2]) <= 0.09:
            raise ValueError("Candidate footprints overlap")
        if np.any(np.linalg.norm(spec.positions[:, :2] - spec.goal[:2], axis=1) < 0.10):
            raise ValueError("Candidate starts inside the tray exclusion zone")
        fixed, wrist = task.observe(spec, "fixed"), task.observe(spec, "wrist")
        support = fixed[spec.target]["pixels"]
        extra_support = wrist[spec.target]["pixels"]
        if spec.condition == "nominal":
            valid = support >= 130 and extra_support >= 130
        elif spec.condition == "fixed_partial":
            valid = 0 < support < 150 and extra_support > support
        elif spec.condition == "fixed_blocked":
            valid = support == 0 and fixed[1 - spec.target]["pixels"] > 0 and extra_support > 0
        else:
            valid = sum(item["pixels"] for item in fixed + wrist) == 0
        if not valid:
            raise RuntimeError(f"Bad sensor geometry in validation scene {spec.scene_id}")
        correct = task.rollout(spec, spec.positions[spec.target])
        wrong = task.rollout(spec, spec.positions[1 - spec.target])
        blind = task.rollout(spec, None)
        if (
            not correct["physical_success"]
            or correct["physical_dwell_s"] + 1e-9 < STABILITY["minimum_seconds"]
            or wrong["physical_success"]
            or blind["physical_success"]
        ):
            raise RuntimeError(f"Invalid placement evaluator in scene {spec.scene_id}")
        controls.append({
            **_layout_record(spec), "fixed": fixed, "wrist": wrist,
            "correct_pick": correct, "wrong_pick": wrong, "blind_abstention": blind,
        })
    return controls


def _feedback(task, scene_ids, config):
    rows = []
    for identifier in scene_ids:
        spec = scene(identifier)
        fixed, wrist = task.observe(spec, "fixed"), task.observe(spec, "wrist")
        outcomes = [
            task.rollout(spec, fuse(fixed, obs, spec.target))
            for obs in (None, wrist)
        ]
        rewards = [float(outcome["physical_success"]) for outcome in outcomes]
        rewards[1] -= _cost(config)
        rows.append({
            **_layout_record(spec), "fixed": fixed, "wrist": wrist,
            "state": features(fixed, spec.target), "rewards": rewards, "outcomes": outcomes,
        })
    return rows


def train(rows, config, seed, *, neural=False):
    if neural:
        import torch
        from torch import nn

        torch.manual_seed(seed)
        torch.set_num_threads(1)
        network = nn.Sequential(nn.Linear(8, 24), nn.ReLU(), nn.Linear(24, 2))
        optimizer = torch.optim.Adam(network.parameters(), lr=0.005)
        encoded = torch.cat((torch.eye(4).repeat_interleave(4, dim=0), torch.eye(4).repeat(4, 1)), 1)
        history = []
    rng = np.random.default_rng(seed)
    q = np.zeros((4, 4, 2))
    counts = np.zeros((4, 4, 2), dtype=int)
    training = []
    for _ in range(config["feedback_episodes"]):
        row = rows[int(rng.integers(len(rows)))]
        i, j = row["state"]
        if neural:
            with torch.no_grad():
                values = network(encoded[i * 4 + j]).numpy()
        else:
            values = q[i, j]
        explore = rng.random() < config["exploration_epsilon"]
        chosen = int(rng.integers(2) if explore else np.argmax(values))
        reward = row["rewards"][chosen]
        counts[i, j, chosen] += 1
        training.append({
            "scene_id": row["scene_id"], "action": chosen,
            "reward": reward, "explore": bool(explore),
        })
        if neural:
            history.append((i * 4 + j, chosen, reward))
            if len(history) > 512:
                history.pop(0)
            if len(history) >= 32:
                indices, actions, rewards = zip(*(history[k] for k in rng.integers(len(history), size=32)))
                predicted = network(encoded[list(indices)])[torch.arange(32), list(actions)]
                loss = nn.functional.smooth_l1_loss(predicted, torch.tensor(rewards, dtype=torch.float32))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        else:
            q[i, j, chosen] += (reward - q[i, j, chosen]) / counts[i, j, chosen]
    if neural:
        with torch.no_grad():
            q = network(encoded).view(4, 4, 2).numpy()
    checkpoint = {
        "schema": 1, "seed": seed, "q": q.tolist(), "counts": counts.tolist(),
        "support_thresholds": SUPPORT_THRESHOLDS,
        "algorithm": "terminal_replay_dqn" if neural else "sample_mean_q",
    }
    return checkpoint, training


def _strategies(task, specs, checkpoint, dqn, seed, threshold):
    # Equal-budget baselines use only held-out fixed packets and the RL request count.
    # These preallocation renders are excluded from online per-task timings.
    fixed = {spec.scene_id: task.observe(spec, "fixed") for spec in specs}
    amount = sum(action(checkpoint, fixed[spec.scene_id], spec.target) for spec in specs)
    rng = np.random.default_rng(seed + 500543)
    randomized = rng.permutation([spec.scene_id for spec in specs]).tolist()
    tie_decisions = {identifier: rank for rank, identifier in enumerate(randomized)}
    prioritized = sorted(
        specs, key=lambda spec: (
            fixed[spec.scene_id][spec.target]["pixels"], tie_decisions[spec.scene_id],
        ),
    )
    random_picks = set(randomized[:amount])
    heuristic_picks = {spec.scene_id for spec in prioritized[:amount]}
    return {
        "fixed": lambda spec, obs: False,
        "always_fuse": lambda spec, obs: True,
        "heuristic": lambda spec, obs: obs[spec.target]["pixels"] < threshold,
        "rl": lambda spec, obs: action(checkpoint, obs, spec.target),
        "dqn_costly_features": lambda spec, obs: action(dqn, obs, spec.target),
        "random_equal_budget": lambda spec, obs: spec.scene_id in random_picks,
        "heuristic_equal_budget": lambda spec, obs: spec.scene_id in heuristic_picks,
    }


def _evaluate(task, spec, seed, method, choose, config):
    started = perf_counter()
    task.reset(spec)
    sensed = perf_counter()
    fixed = task.observe(spec, "fixed")
    asked = bool(choose(spec, fixed))
    wrist = task.observe(spec, "wrist") if asked else None
    pick = fuse(fixed, wrist, spec.target)
    perception_s = perf_counter() - sensed
    outcome = task.rollout(spec, pick)
    return {
        **outcome, **_layout_record(spec), "seed": seed, "method": method,
        "fixed": fixed, "wrist": wrist, "pick_xyz": pick,
        "views_requested": int(asked), "rendered_views": 1 + int(asked),
        "reward": float(outcome["physical_success"]) - int(asked) * _cost(config),
        "modeled_time_s": outcome["sim_time_s"] + int(asked) * config["query_delay_seconds"],
        "manipulation_wall_s": outcome["wall_s"], "wall_s": perf_counter() - started,
        "perception_s": perception_s,
    }


def _summary(rows):
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for condition in ("all", *CONDITIONS):
            group = [r for r in rows if r["method"] == method and (condition == "all" or r["condition"] == condition)]
            summary[method][condition] = {
                "rollouts": len(group),
                "success": sum(r["physical_success"] for r in group),
                "views_requested": sum(r["views_requested"] for r in group),
                "failure_stages": dict(Counter(r["failure_stage"] for r in group if not r["physical_success"])),
                **{
                    f"mean_{key}": float(np.mean([r[key] for r in group]))
                    for key in ("wall_s", "sim_time_s", "modeled_time_s", "perception_s", "reward")
                },
            }
    return summary


def _source_hash():
    digest = hashlib.sha256()
    for name in ("task.py", "selector.py", "sequential.py"):
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()


def run(config, output, *, smoke=False):
    ids = split_ids(config)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    with Task() as task:
        controls = validate(task, [scene(i) for i in ids["validation"]])
        _write(output / "validation.json", controls)
        print(f"Validated {len(controls)} scenes including correct/wrong/no-pick controls", flush=True)
        feedback = _feedback(task, ids["train"], config)
        _write(output / "train_feedback.json", feedback)
        checkpoints = {}
        for seed in config["seeds"]:
            for neural, label in ((False, "selector"), (True, "dqn")):
                trained, history = train(feedback, config, seed, neural=neural)
                checkpoints[seed, label] = trained
                _write(output / f"{label}_seed{seed}.json", trained)
                with (output / f"{label}_training_seed{seed}.jsonl").open("w", encoding="utf-8") as file:
                    for record in history:
                        file.write(json.dumps(record) + "\n")
        hashes = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.glob("*_seed*.json"))
        }
        _write(output / "protocol.json", {
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "status": "smoke" if smoke else "final",
            "config": config, "methods": METHODS, "checkpoint_sha256": hashes,
            "source_sha256": _source_hash(), "python": platform.python_version(),
            "platform": platform.platform(), "mujoco": mujoco.__version__,
            "numpy": np.__version__, "stability": STABILITY,
        })
        # Materialize test scenes only after training, validation and protocol freeze.
        specs = [scene(i) for i in ids["test"]]
        rows, fixtures = [], []
        with (output / "test_rollouts.jsonl").open("w", encoding="utf-8") as file:
            for seed in config["seeds"]:
                checkpoint = checkpoints[seed, "selector"]
                methods = _strategies(task, specs, checkpoint, checkpoints[seed, "dqn"], seed, config["heuristic_threshold_pixels"])
                order = np.random.default_rng(seed + 4287)
                for spec in specs:
                    for method in order.permutation(METHODS):
                        row = _evaluate(task, spec, seed, str(method), methods[method], config)
                        rows.append(row)
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                        if seed == config["seeds"][0] and method == "always_fuse":
                            fixtures.append({
                                "scene_id": spec.scene_id, "condition": spec.condition,
                                "target": spec.target, "fixed": row["fixed"], "wrist": row["wrist"],
                                "request_wrist": action(checkpoint, row["fixed"], spec.target),
                            })
                    file.flush()
                print(f"Evaluation seed {seed}: {len(specs)} scenes, {len(METHODS)} methods", flush=True)
        _write(output / "fixtures.json", fixtures)
        _write(output / "summary.json", _summary(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=Path("configs/v5/sequential.json"))
        command.add_argument("--output", type=Path, default=Path(
            "artifacts/v5/sequential-smoke" if name == "smoke" else "results/v5/sequential"
        ))
    replay = commands.add_parser("replay")
    replay.add_argument("--checkpoint", type=Path, required=True)
    replay.add_argument("--scene", type=int, required=True)
    replay.add_argument("--config", type=Path, default=Path("configs/v5/sequential.json"))
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command == "replay":
        checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        with Task() as task:
            row = _evaluate(task, scene(args.scene), checkpoint["seed"], "rl",
                            lambda spec, obs: action(checkpoint, obs, spec.target), config)
        print(json.dumps(row, indent=2, allow_nan=False))
        return
    smoke = args.command == "smoke"
    if smoke:
        config.update(
            splits={
                "train": {"first": 600000, "count": 8},
                "validation": {"first": 600080, "count": 8},
                "test": {"first": 600160, "count": 8},
            },
            seeds=[0], feedback_episodes=64,
        )
    run(config, args.output, smoke=smoke)


if __name__ == "__main__":
    main()
