"""Verify the frozen selector training and the physical checkpoint replay."""

import argparse
import hashlib
import json
from pathlib import Path

from geopolicy_v5.sequential import _source_hash, train


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_observations(rows):
    observations = {"fixed": {}, "wrist": {}}
    mismatches = {"fixed": 0, "wrist": 0}
    gate = {method: {"matches": 0, "rows": 0} for method in ("rl", "dqn_costly_features")}
    for row in rows:
        for view, known in observations.items():
            packet = row[view]
            if packet is not None and known.setdefault(row["scene_id"], packet) != packet:
                mismatches[view] += 1
        method = row["method"]
        if method in gate:
            target = row["target"]
            fixed = row["fixed"]
            ask = fixed[target]["pixels"] == 0 and fixed[1 - target]["pixels"] > 0
            gate[method]["rows"] += 1
            gate[method]["matches"] += int(ask == bool(row["views_requested"]))
    return {
        "fixed_packets_differing_from_first_by_scene": mismatches["fixed"],
        "wrist_packets_differing_from_first_by_scene": mismatches["wrist"],
        "post_hoc_contextual_gate": {
            "rule": "ask if target pixels = 0 and other candidate pixels > 0",
            "agreement": gate,
        },
    }


def verify(results):
    protocol = _read(results / "protocol.json")
    if protocol["source_sha256"] != _source_hash():
        raise ValueError("Frozen experiment source digest differs")
    feedback = _read(results / "train_feedback.json")
    checkpoints = {}
    for filename, expected_hash in protocol["checkpoint_sha256"].items():
        path = results / filename
        checkpoint = _read(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"{filename} digest differs")
        neural = checkpoint["algorithm"] == "terminal_replay_dqn"
        reproduced, history = train(feedback, protocol["config"], checkpoint["seed"], neural=neural)
        if json.loads(json.dumps(reproduced)) != checkpoint:
            raise ValueError(f"{filename} checkpoint differs after training replay")
        prefix = "dqn" if neural else "selector"
        log_path = results / f"{prefix}_training_seed{checkpoint['seed']}.jsonl"
        recorded = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        if history != recorded:
            raise ValueError(f"{filename} selected feedback differs after training replay")
        checkpoints[filename] = {
            "sha256": expected_hash,
            "exact_training_replay": True,
            "feedback_episodes": len(history),
        }

    physical = _read(results / "replay.json")
    with (results / "test_rollouts.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    config = protocol["config"]
    expected_rows = len(protocol["methods"]) * len(config["seeds"]) * config["splits"]["test"]["count"]
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} final rows, read {len(rows)}")
    reference = next(
        row for row in rows
        if all(row[key] == physical[key] for key in ("scene_id", "seed", "method"))
    )
    fields = (
        "physical_success", "strict_v2_success", "step_count", "sim_time_s",
        "waypoints", "fixed", "wrist", "pick_xyz",
    )
    exact = {key: reference[key] == physical[key] for key in fields}
    if not all(exact.values()):
        raise ValueError(f"Physical replay differs: {exact}")
    return {
        "source_sha256": _source_hash(),
        "checkpoints": checkpoints,
        "physical_replay": {
            "scene_id": physical["scene_id"], "seed": physical["seed"], "fields_exact": exact,
        },
        "paired_observations": paired_observations(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/v5/sequential"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(verify(args.results), indent=2, allow_nan=False)
    if args.output is None:
        print(payload)
    else:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
