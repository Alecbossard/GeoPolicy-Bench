"""Verify the frozen route study and optionally replay an audited checkpoint."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, normalize=False):
    data = path.read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def verify(directory, config_path):
    protocol = load(directory / "protocol.json")
    config = load(config_path)
    gate = load(directory / "test_gate.json")
    require(config == protocol["config"], "Configuration differs from frozen plan")
    require(datetime.fromisoformat(gate["opened_utc"]) >= datetime.fromisoformat(protocol["frozen_utc"]),
            "Test gate precedes protocol freeze")
    require(digest(directory / "protocol.json", normalize=True) == gate["protocol_sha256"],
            "Protocol hash mismatch")
    for name, sha in protocol["sources_lf_sha256"].items():
        require(sha == digest(ROOT / "src/geopolicy_v51" / name, normalize=True), f"Source mismatch: {name}")
    training = load(directory / "training.json")
    require(len(training) == len(config["seeds"]) * 2, "Incorrect model count")
    for record in training:
        path = record["checkpoint"]
        require(gate["checkpoint_sha256"][path] == digest(directory / path) == record["checkpoint_sha256"],
                f"Checkpoint mismatch: {path}")
        require(record["updates"] == config["updates"] and record["batch_size"] == config["batch_size"],
                f"Unequal training budget: {path}")
    require(len({record["examples"] for record in training}) == 1, "Unequal training examples")

    def split(name):
        start, size = config["splits"][name]
        return set(range(start, start + size))

    test = split("test")
    gallery = load(directory / "gallery.json")
    ids = {record["id"] for record in gallery}
    require(len(ids) == len(gallery) and {entry["scene_id"] for entry in gallery} <= split("train"),
            "Gallery includes duplicates or non-training scenes")
    rows = [json.loads(line) for line in (directory / "rollouts.jsonl").read_bytes().splitlines()]
    summary = load(directory / "summary.json")
    grid = {(arm, seed, scene) for arm in summary["methods"] for seed in config["seeds"] for scene in test}
    keys = {(row["method"], row["seed"], row["scene_id"]) for row in rows}
    require(len(rows) == len(keys) == summary["test_rows"] and grid == keys, "Incomplete paired test grid")
    require(all(row["demo_id"] is None or row["demo_id"] in ids for row in rows), "Unregistered demo")
    for row in rows:
        result = row["outcome"]
        require(result["safe_success"] == (result["physical_success"] and result["gate_contact_steps"] == 0),
                "Inconsistent gate/placement verdict")
    for method, result in summary["methods"].items():
        eligible = [row for row in rows if row["method"] == method]
        for lane, cell in [(None, result["overall"]), *result["by_blocked_lane"].items()]:
            selected = [row for row in eligible if lane is None or int(lane) == row["blocked_lane"]]
            require(len(selected) == cell["rollouts"] and sum(
                row["outcome"]["safe_success"] for row in selected
            ) == cell["safe_successes"], f"Summary differs for {method}/{lane}")
    physical_controls = load(directory / "validation_controls.json")
    paths = {(row["scene_id"], row["lane"][0]) for row in physical_controls}
    require(len(paths) == len(physical_controls) == gate["validation_controls"] and
            paths == {(scene, lane) for scene in split("validation") for lane in (-1, 0, 1)},
            "Incomplete validation control grid")
    for row in physical_controls:
        expected = row["lane"][0] not in (0, row["blocked_lane"])
        require(row["observation"]["blocked_lane"] == row["blocked_lane"]
                and row["outcome"]["safe_success"] == expected
                and bool(row["outcome"]["gate_contact_steps"]) != expected,
                f"Unexpected validation control in {row['scene_id']}")
    return {"checkpoints": len(training), "test_rows": len(rows),
            "held_out_scenes": len(test), "validation_controls": len(physical_controls)}


def replay(directory, scene_id, seed):
    import numpy as np
    import torch

    from geopolicy_v51.routes import Episode, retrieve
    from geopolicy_v51.routes_model import RoutePolicy, features
    from geopolicy_v51.routes_task import RouteTask

    arm = "diffusion_relevant"
    rows = [json.loads(line) for line in (directory / "rollouts.jsonl").read_bytes().splitlines()]
    expected = next(row for row in rows if (row["scene_id"], row["seed"], row["method"]) ==
                    (scene_id, seed, arm))
    data = torch.load(directory / f"diffusion_seed{seed}.pt", map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    model = RoutePolicy(data["kind"])
    model.load_state_dict(data["weights"])
    with RouteTask() as task:
        episode = Episode(task, scene_id)
        demo = retrieve(load(directory / "gallery.json"), episode.obs, episode.spec.goal)
        lane = model.eval().predict([features(episode.obs, episode.spec.goal, demo)],
                                    seed * 1_000_000 + scene_id)[0].tolist()
        verdict = episode.run(lane)
    fields = ("physical_success", "safe_success", "failure_stage", "gate_contact_steps", "step_count")
    require(demo["id"] == expected["demo_id"], "Replayed retrieval differs")
    require(all(verdict[key] == expected["outcome"][key] for key in fields), "Physical replay differs")
    np.testing.assert_allclose(lane, expected["lane"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(verdict["waypoints"], expected["outcome"]["waypoints"], atol=1e-6, rtol=0)
    return {"scene": scene_id, "seed": seed, "arm": arm, "demo_id": demo["id"],
            "exact_verdict_fields": {key: verdict[key] for key in fields}, "waypoint_atol_m": 1e-6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/v51/routes/final")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v51/routes_final.json")
    parser.add_argument("--replay", type=int, metavar="SCENE")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = verify(args.results, args.config)
    if args.replay is not None:
        evidence["replay"] = replay(args.results, args.replay, args.seed)
    rendered = json.dumps(evidence, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(rendered, end="")


if __name__ == "__main__":
    main()
