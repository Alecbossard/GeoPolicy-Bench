"""Compare V5.1 simulation reruns with the delivered evidence, excluding clocks."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/v51"
VIEW_TIMES = {"observed_wall_s", "wall_s", "assembled_total_wall_s",
              "decision_wall_s_per_scene", "total_wall_s"}
ROUTE_TIMES = {"wall_s", "duration_s", "prediction_s"}


def load(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_bytes().splitlines()]
    return json.loads(path.read_bytes())


def without_clocks(value, fields):
    if isinstance(value, dict):
        return {key: without_clocks(item, fields) for key, item in value.items() if key not in fields}
    if isinstance(value, list):
        return [without_clocks(item, fields) for item in value]
    return value


def compare(original, rerun, filenames, clock_fields):
    counts = {}
    for name in filenames:
        expected = load(original / name)
        actual = load(rerun / name)
        if without_clocks(actual, clock_fields) != without_clocks(expected, clock_fields):
            raise ValueError(f"Replay differs from delivered evidence: {original / name}")
        counts[name] = len(actual)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun", type=Path, help="directory containing view, routes and speech rerun outputs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "view": compare(RESULTS / "view", args.rerun / "view", (
            "train_pairs.jsonl", "validation_pairs.jsonl", "test_pairs.jsonl",
            "checkpoints.json", "decisions_before_wrist.json", "test_policies.json",
        ), VIEW_TIMES),
        "routes": compare(RESULTS / "routes/final", args.rerun / "routes", (
            "train_rollouts.json", "validation_controls.json", "test_controls.json",
            "gallery.json", "training.json", "rollouts.jsonl",
        ), ROUTE_TIMES),
        "speech": compare(RESULTS / "speech/final", args.rerun / "speech", ("rows.jsonl",), {"wall_s"}),
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(rendered, end="")


if __name__ == "__main__":
    main()
