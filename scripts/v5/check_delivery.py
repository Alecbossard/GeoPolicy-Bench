"""Verify the V5 repository snapshot and independently recalculate selection estimates."""

import argparse
import hashlib
import json
from pathlib import Path

from analyze_sequential import load_rollouts, summarize
from audit_results import verify_multimodal, verify_service


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/v5"
MANIFEST = RESULTS / "delivery_manifest.json"
DIRS = (
    "configs/v5",
    "deployment/v5",
    "docs/v5",
    "native/v5",
    "results/v5",
    "scripts/v5",
    "src/geopolicy_v5",
    "tests/v5",
)
TEXT_SUFFIXES = {".c", ".csv", ".dockerignore", ".h", ".java", ".json", ".jsonl", ".md",
                 ".py", ".sh", ".svg", ".toml", ".txt", ".yaml", ".yml"}


def identity(path):
    data = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES or path.name == "Dockerfile":
        data = data.replace(b"\r\n", b"\n")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def inventory():
    paths = [ROOT / ".github/workflows/v5.yml", ROOT / "requirements-lock.txt"]
    paths.extend(ROOT.glob("requirements-v5-*-lock.txt"))
    for directory in DIRS:
        base = ROOT / directory
        paths.extend(
            path for path in base.rglob("*")
            if path.is_file() and path != MANIFEST and "__pycache__" not in path.parts
        )
    return {
        path.relative_to(ROOT).as_posix(): identity(path) for path in sorted(paths)
    }


def verify_analysis():
    sequential = RESULTS / "sequential"
    report = json.loads((RESULTS / "paired_analysis.json").read_text(encoding="utf-8"))
    rows, sha256 = load_rollouts(sequential / "test_rollouts.jsonl")
    recalculated = {"canonical_rollout_sha256": sha256, **summarize(rows)}
    if recalculated != report:
        raise ValueError("Sequential estimates differ from the raw paired rollouts")
    protocol = json.loads((sequential / "protocol.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "configs/v5/sequential.json").read_text(encoding="utf-8"))
    if protocol["status"] != "final" or config != protocol["config"]:
        raise ValueError("Final sequential protocol does not match the repository configuration")
    test = config["splits"]["test"]
    expected_scenes = set(range(test["first"], test["first"] + test["count"]))
    if {row["scene_id"] for row in rows} != expected_scenes or report["seeds"] != config["seeds"]:
        raise ValueError("Final sequential rows differ from reserved scene IDs or seeds")
    if set(report["methods"]) != set(protocol["methods"]):
        raise ValueError("Final sequential results have an unexpected method grid")
    for name, sha256 in protocol["checkpoint_sha256"].items():
        if hashlib.sha256((sequential / name).read_bytes()).hexdigest() != sha256:
            raise ValueError(f"Checkpoint bytes differ from the frozen protocol: {name}")
    source = ROOT / "src/geopolicy_v5"
    bundle = b"".join((source / name).read_bytes() for name in ("task.py", "selector.py", "sequential.py"))
    if hashlib.sha256(bundle).hexdigest() != protocol["source_sha256"]:
        raise ValueError("Sequential code bytes differ from the frozen protocol")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    measured_rollouts = verify_analysis()
    service = verify_service(RESULTS)
    multimodal = verify_multimodal(RESULTS, ROOT / "configs/v5/multimodal_final.json")
    current = inventory()
    if args.write_manifest:
        manifest = {"schema": 1, "digest_line_endings": "LF for known text formats",
                    "files": current}
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected = manifest["files"]
        changed = sorted(name for name in current.keys() | expected.keys()
                         if current.get(name) != expected.get(name))
        if changed:
            raise ValueError(f"V5 repository snapshot differs: {changed}")
    print(json.dumps({"files": len(current), "sequential_rollouts_checked": measured_rollouts,
                      "multimodal_rollouts_checked": multimodal, "service": service}))


if __name__ == "__main__":
    main()
