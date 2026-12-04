"""Verify the V5.1 artifacts and independently recount the recorded experiments."""

import argparse
import hashlib
import json
from pathlib import Path

from check_view import verify as verify_view
from routes_audit import verify as verify_routes
from service_audit import audit as verify_service
from speech_audit import audit as verify_speech


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/v51"
MANIFEST = RESULTS / "delivery_manifest.json"
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".py", ".sh", ".svg", ".txt", ".yaml", ".yml"}


def identity(path, normalize=False):
    data = path.read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load(path):
    return json.loads(path.read_bytes())


def inventory():
    files = [ROOT / ".github/workflows/v51.yml"]
    for entry in ("configs/v51", "docs/v51", "results/v51", "scripts/v51", "src/geopolicy_v51", "tests/v51"):
        files.extend(path for path in (ROOT / entry).rglob("*") if path.is_file()
                     and path != MANIFEST and "__pycache__" not in path.parts)
    return {path.relative_to(ROOT).as_posix(): identity(path, path.suffix in TEXT_SUFFIXES)
            for path in sorted(files)}


def verify_inputs():
    service = load(RESULTS / "service/protocol.json")
    for rel, expected in service["source_lf_sha256"].items():
        if identity(ROOT / rel, normalize=True)["sha256"] != expected:
            raise ValueError(f"Frozen service source mismatch: {rel}")
    for filename, field in (("selector_seed0.json", "checkpoint_sha256"), ("fixtures.json", "fixtures_sha256")):
        path = ROOT / "results/v5/sequential" / filename
        if identity(path)["sha256"] != service[field]:
            raise ValueError(f"Historical service input mismatch: {filename}")
    for name in ("requirements-v5-windows-lock.txt", "requirements-v5-speech-lock.txt"):
        if not (ROOT / name).is_file():
            raise ValueError(f"Missing inherited dependency lock: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    verify_inputs()
    outcome = {
        "view": verify_view(RESULTS / "view")["decisions_and_budgets_verified"],
        "routes": verify_routes(RESULTS / "routes/final", ROOT / "configs/v51/routes_final.json"),
        "service": verify_service(RESULTS / "service"),
        "service_replication": verify_service(RESULTS / "service_replication"),
        "speech": verify_speech(RESULTS / "speech/final"),
    }
    files = inventory()
    if args.write_manifest:
        manifest = {"schema": 1, "line_endings": "LF for known text file types", "files": files}
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    else:
        expected = load(MANIFEST)["files"]
        changed = sorted(name for name in files.keys() | expected.keys()
                         if files.get(name) != expected.get(name))
        if changed:
            raise ValueError(f"V5.1 file manifest differs: {changed}")
    print(json.dumps({"files": len(files), **outcome}, indent=2))


if __name__ == "__main__":
    main()
