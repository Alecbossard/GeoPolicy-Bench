"""Independent arithmetic and coverage checks for the released V5 studies."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from statistics import median

from analyze_sequential import quantile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_service(results):
    service = results / "service"
    summary = read_json(service / "summary.json")
    require(summary["profile"] == "final", "Service summary must use the final load profile")
    for field, name in (("fixture_sha256", "fixtures.json"),
                        ("checkpoint_sha256", "selector_seed0.json")):
        path = results / "sequential" / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == summary[field],
                f"Service launch input differs: {name}")

    def trial_key(row):
        return row["mode"], int(row["repetition"]), int(row["concurrency"])

    groups = defaultdict(list)
    with gzip.open(service / "raw_requests.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            if record["within_window"] == "1":
                groups[trial_key(record)].append(record)
    memory = defaultdict(list)
    with (service / "memory.csv").open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            memory[trial_key(record)].append(int(record["rss_bytes"]) / 2**20)

    plan = summary["plan"]
    grid = {
        (mode, repetition, concurrency)
        for mode in ("fresh", "keepalive")
        for repetition in range(plan["rounds"])
        for concurrency in plan["concurrencies"]
    }
    trials = {trial_key(trial): trial for trial in summary["trials"]}
    require(groups.keys() == memory.keys() == trials.keys() == grid,
            "Incomplete final service trial grid")
    for key, trial in trials.items():
        records = groups[key]
        statuses = dict(Counter(record["status"] for record in records))
        total, ok = len(records), statuses.get("200", 0)
        latencies = sorted(float(record["elapsed_ms"]) for record in records)
        computed = {
            "completed": total,
            "ok": ok,
            "statuses": statuses,
            "ok_per_second": ok / plan["test_seconds"],
            "error_rate": (total - ok) / total,
            "peak_rss_mib": max(memory[key]),
            "latency_ms": {f"p{p}": quantile(latencies, p / 100) for p in (50, 95, 99)},
        }
        require(computed == {field: trial[field] for field in computed},
                f"Service summary disagrees with raw samples for {key}")
    require(summary["parity"]["fresh"] == summary["parity"]["keepalive"],
            "Service modes have different parity counts")
    require(sum(summary["parity"]["fresh"].values()) == summary["fixture_requests"],
            "Service parity does not cover all fixture requests")
    for mode, aggregate in summary["aggregate"].items():
        for row in aggregate["by_concurrency"]:
            repeats = [trial for key, trial in trials.items()
                       if key[0] == mode and key[2] == row["concurrency"]]
            for metric in ("ok_per_second", "peak_rss_mib", "error_rate"):
                require(row[metric] == median(trial[metric] for trial in repeats),
                        f"Incorrect median {mode}/{row['concurrency']}/{metric}")
    faults = read_json(service / "failures.json")
    expected_failures = {"timeout": 504, "worker_stop": 503}
    require({fault["scenario"] for fault in faults} == expected_failures.keys(),
            "Missing service fault scenario")
    for fault in faults:
        require(fault["inflight_request"]["status"] == expected_failures[fault["scenario"]]
                and fault["probes"][-1]["status"] == 200 and fault["recovery_ms"] > 0,
                f"Invalid service recovery evidence: {fault['scenario']}")
    return {"trials": len(trials), "requests_in_window": sum(map(len, groups.values())),
            "http_200": sum(trial["ok"] for trial in trials.values()), "faults_checked": len(faults)}


def verify_multimodal(results, config_path):
    study = results / "multimodal/final"
    summary = read_json(study / "summary.json")
    config = read_json(config_path)
    require(summary["observed_split"] == "test" and config == summary["config"],
            "Multimodal summary doesn't match final experiment configuration")

    def split(name):
        start, size = config["splits"][name]
        return set(range(start, start + size))

    gallery = read_json(study / "gallery.json")
    gallery_ids = {row["scene_id"] for row in gallery}
    require(gallery_ids <= split("train") and len(gallery_ids) == summary["gallery_size"],
            "Gallery includes duplicate or non-training responses")
    test = split("test")
    grid = {
        "written": (("scene_id", "intent", "method"), len(test) * 2 * 3),
        "spoken": (("scene_id", "intent", "snr_db", "treatment"), len(test) * 2 * len(config["snr_db"]) * 2),
        "learned": (("scene_id", "method", "arm", "seed"), len(test) * 2 * 2 * len(config["seeds"])),
    }
    counts = {}
    for branch, (coordinates, n) in grid.items():
        rows = read_json(study / f"{branch}_rollouts.json")
        keys = {tuple(row[key] for key in coordinates) for row in rows}
        require(len(rows) == len(keys) == n and {row["scene_id"] for row in rows} == test,
                f"Wrong evaluation grid for {branch}")
        require(all(row.get("demo_id") is None or row["demo_id"] in gallery_ids for row in rows),
                f"{branch} used an unregistered reference demo")
        axes = {
            "written": ("method",), "spoken": ("snr_db", "treatment"),
            "learned": ("method", "arm"),
        }[branch]
        require(sum(cell["n"] for cell in summary[branch]) == len(rows),
                f"Incomplete published summary for {branch}")
        for cell in summary[branch]:
            records = [row for row in rows if all(row[axis] == cell[axis] for axis in axes)]
            require(cell["n"] == len(records) and cell["successes"] == sum(
                row["outcome"]["physical_success"] for row in records
            ), f"Incorrect success counts for {branch}/{[cell[axis] for axis in axes]}")
            for k in (1, 3, 5):
                if f"recall_at_{k}" in cell:
                    hits = sum(row["relevant_rank"] is not None and row["relevant_rank"] <= k
                               for row in records)
                    require(cell[f"recall_at_{k}"] == hits / len(records), f"Incorrect Recall@{k}")
            if "wer" in cell:
                errors = sum(row["word_errors"] for row in records)
                reference = sum(row["reference_words"] for row in records)
                require(cell["wer"] == errors / reference, "Incorrect aggregate word error rate")
        counts[branch] = n
    return counts
