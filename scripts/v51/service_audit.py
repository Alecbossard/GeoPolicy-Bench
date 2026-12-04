"""Recount V5.1 load and recovery evidence from the compressed request log."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]


def digest(path, normalize=False):
    data = path.read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(f"V5.1 service audit mismatch: {label}")


def key(row):
    return row["phase"], int(row["repeat"]), int(row["replicas"]), int(row["rate"])


def close(x, y):
    if x is None or y is None:
        return x is None and y is None
    return math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-8)


def percentiles(values):
    if not values:
        return dict.fromkeys(("p50", "p95", "p99"))
    if len(values) == 1:
        return dict.fromkeys(("p50", "p95", "p99"), values[0])
    cuts = statistics.quantiles(values, n=100, method="inclusive")
    return {"p50": cuts[49], "p95": cuts[94], "p99": cuts[98]}


def audit(path):
    protocol = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    config = protocol["settings"]
    profile = config[protocol["profile"]]
    require(digest(path / "requests.csv.gz") == summary["raw_requests_sha256"], "raw checksum")
    config_path = ROOT / "configs/v51/service.json"
    require(protocol["settings_lf_sha256"] == digest(config_path, True)
            and config == json.loads(config_path.read_bytes()), "frozen settings")
    require(protocol["checkpoint_sha256"] == digest(ROOT / "results/v5/sequential/selector_seed0.json"),
            "checkpoint checksum")
    require(protocol["fixtures_sha256"] == digest(ROOT / "results/v5/sequential/fixtures.json"),
            "fixtures checksum")
    for filename, hash_value in protocol["source_lf_sha256"].items():
        require(digest(ROOT / filename, True) == hash_value, f"source {filename}")
    expected_arms = {
        ("steady", repeat, replicas, rate) for repeat in range(profile["rounds"])
        for replicas in config["replicas"] for rate in profile["rates"]
    } | {
        ("fault", repeat, replicas, profile["fault_rate"]) for repeat in range(profile["fault_rounds"])
        for replicas in config["replicas"]
    }
    cells = {key(row): row for row in summary["trials"] + summary["faults"]}
    require(len(cells) == len(summary["trials"] + summary["faults"]), "unique summary arms")
    require(set(cells) == expected_arms, "exact phase × rate × deployment × repeat grid")
    groups = defaultdict(list)
    with gzip.open(path / "requests.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[key(row)].append(row)
    require(set(groups) == expected_arms, "raw arms")
    totals = Counter()
    for arm, rows in groups.items():
        phase, _, replicas, rate = arm
        expected = cells[arm]
        window = profile["window_s"] if phase == "steady" else profile["fault_window_s"]
        require([int(row["sequence"]) for row in rows] == list(range(round(rate * window))),
                f"open-loop offer sequence {arm}")
        successes = [row for row in rows if row["status"] == "200"]
        completed = sum(float(row["completed_ms"]) <= window * 1000 for row in successes)
        sent = sum(bool(row["sent_ms"]) for row in rows)
        sent_in_window = sum(float(row["sent_ms"]) <= window * 1000 for row in rows if row["sent_ms"])
        attempted = sum(bool(row["started_ms"]) for row in rows)
        kinds = Counter(row["error_kind"] for row in rows if row["status"] != "200")
        require(set(kinds) <= {"client_drop", "network", "http", "protocol"}, f"error types {arm}")
        requested = {
            "offered": len(rows), "sent": sent, "sent_in_window": sent_in_window, "attempted": attempted,
            "success_in_window": completed, "success_cohort": len(successes),
            "goodput_rps": completed / window, "sent_rps": sent_in_window / window,
            "failed_fraction_of_offered": sum(kinds.values()) / len(rows),
            "client_drops": kinds["client_drop"], "network_errors": kinds["network"],
            "http_errors": kinds["http"], "protocol_errors": kinds["protocol"],
        }
        for field, measured in requested.items():
            require(close(expected[field], measured), f"{arm}/{field}")
        values = [float(row["completed_ms"]) - float(row["started_ms"]) for row in successes]
        for quantile, measured in percentiles(values).items():
            require(close(expected["success_http_ms"][quantile], measured), f"{arm}/{quantile}")
        require(all(0 <= int(row["replica"]) < replicas for row in successes),
                f"successes were served by an assigned backend {arm}")
        if phase == "fault":
            probe = expected["incident"]
            require(probe["new_pid"] != probe["old_pid"]
                    and probe["stop_requested_ms"] <= probe["stop_confirmed_ms"]
                    <= probe["restart_requested_ms"] <= probe["restart_ready_ms"]
                    <= probe["first_replaced_replica_200_probe_ms"], f"event order {arm}")
            in_outage = [row for row in rows if probe["stop_requested_ms"]
                         <= float(row["scheduled_ms"]) < probe["restart_ready_ms"]]
            require(len(in_outage) == probe["offered_while_restarting"]
                    and sum(row["status"] != "200" for row in in_outage)
                    == probe["errors_while_restarting"], f"outage counts {arm}")
        for field in ("offered", "sent", "success_in_window", "network_errors", "http_errors", "client_drops"):
            totals[f"{phase}_{field}"] += requested[field]
    for replicas in config["replicas"]:
        require(summary["parity"][str(replicas)]["responses"] == replicas * protocol["wire_fixtures"],
                f"full parity on every {replicas}-replica backend")
    threshold = config["sustained_threshold"]
    require(threshold["must_pass_every_repeat"], "sustained rule requires every repeat")
    require(set(summary["aggregate"]) == set(map(str, config["replicas"])), "aggregate deployments")
    for replicas in config["replicas"]:
        aggregate = summary["aggregate"][str(replicas)]
        by_rate = {item["target_rps"]: item for item in aggregate["by_offered_rate"]}
        require(len(by_rate) == len(aggregate["by_offered_rate"]) == len(profile["rates"])
                and set(by_rate) == set(profile["rates"]), f"aggregate rate grid for {replicas} replicas")
        passing_rates = []
        for rate in profile["rates"]:
            group = [cells["steady", repeat, replicas, rate] for repeat in range(profile["rounds"])]
            report = by_rate[rate]
            successes = [trial["success_http_ms"]["p95"] for trial in group]
            passed = (
                all(trial["goodput_rps"] >= rate * threshold["minimum_goodput_fraction_of_offered"]
                    and trial["failed_fraction_of_offered"] <= threshold["maximum_failed_fraction_of_offered"]
                    for trial in group)
                and all(p95 is not None and p95 <= threshold["maximum_success_p95_ms"] for p95 in successes)
            )
            require(report["passes_sustained_rule_all_repeats"] == passed and report["repeats"] == len(group),
                    f"sustained rule at {replicas} replicas/{rate} rps")
            for field in ("goodput_rps", "failed_fraction_of_offered"):
                samples = [trial[field] for trial in group]
                for label, reducer in (("min", min), ("median", statistics.median), ("max", max)):
                    require(close(report[field][label], reducer(samples)),
                            f"aggregate {field}/{label} at {replicas} replicas/{rate} rps")
            if passed:
                passing_rates.append(rate)
        require(aggregate["highest_tested_offered_rps_passing_rule"] == max(passing_rates, default=None),
                f"highest passing rate for {replicas} replicas")
    return {"protocol": protocol["profile"], "arms": len(cells), **totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/v51/service")
    args = parser.parse_args()
    print(json.dumps(audit(args.results), sort_keys=True))


if __name__ == "__main__":
    main()
