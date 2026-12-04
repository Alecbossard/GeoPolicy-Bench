"""Reproduce the local V5 service load, parity, observability and fault measurements."""

import argparse
import csv
import gzip
import hashlib
import http.client
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import psutil

from geopolicy_v5.serve import load_model, predict, validate_request


ROOT = Path(__file__).resolve().parents[2]
REQUEST_FIELDS = (
    "mode", "repetition", "concurrency", "client", "sequence", "fixture", "status",
    "error", "elapsed_ms", "completion_ms", "within_window", "policy_ms", "tcp_connections",
)
MEMORY_FIELDS = ("mode", "repetition", "concurrency", "elapsed_ms", "rss_bytes", "processes", "host_cpu_percent")


class Connection(http.client.HTTPConnection):
    opens = 0

    def connect(self):
        self.opens += 1
        super().connect()


def send(connection, payload, headers=None):
    before_connects = connection.opens
    before = time.perf_counter()
    try:
        connection.request("POST", "/v1/infer", payload, {"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        document = json.loads(response.read())
        status = response.status
        latency = response.getheader("Server-Timing", "policy;dur=")
        policy_ms = float(latency.split("=", 1)[1]) if latency != "policy;dur=" else None
        error = document.get("error", "")
    except (OSError, http.client.HTTPException, ValueError) as failure:
        connection.close()
        status, error, document, policy_ms = 0, type(failure).__name__, {}, None
    after = time.perf_counter()
    return {
        "status": status, "error": error, "elapsed_ms": (after - before) * 1000,
        "policy_ms": policy_ms, "tcp_connections": connection.opens - before_connects,
    }, document, after


def get(port, endpoint):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", endpoint)
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8")
    finally:
        connection.close()


def wait_for_ready(port, seconds=12):
    until = time.perf_counter() + seconds
    while time.perf_counter() < until:
        try:
            if get(port, "/healthz")[0] == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.025)
    raise TimeoutError("service failed its startup readiness check")


@contextmanager
def local_service(checkpoint, settings, mode, faults=False):
    with tempfile.TemporaryDirectory(prefix="geopolicy-v5-") as directory:
        pid_file = Path(directory) / "workers.json"
        startup_file = Path(directory) / "startup.log"
        args = [
            sys.executable, "-m", "geopolicy_v5.serve", "--checkpoint", str(checkpoint),
            "--port", "0", "--connection", mode, "--queue-size", str(settings["queue_size"]),
            "--workers", str(settings["workers"]), "--timeout-ms", str(settings["timeout_ms"]),
            "--pid-file", str(pid_file),
        ]
        if faults:
            args.append("--fault-test")
        with startup_file.open("w", encoding="utf-8") as startup:
            child = subprocess.Popen(args, stdout=startup, stderr=subprocess.STDOUT)
        try:
            deadline = time.perf_counter() + 10
            while time.perf_counter() < deadline and child.poll() is None:
                output = startup_file.read_text(encoding="utf-8", errors="replace")
                if output.startswith("GeoPolicy V5 inference listening ") and "\n" in output:
                    port = int(output.splitlines()[0].rsplit(":", 1)[1])
                    wait_for_ready(port)
                    yield port, psutil.Process(child.pid), pid_file
                    return
                time.sleep(0.025)
            raise RuntimeError(f"service did not start: {startup_file.read_text(encoding='utf-8')}")
        finally:
            if child.poll() is None:
                descendants = psutil.Process(child.pid).children(recursive=True)
                child.terminate()
                try:
                    child.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=3)
                for process in descendants:
                    try:
                        if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                            process.terminate()
                    except psutil.NoSuchProcess:
                        pass
                _, remaining = psutil.wait_procs(descendants, timeout=2)
                for process in remaining:
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass


def resident_memory(process):
    total, alive = 0, 0
    for member in [process, *process.children(recursive=True)]:
        try:
            total += member.memory_info().rss
            alive += 1
        except psutil.NoSuchProcess:
            continue
    return total, alive


def drive(port, workers, seconds, payloads, identity=None, process=None, sample_seconds=0.25):
    times = {}

    def set_window():
        times["start"] = time.perf_counter()
        times["end"] = times["start"] + seconds

    barrier = threading.Barrier(workers + 1, action=set_window)

    def client(index):
        rows = []
        connection = Connection("127.0.0.1", port, timeout=2)
        barrier.wait()
        sequence = 0
        try:
            while time.perf_counter() < times["end"]:
                fixture, payload = payloads[(sequence + index) % len(payloads)]
                sample, _, finished = send(connection, payload)
                if identity is not None:
                    rows.append({
                        **identity, **sample, "client": index, "sequence": sequence, "fixture": fixture,
                        "completion_ms": (finished - times["start"]) * 1000,
                        "within_window": int(finished <= times["end"]),
                    })
                sequence += 1
        finally:
            connection.close()
        return rows

    memory = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        clients = [executor.submit(client, index) for index in range(workers)]
        if process is not None:
            psutil.cpu_percent()
        barrier.wait()
        if process is not None:
            while time.perf_counter() < times["end"]:
                now = time.perf_counter()
                rss, process_count = resident_memory(process)
                memory.append({
                    **identity, "elapsed_ms": (now - times["start"]) * 1000,
                    "rss_bytes": rss, "processes": process_count, "host_cpu_percent": psutil.cpu_percent(),
                })
                time.sleep(min(sample_seconds, max(0.0, times["end"] - time.perf_counter())))
        rows = [row for future in clients for row in future.result()]
    return rows, memory


def percentile(numbers, fraction):
    if not numbers:
        return None
    ordered = sorted(numbers)
    rank = (len(ordered) - 1) * fraction
    lower = int(rank)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (rank - lower)


def summarize_rows(identity, rows, memory, duration):
    counted = [row for row in rows if row["within_window"]]
    success = [row for row in counted if row["status"] == 200]
    latency = [row["elapsed_ms"] for row in counted]
    policy = [row["policy_ms"] for row in success if row["policy_ms"] is not None]
    return {
        **identity, "duration_seconds": duration, "completed": len(counted), "ok": len(success),
        "total_per_second": len(counted) / duration, "ok_per_second": len(success) / duration,
        "error_rate": (len(counted) - len(success)) / len(counted) if counted else None,
        "statuses": dict(Counter(str(row["status"]) for row in counted)),
        "latency_ms": {f"p{p}": percentile(latency, p / 100) for p in (50, 95, 99)},
        "policy_ms_p50": percentile(policy, 0.50),
        "peak_rss_mib": max(row["rss_bytes"] for row in memory) / (1024 ** 2),
        "tcp_connections": sum(row["tcp_connections"] for row in counted),
    }


def aggregate(trials):
    def median_present(values):
        finite = [value for value in values if value is not None]
        return statistics.median(finite) if finite else None

    tables = {}
    for mode in ("fresh", "keepalive"):
        matching = [trial for trial in trials if trial["mode"] == mode]
        rows = []
        for concurrency in sorted({trial["concurrency"] for trial in matching}):
            group = [trial for trial in matching if trial["concurrency"] == concurrency]
            row = {
                name: median_present(trial[name] for trial in group)
                for name in ("ok_per_second", "peak_rss_mib", "error_rate", "policy_ms_p50")
            }
            row["concurrency"] = concurrency
            row["latency_ms"] = {
                p: median_present(trial["latency_ms"][p] for trial in group) for p in ("p50", "p95", "p99")
            }
            rows.append(row)
        saturation = next((
            before["concurrency"]
            for before, after in zip(rows, rows[1:])
            if after["ok_per_second"] < 1.10 * before["ok_per_second"]
            and before["latency_ms"]["p95"] is not None and after["latency_ms"]["p95"] is not None
            and after["latency_ms"]["p95"] > 1.25 * before["latency_ms"]["p95"]
        ), None)
        tables[mode] = {"by_concurrency": rows, "saturation_concurrency": saturation}
    return tables


def encoded_requests(path, checkpoint):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows or not isinstance(rows, list):
        raise ValueError("the requests file must be a nonempty JSON array")
    model, _ = load_model(checkpoint)
    encoded = []
    for index, row in enumerate(rows):
        if "scene_id" in row:
            request = validate_request({"target": row["target"], "fixed": row["fixed"]})
            asked = predict(model, request)["decision"] == "request_wrist"
            if asked != row["request_wrist"]:
                raise ValueError("fixture record and checkpoint disagree on the wrist decision")
            requests = {"fixed": request}
            if asked:
                requests["wrist"] = validate_request({**request, "wrist": row["wrist"]})
        else:
            requests = {"wire": validate_request(row)}
        for stage, payload in requests.items():
            encoded.append((f"{index}:{stage}", json.dumps(payload, allow_nan=False).encode()))
    return encoded


def check_parity(port, checkpoint, payloads):
    model, identity = load_model(checkpoint)
    connection = Connection("127.0.0.1", port, timeout=2)
    decisions = Counter()
    try:
        for _, payload in payloads:
            sample, result, _ = send(connection, payload)
            direct = predict(model, json.loads(payload))
            direct["checkpoint_sha256"] = identity
            if sample["status"] != 200 or result != direct:
                raise RuntimeError(f"direct/HTTP parity failure: expected {direct}, got {result}")
            decisions[result["decision"]] += 1
    finally:
        connection.close()
    return dict(decisions)


def wait_for_metric(port, name, value, timeout=1):
    expected = f"{name} {value}"
    deadline = time.perf_counter() + timeout
    while time.perf_counter() <= deadline:
        if expected in get(port, "/metrics")[1].splitlines():
            return
        time.sleep(0.01)
    raise TimeoutError(f"did not observe {expected}")


def inject_fault(checkpoint, settings, payload, kind):
    settings = {**settings, "workers": 1, "timeout_ms": 125 if kind == "timeout" else 600}
    with local_service(checkpoint, settings, "keepalive", faults=True) as (port, parent, pid_file):
        before_metrics = get(port, "/metrics")[1]
        connection = Connection("127.0.0.1", port, timeout=2)
        if send(connection, payload)[0]["status"] != 200:
            raise RuntimeError("fault test baseline request failed")
        connection.close()
        workers_before = json.loads(pid_file.read_text(encoding="utf-8"))
        start = time.perf_counter()

        def delayed_request():
            probe = Connection("127.0.0.1", port, timeout=2)
            try:
                return send(probe, payload, {"X-GeoPolicy-Test-Delay-Ms": "450"})
            finally:
                probe.close()

        event_at = start
        with ThreadPoolExecutor(max_workers=1) as executor:
            delayed = executor.submit(delayed_request)
            wait_for_metric(port, "geopolicy_requests_inflight", 1)
            if kind == "worker_stop":
                worker = psutil.Process(workers_before[0])
                # Windows virtualenv launchers can insert a process between the runner and the service.
                if parent.pid not in {ancestor.pid for ancestor in worker.parents()}:
                    raise RuntimeError("worker PID is outside the service process")
                event_at = time.perf_counter()
                worker.kill()
            sample, _, finished = delayed.result()
        expected_status = 504 if kind == "timeout" else 503
        if sample["status"] != expected_status:
            raise RuntimeError(f"{kind} returned {sample}, expected {expected_status}")
        probes = []
        try:
            while time.perf_counter() - event_at < 5:
                probe_start = time.perf_counter()
                result, _, at = send(connection, payload)
                probes.append({
                    **result, "start_after_event_ms": (probe_start - event_at) * 1000,
                    "completion_after_event_ms": (at - event_at) * 1000,
                })
                if result["status"] == 200:
                    break
                time.sleep(0.015)
        finally:
            connection.close()
        if not probes or probes[-1]["status"] != 200:
            raise RuntimeError(f"{kind} did not recover")
        workers_after = json.loads(pid_file.read_text(encoding="utf-8"))
        if (workers_before == workers_after) != (kind == "timeout"):
            raise RuntimeError(f"unexpected worker identity after {kind}")
        after_metrics = get(port, "/metrics")[1]
        if kind == "worker_stop":
            wait_for_metric(port, "geopolicy_worker_restarts_total", 1)
            after_metrics = get(port, "/metrics")[1]
        for metric in (
            f'geopolicy_inference_requests_total{{status="{expected_status}"}} ',
            "geopolicy_inference_duration_seconds_bucket{", "geopolicy_policy_duration_seconds_total ",
        ):
            if metric not in after_metrics:
                raise RuntimeError(f"missing metric: {metric}")
    return {
        "scenario": kind, "worker_pid_before": workers_before, "worker_pid_after": workers_after,
        "timeout_ms": settings["timeout_ms"], "injected_delay_ms": 450,
        "inflight_request": {**sample, "completion_after_event_ms": (finished - event_at) * 1000},
        "recovery_ms": probes[-1]["completion_after_event_ms"], "probes": probes,
        "metrics_before": before_metrics, "metrics_after": after_metrics,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    payloads = encoded_requests(args.requests, args.checkpoint)
    started_utc = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output}")
    profile = settings[args.profile]
    trials = []
    parity = {}
    with (
        args.output.joinpath("raw_requests.csv.gz").open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as output,
        args.output.joinpath("memory.csv").open("w", newline="", encoding="utf-8") as mem,
    ):
        measurements = csv.DictWriter(output, REQUEST_FIELDS, lineterminator="\n")
        memory = csv.DictWriter(mem, MEMORY_FIELDS, lineterminator="\n")
        measurements.writeheader()
        memory.writeheader()
        for round_id in range(profile["rounds"]):
            modes = ("fresh", "keepalive") if round_id % 2 == 0 else ("keepalive", "fresh")
            for concurrency in profile["concurrencies"]:
                for mode in modes:
                    identity = {"mode": mode, "repetition": round_id, "concurrency": concurrency}
                    with local_service(args.checkpoint, settings, mode) as (port, process, _):
                        if mode not in parity:
                            parity[mode] = check_parity(port, args.checkpoint, payloads)
                        drive(port, concurrency, profile["warmup_seconds"], payloads)
                        rows, samples = drive(
                            port, concurrency, profile["test_seconds"], payloads,
                            identity, process, settings["sampling_seconds"],
                        )
                    measurements.writerows(rows)
                    memory.writerows(samples)
                    summary = summarize_rows(identity, rows, samples, profile["test_seconds"])
                    trials.append(summary)
                    print(f"{mode}, c={concurrency}, rep={round_id}: {summary['ok_per_second']:.1f} OK/s", flush=True)

    faults = [inject_fault(args.checkpoint, settings, payloads[0][1], name) for name in ("timeout", "worker_stop")]
    write_json(args.output / "failures.json", faults)
    with args.output.joinpath("metrics.txt").open("w", encoding="utf-8") as output:
        for fault in faults:
            output.write(f"# After {fault['scenario']}\n{fault['metrics_after']}\n")
    summary = {
        "schema": 1, "profile": args.profile, "transport": "HTTP/1.1 TCP loopback",
        "started_utc": started_utc, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "processor": platform.processor(), "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False), "system_memory_bytes": psutil.virtual_memory().total,
        "settings": {key: value for key, value in settings.items() if key not in {"schema", "smoke", "final"}},
        "plan": profile,
        "saturation_rule": "next tested level increases median OK/s by less than 10% and median p95 by >25%",
        "fixture_sha256": hashlib.sha256(args.requests.read_bytes()).hexdigest(),
        "checkpoint_sha256": load_model(args.checkpoint)[1], "fixture_requests": len(payloads),
        "parity": parity, "trials": trials, "aggregate": aggregate(trials),
    }
    write_json(args.output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("smoke", "final"), required=True)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/v5/service.json")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
