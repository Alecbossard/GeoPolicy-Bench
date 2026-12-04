"""Run a closed local V5.1 stack with an open-loop, external HTTP client process."""

import argparse
import asyncio
from collections import Counter, deque
import contextlib
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time

from geopolicy_v5.serve import load_model, predict, validate_request


ROOT = Path(__file__).resolve().parents[2]
CLOCK = time.perf_counter
FIELDS = (
    "phase", "repeat", "replicas", "rate", "sequence", "fixture", "scheduled_ms",
    "started_ms", "sent_ms", "completed_ms", "status", "error_kind", "error_detail", "replica",
    "preprocess_ms", "policy_ms", "backend_ms",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def fixtures(path, checkpoint):
    model, identity = load_model(checkpoint)
    result = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        packet = validate_request({key: row[key] for key in ("fixed", "target")})
        initial = predict(model, packet)
        if (initial["decision"] == "request_wrist") != row["request_wrist"]:
            raise ValueError(f"V5 fixture decision drift for scene {row['scene_id']}")
        pairs = [(packet, initial)]
        if row["request_wrist"]:
            full = validate_request({**packet, "wrist": row["wrist"]})
            pairs.append((full, predict(model, full)))
        for index, (request, output) in enumerate(pairs):
            request_id = f"{row['scene_id']}:{'wrist' if index else 'fixed'}"
            payload = json.dumps(request, separators=(",", ":"), allow_nan=False).encode("ascii")
            result.append((request_id, payload, {**output, "checkpoint_sha256": identity}))
    if not result:
        raise ValueError("No frozen V5 service fixtures")
    return result


class BadResponse(ValueError):
    """The peer replied with an unexpected HTTP frame."""


class HTTP:
    def __init__(self, host, port, timeout):
        self.target = host, port
        self.timeout = timeout
        self.reader = self.writer = None
        self.host_header = host.encode("ascii")

    async def close(self):
        if self.writer:
            self.writer.close()
            with contextlib.suppress(OSError):
                await self.writer.wait_closed()
        self.reader = self.writer = None

    async def post(self, payload):
        started, sent = CLOCK(), None
        try:
            async with asyncio.timeout(self.timeout):
                if not self.writer:
                    self.reader, self.writer = await asyncio.open_connection(*self.target)
                prefix = (
                    b"POST /v1/infer HTTP/1.1\r\nHost: " + self.host_header
                    + b"\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(payload)).encode("ascii") + b"\r\nConnection: keep-alive\r\n\r\n"
                )
                sent = CLOCK()
                self.writer.write(prefix + payload)
                await self.writer.drain()
                header = await self.reader.readuntil(b"\r\n\r\n")
                status_line, *lines = header.strip().split(b"\r\n")
                version, status_code, *_ = status_line.split(b" ", 2)
                if not version.startswith(b"HTTP/"):
                    raise BadResponse("invalid status line")
                status = int(status_code)
                headers = dict((key.lower().strip(), value.strip())
                               for key, value in (line.split(b":", 1) for line in lines))
                size = int(headers[b"content-length"])
                if not 0 <= size <= 8192:
                    raise BadResponse("response exceeded payload limit")
                body = await self.reader.readexactly(size)
                completed = CLOCK()
                timing = {
                    name.decode("ascii"): float(value)
                    for name, value in (
                        element.strip().split(b";dur=", 1)
                        for element in headers.get(b"server-timing", b"").split(b",") if element
                    )
                }
                replica = headers.get(b"x-geopolicy-replica", b"").decode("ascii")
                if status == 200 and (
                    not replica or not {"preprocess", "policy", "backend"} <= timing.keys()
                ):
                    raise BadResponse("successful response lacked backend timings or replica identity")
                if headers.get(b"connection", b"").lower() == b"close":
                    await self.close()
                error_kind, detail = "", ""
                if status != 200:
                    error_kind = "http"
                    detail = json.loads(body).get("error", f"HTTP_{status}")
                return {
                    "started": started, "sent": sent, "completed": completed, "status": status,
                    "error_kind": error_kind, "error_detail": detail, "replica": replica,
                    "preprocess_ms": timing.get("preprocess"), "policy_ms": timing.get("policy"),
                    "backend_ms": timing.get("backend"), "body": body,
                }
        except (OSError, EOFError) as error:
            kind = "network"
            code = getattr(error, "winerror", None) or getattr(error, "errno", None)
            label = f"{type(error).__name__}:{code}" if code else type(error).__name__
        except (ValueError, KeyError, asyncio.LimitOverrunError) as error:
            kind, label = "protocol", type(error).__name__
        completed = CLOCK()
        await self.close()
        return {
            "started": started, "sent": sent, "completed": completed, "status": 0,
            "error_kind": kind, "error_detail": label,
        }


def timestamp_ms(at, start):
    return (at - start) * 1000 if at is not None else None


@contextlib.asynccontextmanager
async def persistent_pool(target, concurrency, timeout):
    connections = [HTTP(*target, timeout) for _ in range(concurrency)]
    try:
        yield connections
    finally:
        await asyncio.gather(*(connection.close() for connection in connections))


async def drive(connections, payloads, rate, window, lag_ms, fault=None):
    """Offer a fixed schedule; retain client drops rather than hiding them by pacing on responses."""
    idle = deque(range(len(connections)))
    start = CLOCK() + 0.025
    offered = round(rate * window)
    rows = [None] * offered
    active = set()

    async def request(slot, index, scheduled, name, payload):
        try:
            sample = await connections[slot].post(payload)
            sample.pop("body", None)
            for field in ("started", "sent", "completed"):
                sample[f"{field}_ms"] = timestamp_ms(sample.pop(field), start)
            rows[index] = {
                "sequence": index, "fixture": name, "scheduled_ms": timestamp_ms(scheduled, start),
                **sample,
            }
        finally:
            idle.append(slot)

    background = asyncio.create_task(fault(start)) if fault else None
    try:
        for index in range(offered):
            scheduled = start + index / rate
            delay = scheduled - CLOCK()
            if delay > 0:
                await asyncio.sleep(delay)
            current = CLOCK()
            name, payload, _ = payloads[index % len(payloads)]
            reason = None
            if (current - scheduled) * 1000 > lag_ms:
                reason = "schedule_lag"
            elif not idle:
                reason = "concurrency_limit"
            if reason:
                rows[index] = {
                    "sequence": index, "fixture": name, "scheduled_ms": timestamp_ms(scheduled, start),
                    "completed_ms": timestamp_ms(current, start), "status": 0,
                    "error_kind": "client_drop", "error_detail": reason,
                }
            else:
                task = asyncio.create_task(request(idle.popleft(), index, scheduled, name, payload))
                active.add(task)
        if active:
            await asyncio.gather(*active)
        incident = await background if background else None
        return rows, incident
    finally:
        if background and not background.done():
            background.cancel()
            await asyncio.gather(background, return_exceptions=True)
        for task in active:
            if not task.done():
                task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)


def percentile(numbers, fraction):
    numbers = sorted(numbers)
    if not numbers:
        return None
    index = (len(numbers) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return numbers[lo] + (index - lo) * (numbers[hi] - numbers[lo])


def quantiles(numbers):
    numbers = list(numbers)
    return {f"p{p}": percentile(numbers, p / 100) for p in (50, 95, 99)}


def summarize(rows, window):
    successes = [row for row in rows if row["status"] == 200]
    # Goodput is successful completion inside the window; late cohort completions remain visible.
    in_window = [row for row in successes if row["completed_ms"] <= window * 1000]
    sent = sum(row.get("sent_ms") is not None for row in rows)
    sent_in_window = sum(row["sent_ms"] <= window * 1000 for row in rows if row.get("sent_ms") is not None)
    attempted = sum(row.get("started_ms") is not None for row in rows)
    eligible = [row for row in successes if row.get("backend_ms") is not None]
    error_codes = Counter(
        f"{row['error_kind']}:{row['status']}:{row['error_detail']}"
        for row in rows if row["status"] != 200
    )
    return {
        "offered": len(rows), "attempted": attempted, "sent": sent, "sent_in_window": sent_in_window,
        "success_in_window": len(in_window), "success_cohort": len(successes),
        "offered_rps": len(rows) / window, "sent_rps": sent_in_window / window,
        "goodput_rps": len(in_window) / window,
        "failed_fraction_of_offered": (len(rows) - len(successes)) / len(rows),
        "client_drops": sum(row["error_kind"] == "client_drop" for row in rows),
        "network_errors": sum(row["error_kind"] == "network" for row in rows),
        "http_errors": sum(row["error_kind"] == "http" for row in rows),
        "protocol_errors": sum(row["error_kind"] == "protocol" for row in rows),
        "error_detail_counts": dict(sorted(error_codes.items())),
        "served_by_replica": dict(sorted(Counter(row["replica"] for row in in_window).items())),
        "attempt_lag_ms": quantiles(
            row["started_ms"] - row["scheduled_ms"] for row in rows if row.get("started_ms") is not None
        ),
        "success_scheduled_latency_ms": quantiles(
            row["completed_ms"] - row["scheduled_ms"] for row in successes
        ),
        "success_http_ms": quantiles(row["completed_ms"] - row["started_ms"] for row in successes),
        "success_preprocess_ms": quantiles(row["preprocess_ms"] for row in eligible),
        "success_policy_ms": quantiles(row["policy_ms"] for row in eligible),
        "success_backend_ms": quantiles(row["backend_ms"] for row in eligible),
        "success_backend_rest_ms": quantiles(
            row["backend_ms"] - row["preprocess_ms"] - row["policy_ms"] for row in eligible
        ),
        "success_outside_backend_ms": quantiles(
            row["completed_ms"] - row["started_ms"] - row["backend_ms"] for row in eligible
        ),
    }


class Cluster:
    def __init__(self, args, settings, replicas, host):
        self.args, self.settings, self.replicas, self.host = args, settings, replicas, host
        self.process = None

    async def receive(self):
        line = await asyncio.wait_for(self.process.stdout.readline(), timeout=12)
        if not line:
            raise RuntimeError("Local stack terminated without replying")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"Stack control error: {reply['error']}")
        return reply

    async def command(self, action, **data):
        line = json.dumps({"action": action, **data}).encode("ascii") + b"\n"
        self.process.stdin.write(line)
        await self.process.stdin.drain()
        return await self.receive()

    async def __aenter__(self):
        args, cfg = self.args, self.settings
        prefix = (
            ["wsl.exe", "--distribution", args.distribution, "--cd", str(ROOT), "--exec",
             "env", "PYTHONPATH=src", "PYTHONDONTWRITEBYTECODE=1", "python3"]
            if args.topology == "wsl" else [sys.executable]
        )
        self.process = await asyncio.create_subprocess_exec(
            *prefix, "-m", "geopolicy_v51.service_stack", "--host", self.host,
            "--replicas", str(self.replicas), "--checkpoint", args.checkpoint.relative_to(ROOT).as_posix(),
            "--workers", str(cfg["workers_per_replica"]), "--queue-size", str(cfg["server_queue_size"]),
            "--timeout-ms", str(cfg["server_timeout_ms"]), cwd=ROOT,
            env={**os.environ, "PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        try:
            self.ready = await self.receive()
            if self.ready["status"] != "ready":
                raise RuntimeError("Stack did not report readiness")
            self.target = self.host, self.ready["port"]
            return self
        except BaseException:
            await self.close()
            raise

    async def close(self):
        if not self.process or self.process.returncode is not None:
            return
        try:
            await self.command("quit")
            await asyncio.wait_for(self.process.wait(), timeout=8)
        except (OSError, RuntimeError, TimeoutError):
            # EOF also closes an otherwise healthy guest stack and its private children.
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=8)
            except TimeoutError:
                self.process.terminate()
                await self.process.wait()

    async def __aexit__(self, *_):
        await self.close()


async def parity(cluster, inputs, timeout):
    counts = Counter()
    for name, payload, expected in inputs:
        reached = set()
        for attempt in range(cluster.replicas):
            client = HTTP(*cluster.target, timeout)
            try:
                response = await client.post(payload)
            finally:
                await client.close()
            if response["status"] != 200 or json.loads(response["body"]) != expected:
                raise RuntimeError(f"HTTP parity failed for {name}: {response}")
            reached.add(response["replica"])
            counts[expected["decision"]] += 1
        if reached != {str(index) for index in range(cluster.replicas)}:
            raise RuntimeError(f"Parity did not reach all replicas for {name}")
    return {"responses": sum(counts.values()), "decision_counts": dict(sorted(counts.items()))}


async def inject(cluster, profile, timeout, payload, start):
    await asyncio.sleep(max(0, start + profile["stop_at_s"] - CLOCK()))
    stop_requested_ms = timestamp_ms(CLOCK(), start)
    stopped = await cluster.command("stop", replica=0)
    stop_confirmed_ms = timestamp_ms(CLOCK(), start)
    await asyncio.sleep(profile["restart_delay_s"])
    start_requested_ms = timestamp_ms(CLOCK(), start)
    restarted = await cluster.command("start", replica=0)
    ready_ms = timestamp_ms(CLOCK(), start)
    if restarted["pid"] == stopped["pid"]:
        raise RuntimeError("Fault test did not replace the replica process")
    probe = None
    # Open a bounded number of new connections so sticky healthy clients cannot mask
    # whether the replaced replica can accept fresh requests through the gateway.
    for attempt in range(cluster.replicas + 2):
        client = HTTP(*cluster.target, timeout)
        try:
            reply = await client.post(payload)
        finally:
            await client.close()
        if reply["status"] == 200 and reply["replica"] == "0":
            probe = timestamp_ms(reply["completed"], start)
            break
    if probe is None:
        raise RuntimeError("Restarted replica never served a successful gateway probe")
    return {
        "stop_requested_ms": stop_requested_ms, "stop_confirmed_ms": stop_confirmed_ms,
        "restart_requested_ms": start_requested_ms, "restart_ready_ms": ready_ms,
        "first_replaced_replica_200_probe_ms": probe,
        "old_pid": stopped["pid"], "new_pid": restarted["pid"],
        "gateway_probe_attempts": attempt + 1,
    }


def incident_effect(rows, incident):
    stop = incident["stop_requested_ms"]
    ready = incident["restart_ready_ms"]
    between = [row for row in rows if stop <= row["scheduled_ms"] < ready]
    good_after = [row["completed_ms"] for row in rows
                  if row["status"] == 200 and row.get("sent_ms", -1) >= stop]
    after = [row for row in rows if ready <= row["scheduled_ms"] < ready + 1000]
    before = [row for row in rows if stop - 1000 <= row["scheduled_ms"] < stop]
    return {
        **incident, "offered_while_restarting": len(between),
        "errors_while_restarting": sum(row["status"] != 200 for row in between),
        "success_while_restarting": sum(row["status"] == 200 for row in between),
        "success_one_second_before": sum(row["status"] == 200 for row in before),
        "success_one_second_after_ready": sum(row["status"] == 200 for row in after),
        "first_200_from_load_since_stop_request_ms": min(good_after) - stop if good_after else None,
        "replacement_200_since_stop_request_ms": incident["first_replaced_replica_200_probe_ms"] - stop,
    }


def ordered_trial_plan(deployments, rates, rounds):
    for index in range(rounds):
        order = deployments if index % 2 == 0 else list(reversed(deployments))
        levels = rates if index % 2 == 0 else list(reversed(rates))
        for rate in levels:
            for replicas in order:
                yield index, replicas, rate


def combine(trials, threshold):
    result = {}
    for replicas in sorted({trial["replicas"] for trial in trials}):
        rows = []
        subset = [trial for trial in trials if trial["replicas"] == replicas]
        for rate in sorted({trial["rate"] for trial in subset}):
            group = [trial for trial in subset if trial["rate"] == rate]

            def spread(values):
                values = [value for value in values if value is not None]
                return ({"median": median(values), "min": min(values), "max": max(values)}
                        if values else {"median": None, "min": None, "max": None})

            passed = all(
                t["failed_fraction_of_offered"] <= threshold["maximum_failed_fraction_of_offered"]
                and t["goodput_rps"] >= rate * threshold["minimum_goodput_fraction_of_offered"]
                and t["success_http_ms"]["p95"] is not None
                and t["success_http_ms"]["p95"] <= threshold["maximum_success_p95_ms"]
                for t in group
            )
            rows.append({
                "target_rps": rate, "repeats": len(group),
                **{field: spread(t[field] for t in group) for field in
                   ("sent_rps", "goodput_rps", "failed_fraction_of_offered", "network_errors",
                    "http_errors", "client_drops", "protocol_errors")},
                "success_http_ms": {p: spread(t["success_http_ms"][p] for t in group)
                                    for p in ("p50", "p95", "p99")},
                "success_scheduled_p95_ms": spread(t["success_scheduled_latency_ms"]["p95"] for t in group),
                "success_timing_p50_ms": {
                    field: spread(t[field]["p50"] for t in group) for field in (
                        "success_preprocess_ms", "success_policy_ms", "success_backend_rest_ms",
                        "success_outside_backend_ms",
                    )
                },
                "passes_sustained_rule_all_repeats": passed,
            })
        result[str(replicas)] = {
            "by_offered_rate": rows,
            "highest_tested_offered_rps_passing_rule": max(
                (row["target_rps"] for row in rows if row["passes_sustained_rule_all_repeats"]),
                default=None,
            ),
        }
    return result


def topology(args):
    if args.topology == "local":
        return "127.0.0.1", "single Linux host, two processes over host-loopback"
    output = subprocess.check_output(
        ["wsl.exe", "--distribution", args.distribution, "--exec", "hostname", "-I"],
        text=True,
    )
    candidates = [ipaddress.ip_address(part) for part in output.split()]
    address = next(
        (str(ip) for ip in candidates if ip.version == 4 and ip.is_private and not ip.is_loopback), None
    )
    if not address:
        raise RuntimeError("WSL guest did not report a private IPv4 address")
    mode = subprocess.check_output(
        ["wsl.exe", "--distribution", args.distribution, "--exec", "wslinfo", "--networking-mode"],
        text=True,
    ).strip()
    return address, f"Windows host client to WSL2 guest private IPv4, WSL networking mode {mode}"


async def run(args):
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    profile = settings[args.profile]
    inputs = fixtures(args.fixtures, args.checkpoint)
    host, description = topology(args)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output}")
    source_paths = (
        "src/geopolicy_v5/selector.py", "src/geopolicy_v5/serve.py",
        "src/geopolicy_v51/service_backend.py", "src/geopolicy_v51/service_stack.py",
        "scripts/v51/service_bench.py",
    )
    deployments = settings["replicas"]
    manifest = {
        "schema": 1, "profile": args.profile, "plan_frozen_utc": datetime.now(timezone.utc).isoformat(),
        "settings": settings, "source_lf_sha256": {name: text_sha(ROOT / name) for name in source_paths},
        "checkpoint_sha256": sha(args.checkpoint), "fixtures_sha256": sha(args.fixtures),
        "settings_lf_sha256": text_sha(args.settings), "wire_fixtures": len(inputs),
        "physical_hosts": 1, "topology": description, "client_platform": platform.platform(),
        "client_python": platform.python_version(), "client_logical_cpus": os.cpu_count(),
        "traffic_gateway": "sticky round robin on persistent TCP connection, no application retry",
        "load_schedule": "fixed rate, finite socket concurrency, no response-driven replacement arrivals",
    }
    write_json(args.output / "protocol.json", manifest)
    trials, faults, parity_checks = [], [], {}
    labels = {"parity": parity_checks, "trials": trials, "faults": faults}
    raw = args.output / "requests.csv.gz"
    options = {
        "concurrency": settings["concurrency_limit"], "timeout": settings["client_http_timeout_s"],
    }
    lag_ms = settings["maximum_schedule_lag_ms"]
    with raw.open("wb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        for index, replicas, rate in ordered_trial_plan(deployments, profile["rates"], profile["rounds"]):
            async with Cluster(args, settings, replicas, host) as cluster:
                if replicas not in parity_checks:
                    parity_checks[replicas] = await parity(cluster, inputs, options["timeout"])
                async with persistent_pool(cluster.target, **options) as pool:
                    await drive(pool, inputs, rate, profile["warmup_s"], lag_ms)
                    baseline = await cluster.command("status")
                    rows, _ = await drive(pool, inputs, rate, profile["window_s"], lag_ms)
                after = await cluster.command("status")
                identity = {"phase": "steady", "repeat": index, "replicas": replicas, "rate": rate}
                writer.writerows({**identity, **row} for row in rows)
                sample = summarize(rows, profile["window_s"])
                trials.append({**identity, **sample, "stack_ready": cluster.ready,
                               "before": baseline, "after": after})
                print(f"steady rep={index + 1} replicas={replicas} offer={rate}: "
                      f"{sample['goodput_rps']:.1f} OK/s, {100*sample['failed_fraction_of_offered']:.2f}% error",
                      flush=True)
        for index, replicas, rate in ordered_trial_plan(
            deployments, [profile["fault_rate"]], profile["fault_rounds"]
        ):
            async with Cluster(args, settings, replicas, host) as cluster:
                async with persistent_pool(cluster.target, **options) as pool:
                    await drive(pool, inputs, rate, profile["warmup_s"], lag_ms)
                    baseline = await cluster.command("status")

                    async def fault(start):
                        return await inject(cluster, profile, options["timeout"], inputs[0][1], start)

                    rows, event = await drive(pool, inputs, rate, profile["fault_window_s"], lag_ms, fault)
                identity = {"phase": "fault", "repeat": index, "replicas": replicas, "rate": rate}
                writer.writerows({**identity, **row} for row in rows)
                details = incident_effect(rows, event)
                faults.append({**identity, **summarize(rows, profile["fault_window_s"]),
                               "incident": details, "before": baseline,
                               "after": await cluster.command("status")})
                print(f"fault rep={index + 1} replicas={replicas}: "
                      f"replaced 200 at {details['replacement_200_since_stop_request_ms']:.1f} ms",
                      flush=True)
    write_json(args.output / "summary.json", {
        **labels, "aggregate": combine(trials, settings["sustained_threshold"]),
        "completion_utc": datetime.now(timezone.utc).isoformat(), "raw_requests_sha256": sha(raw),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "final"), required=True)
    parser.add_argument("--topology", choices=("wsl", "local"),
                        default="wsl" if os.name == "nt" else "local")
    parser.add_argument("--distribution", default="Ubuntu")
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/v51/service.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results/v5/sequential/selector_seed0.json")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "results/v5/sequential/fixtures.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
