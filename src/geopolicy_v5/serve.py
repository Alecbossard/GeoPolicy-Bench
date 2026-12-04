"""HTTP inference for the V5 view-selection and two-view target policy."""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import queue
import signal
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from geopolicy_v5 import selector


MAX_BODY = 4096
HISTOGRAM_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1)


def load_model(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    model = json.loads(raw)
    if not isinstance(model, dict) or model.get("schema") != 1:
        raise ValueError("load a V5 selector checkpoint with schema 1")
    values = model.get("q")
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError("expected a 4×4×2 Q table")
    for row in values:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("expected a 4×4×2 Q table")
        for pair in row:
            if not isinstance(pair, list) or len(pair) != 2 or not all(
                type(value) in (float, int) and abs(value) <= 1e6 for value in pair
            ):
                raise ValueError("expected a 4×4×2 finite Q table")
    return model, hashlib.sha256(raw).hexdigest()


def validate_request(value: Any) -> dict:
    if not isinstance(value, dict) or set(value) - {"target", "fixed", "wrist"}:
        raise ValueError("expected target, fixed and optional wrist")
    target = value.get("target")
    if type(target) is not int or target not in (0, 1):
        raise ValueError("target must be the candidate index 0 or 1")
    for view in (value.get("fixed"), value.get("wrist")):
        if view is None:
            continue
        if not isinstance(view, list) or len(view) != 2:
            raise ValueError("a view needs exactly two ordered candidates")
        for candidate in view:
            if not isinstance(candidate, dict) or set(candidate) != {"pixels", "xyz"}:
                raise ValueError("a candidate needs pixels and xyz")
            pixels = candidate["pixels"]
            xyz = candidate["xyz"]
            if type(pixels) is not int or not 0 <= pixels <= 100_000_000:
                raise ValueError("pixels must be a nonnegative integer")
            if pixels == 0 and xyz is None:
                continue
            if pixels == 0 or not isinstance(xyz, list) or len(xyz) != 3 or not all(
                type(coordinate) in (float, int) and abs(coordinate) <= 100 for coordinate in xyz
            ):
                raise ValueError("xyz must be null for no pixels or a finite three-dimensional point")
    if value.get("fixed") is None:
        raise ValueError("fixed is required")
    return value


def predict(model: dict, request: dict) -> dict:
    fixed, wrist, target = request["fixed"], request.get("wrist"), request["target"]
    if wrist is None and selector.action(model, fixed, target):
        return {"decision": "request_wrist", "target": target, "xyz": None}
    xyz = selector.fuse(fixed, wrist, target)
    return {"decision": "act", "target": target, "xyz": xyz}


class Metrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.statuses: Counter = Counter()
        self.buckets: Counter = Counter()
        self.restarts = 0
        self.inflight = 0
        self.latency_sum = 0.0
        self.policy_seconds = 0.0

    def observe(self, status: int, elapsed: float, policy: float) -> None:
        with self.lock:
            self.statuses[status] += 1
            self.latency_sum += elapsed
            self.policy_seconds += policy
            self.buckets[next((bound for bound in HISTOGRAM_BUCKETS if elapsed <= bound), math.inf)] += 1

    def render(self, work_queue: int, workers_up: int) -> str:
        with self.lock:
            lines = ["# TYPE geopolicy_inference_requests_total counter"]
            lines.extend(
                f'geopolicy_inference_requests_total{{status="{status}"}} {count}'
                for status, count in sorted(self.statuses.items())
            )
            lines.append("# TYPE geopolicy_inference_duration_seconds histogram")
            count = 0
            for bound in (*HISTOGRAM_BUCKETS, math.inf):
                count += self.buckets[bound]
                label = "+Inf" if math.isinf(bound) else str(bound)
                lines.append(f'geopolicy_inference_duration_seconds_bucket{{le="{label}"}} {count}')
            lines.extend([
                f"geopolicy_inference_duration_seconds_count {count}",
                f"geopolicy_inference_duration_seconds_sum {self.latency_sum}",
                "# TYPE geopolicy_worker_restarts_total counter",
                f"geopolicy_worker_restarts_total {self.restarts}",
                "# TYPE geopolicy_workers_up gauge",
                f"geopolicy_workers_up {workers_up}",
                "# TYPE geopolicy_requests_queued gauge",
                f"geopolicy_requests_queued {work_queue}",
                "# TYPE geopolicy_requests_inflight gauge",
                f"geopolicy_requests_inflight {self.inflight}",
                "# TYPE geopolicy_policy_duration_seconds_total counter",
                f"geopolicy_policy_duration_seconds_total {self.policy_seconds}",
            ])
        return "\n".join(lines) + "\n"


@dataclass
class Job:
    payload: dict
    deadline: float
    delay: float
    done: threading.Event = field(default_factory=threading.Event)
    status: int = 503
    response: dict = field(default_factory=lambda: {"error": "worker_unavailable"})
    policy_seconds: float = 0.0


def run_worker(conn, model: dict) -> None:
    with conn:
        conn.send(("ready",))
        while True:
            try:
                request, delay = conn.recv()
            except EOFError:
                return
            if delay:
                time.sleep(delay)
            started = time.perf_counter()
            response = predict(model, request)
            conn.send((response, time.perf_counter() - started))


class WorkerPool:
    def __init__(self, model: dict, workers: int, queue_size: int, pid_file: Path | None) -> None:
        self.model = model
        self.work: queue.Queue[Job] = queue.Queue(maxsize=queue_size)
        self.metrics = Metrics()
        self.context = multiprocessing.get_context("spawn")
        self.stop = threading.Event()
        self.ready: set[int] = set()
        self.pid_file = pid_file
        self.lock = threading.Lock()
        self.threads = [
            threading.Thread(target=self.supervise, name=f"policy-{index}", daemon=True)
            for index in range(workers)
        ]
        for thread in self.threads:
            thread.start()

    def update_ready(self, pid: int, up: bool) -> None:
        with self.lock:
            if up:
                self.ready.add(pid)
            else:
                self.ready.discard(pid)
            if self.pid_file:
                temp = self.pid_file.with_suffix(".tmp")
                temp.write_text(json.dumps(sorted(self.ready)), encoding="utf-8")
                temp.replace(self.pid_file)

    def workers_up(self) -> int:
        with self.lock:
            return len(self.ready)

    def supervise(self) -> None:
        first = True
        while not self.stop.is_set():
            conn, peer = self.context.Pipe()
            process = self.context.Process(target=run_worker, args=(peer, self.model), daemon=True)
            process.start()
            peer.close()
            try:
                if not conn.poll(5) or conn.recv() != ("ready",):
                    raise OSError("worker startup failed")
                self.update_ready(process.pid, True)
                if not first:
                    with self.metrics.lock:
                        self.metrics.restarts += 1
                first = False
                while not self.stop.is_set() and process.is_alive():
                    try:
                        job = self.work.get(timeout=0.025)
                    except queue.Empty:
                        continue
                    self.execute_job(conn, process, job)
            except (OSError, EOFError):
                pass
            finally:
                conn.close()
                self.update_ready(process.pid, False)
                if process.is_alive():
                    process.terminate()
                process.join()
                process.close()
            self.stop.wait(0.02)

    def execute_job(self, conn, process, job: Job) -> None:
        with self.metrics.lock:
            self.metrics.inflight += 1
        try:
            if job.deadline <= time.monotonic():
                job.status, job.response = 504, {"error": "inference_timeout"}
                return
            conn.send((job.payload, job.delay))
            while not self.stop.is_set() and process.is_alive():
                if conn.poll(0.02):
                    job.response, job.policy_seconds = conn.recv()
                    job.status = 200
                    break
        except (OSError, EOFError):
            pass
        finally:
            with self.metrics.lock:
                self.metrics.inflight -= 1
            self.work.task_done()
            job.done.set()

    def infer(self, payload: dict, timeout: float, delay: float) -> tuple[int, dict, float]:
        if not self.workers_up():
            return 503, {"error": "worker_unavailable"}, 0.0
        job = Job(payload, time.monotonic() + timeout, delay)
        try:
            self.work.put_nowait(job)
        except queue.Full:
            return 503, {"error": "queue_full"}, 0.0
        if not job.done.wait(max(0.0, job.deadline - time.monotonic())):
            return 504, {"error": "inference_timeout"}, 0.0
        return job.status, job.response, job.policy_seconds

    def close(self) -> None:
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=6)


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, args: argparse.Namespace, pool: WorkerPool, model_id: str) -> None:
        self.options = args
        self.pool = pool
        self.model_id = model_id
        super().__init__((args.host, args.port), Handler)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 5

    def log_message(self, format, *args) -> None:
        # Benchmarks use structured counters and client traces.
        return

    def send_body(self, status: int, body: bytes, content_type: str, policy: float = 0.0) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if policy:
            self.send_header("Server-Timing", f"policy;dur={policy * 1000:.6f}")
        if self.close_connection or self.server.options.connection == "fresh":
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, payload: dict, policy: float = 0.0) -> None:
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_body(status, body, "application/json", policy)

    def do_GET(self) -> None:
        pool = self.server.pool
        if self.path == "/healthz":
            workers = pool.workers_up()
            is_ready = workers == self.server.options.workers
            self.send_json(200 if is_ready else 503, {"ready": is_ready, "workers": workers})
        elif self.path == "/metrics":
            result = pool.metrics.render(pool.work.qsize(), pool.workers_up())
            self.send_body(200, result.encode(), "text/plain; version=0.0.4; charset=utf-8")
        else:
            self.send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/v1/infer":
            self.close_connection = True
            self.send_json(404, {"error": "not_found"})
            return
        started = time.perf_counter()
        policy = 0.0
        try:
            payload, delay = self.read_request()
        except (ValueError, UnicodeError, TimeoutError) as error:
            self.close_connection = True
            status, response = 400, {"error": "invalid_request", "message": str(error)}
        else:
            status, response, policy = self.server.pool.infer(
                payload, self.server.options.timeout_ms / 1000, delay
            )
            if status == HTTPStatus.OK:
                response["checkpoint_sha256"] = self.server.model_id
        self.server.pool.metrics.observe(status, time.perf_counter() - started, policy)
        self.send_json(status, response, policy)

    def read_request(self) -> tuple[dict, float]:
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
            raise ValueError("provide a single Content-Length")
        size = int(lengths[0])
        if not 0 < size <= MAX_BODY:
            raise ValueError(f"request must contain at most {MAX_BODY} bytes")
        if self.headers.get_content_type() != "application/json":
            raise ValueError("expected application/json")
        delay = 0
        if self.server.options.fault_test:
            delay = int(self.headers.get("X-GeoPolicy-Test-Delay-Ms", "0"))
            if not 0 <= delay <= 2000:
                raise ValueError("test delay must be between 0 and 2000 ms")
        try:
            payload = json.loads(self.rfile.read(size))
        except (json.JSONDecodeError, RecursionError):
            raise ValueError("malformed JSON") from None
        return validate_request(payload), delay / 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--queue-size", type=int, default=128)
    parser.add_argument("--timeout-ms", type=int, default=250)
    parser.add_argument("--connection", choices=("fresh", "keepalive"), default="keepalive")
    parser.add_argument("--fault-test", action="store_true")
    parser.add_argument("--pid-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.workers, args.queue_size, args.timeout_ms) < 1:
        parser.error("workers, queue size and timeout must be positive")
    if args.fault_test and args.host != "127.0.0.1":
        parser.error("fault injection requires the service to bind to 127.0.0.1")
    model, model_id = load_model(args.checkpoint)
    signal.signal(signal.SIGTERM, interrupt)
    pool = WorkerPool(model, args.workers, args.queue_size, args.pid_file)
    try:
        with Server(args, pool, model_id) as httpd:
            print(f"GeoPolicy V5 inference listening on {args.host}:{httpd.server_port}", flush=True)
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pool.close()


def interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    main()
