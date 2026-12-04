"""Instrument the V5 inference worker stack without changing the model or API."""

import argparse
import signal
import time
from pathlib import Path
from types import SimpleNamespace

from geopolicy_v5.serve import Handler, Server, WorkerPool, interrupt, load_model


class TimedHandler(Handler):
    def do_POST(self):
        self.backend_started = time.perf_counter_ns()
        self.preprocess_ns = 0
        super().do_POST()

    def read_request(self):
        started = time.perf_counter_ns()
        try:
            return super().read_request()
        finally:
            self.preprocess_ns = time.perf_counter_ns() - started

    def send_body(self, status, body, content_type, policy=0.0):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-GeoPolicy-Replica", self.server.options.replica)
        if self.command == "POST":
            elapsed_ns = time.perf_counter_ns() - self.backend_started
            self.send_header(
                "Server-Timing",
                f"preprocess;dur={self.preprocess_ns / 1e6:.6f}, "
                f"policy;dur={policy * 1000:.6f}, backend;dur={elapsed_ns / 1e6:.6f}",
            )
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


class TimedServer(Server):
    def __init__(self, args, pool, model_id):
        # The base implementation initializes and binds a standard HTTPServer.
        super().__init__(args, pool, model_id)
        self.RequestHandlerClass = TimedHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replica", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--queue-size", type=int, required=True)
    parser.add_argument("--timeout-ms", type=int, required=True)
    args = parser.parse_args()
    if min(args.workers, args.queue_size, args.timeout_ms) < 1:
        parser.error("workers, queue size and timeout must be positive")
    options = SimpleNamespace(
        **vars(args), host="127.0.0.1", port=0, connection="keepalive", fault_test=False,
    )
    model, model_id = load_model(args.checkpoint)
    pool = WorkerPool(model, options.workers, options.queue_size, None)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        with TimedServer(options, pool, model_id) as httpd:
            print(httpd.server_port, flush=True)
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pool.close()


if __name__ == "__main__":
    main()
