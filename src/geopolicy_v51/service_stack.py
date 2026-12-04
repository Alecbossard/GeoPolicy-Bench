"""Local Linux gateway and supervisor. Control arrives only over inherited stdin."""

import argparse
import asyncio
import contextlib
import json
import os
import platform
import signal
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Replica:
    index: int
    process: asyncio.subprocess.Process
    port: int


async def ready(port):
    for attempt in range(120):
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                await writer.drain()
                if (await asyncio.wait_for(reader.readline(), timeout=1)).split()[1:2] == [b"200"]:
                    return
            finally:
                writer.close()
                await writer.wait_closed()
        except (OSError, TimeoutError):
            pass
        await asyncio.sleep(0.025)
    raise RuntimeError(f"Replica did not become ready on port {port}")


async def close_writer(writer):
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()


async def pump(reader, writer):
    while chunk := await reader.read(16384):
        writer.write(chunk)
        await writer.drain()


async def unavailable(reader, writer):
    # Drain this small fixed-length inference request before closing so the
    # caller can receive the 503 during an all-replicas outage.
    try:
        async with asyncio.timeout(0.1):
            header = await reader.readuntil(b"\r\n\r\n")
            lengths = [line.split(b":", 1)[1] for line in header.split(b"\r\n")
                       if line.lower().startswith(b"content-length:")]
            if len(lengths) != 1 or not 0 <= (length := int(lengths[0])) <= 4096:
                return
            await reader.readexactly(length)
    except (OSError, EOFError, ValueError, asyncio.LimitOverrunError):
        return
    body = b'{"error":"replicas_unavailable"}'
    writer.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                 + b"Connection: close\r\nContent-Length: " + str(len(body)).encode("ascii")
                 + b"\r\n\r\n" + body)
    await writer.drain()


class Stack:
    def __init__(self, args):
        self.args = args
        self.replicas = {}
        self.next_backend = 0
        self.connections = Counter()

    async def start(self, index):
        if index in self.replicas:
            raise ValueError(f"Replica {index} is already running")
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "geopolicy_v51.service_backend",
            "--checkpoint", str(self.args.checkpoint),
            "--replica", str(index),
            "--workers", str(self.args.workers),
            "--queue-size", str(self.args.queue_size),
            "--timeout-ms", str(self.args.timeout_ms),
            stdout=asyncio.subprocess.PIPE, start_new_session=True,
        )
        try:
            port = int(await asyncio.wait_for(process.stdout.readline(), timeout=6))
            await ready(port)
        except BaseException:
            await self.terminate(process, signal.SIGKILL)
            raise
        self.replicas[index] = Replica(index, process, port)
        return process.pid

    @staticmethod
    async def terminate(process, sig):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        try:
            await asyncio.wait_for(process.wait(), timeout=3)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()

    async def stop(self, index, sig=None):
        replica = self.replicas.pop(index)
        await self.terminate(replica.process, signal.SIGKILL if sig is None else sig)
        return replica.process.pid

    async def forward(self, client_reader, client_writer):
        peer = None
        try:
            active = sorted(self.replicas)
            if not active:
                await unavailable(client_reader, client_writer)
                return
            index = active[self.next_backend % len(active)]
            self.next_backend += 1
            replica = self.replicas[index]
            dest_reader, peer = await asyncio.open_connection("127.0.0.1", replica.port)
            self.connections[index] += 1
            tasks = (
                asyncio.create_task(pump(client_reader, peer)),
                asyncio.create_task(pump(dest_reader, client_writer)),
            )
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        except OSError:
            pass
        finally:
            if peer:
                await close_writer(peer)
            await close_writer(client_writer)

    def state(self):
        return {
            "replica_pids": {index: replica.process.pid for index, replica in self.replicas.items()},
            "proxied_tcp_connections_by_replica": dict(self.connections),
        }

    async def command(self, value):
        action = value["action"]
        result = {}
        if action in ("stop", "start"):
            index = value["replica"]
            if type(index) is not int or not 0 <= index < self.args.replicas:
                raise ValueError("Replica index is outside the configured stack")
            result["replica"] = index
            operation = self.stop if action == "stop" else self.start
            result["pid"] = await operation(index)
        elif action not in ("status", "quit"):
            raise ValueError(f"Unknown control action {action}")
        return {"action": action, **result, **self.state()}


async def main_async(args):
    stack = Stack(args)
    gateway = None
    try:
        for index in range(args.replicas):
            await stack.start(index)
        gateway = await asyncio.start_server(stack.forward, args.host, 0, backlog=256)
        print(json.dumps({
            "status": "ready", "host": args.host, "port": gateway.sockets[0].getsockname()[1],
            "backend_platform": platform.platform(), "backend_python": platform.python_version(),
            "allowed_guest_logical_cpus": sorted(os.sched_getaffinity(0)),
            "backend_clock": time.get_clock_info("perf_counter").implementation,
            **stack.state(),
        }), flush=True)
        while line := await asyncio.to_thread(sys.stdin.readline):
            try:
                reply = await stack.command(json.loads(line))
            except (KeyError, ValueError, RuntimeError) as error:
                print(json.dumps({"error": str(error)}), flush=True)
                continue
            print(json.dumps(reply), flush=True)
            if reply["action"] == "quit":
                break
    finally:
        if gateway:
            gateway.close()
            await gateway.wait_closed()
        for index in list(stack.replicas):
            await stack.stop(index, signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--queue-size", type=int, required=True)
    parser.add_argument("--timeout-ms", type=int, required=True)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or min(
        args.replicas, args.workers, args.queue_size, args.timeout_ms
    ) < 1:
        parser.error("The stack requires Linux and positive replica settings")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
