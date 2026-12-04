import asyncio
from types import SimpleNamespace

import pytest

from geopolicy_v51.service_stack import Stack
from scripts.v51.service_bench import HTTP, drive, ordered_trial_plan, summarize


def test_outage_without_replicas_is_an_http_503():
    async def case():
        stack = Stack(SimpleNamespace())
        server = await asyncio.start_server(stack.forward, "127.0.0.1", 0)
        async with server:
            conn = HTTP("127.0.0.1", server.sockets[0].getsockname()[1], 0.75)
            try:
                result = await conn.post(b"{}")
            finally:
                await conn.close()
        assert result["sent"] is not None
        assert result["status"] == 503
        assert result["error_kind"] == "http"
        assert result["error_detail"] == "replicas_unavailable"

    asyncio.run(case())


def test_open_loop_retains_client_saturation_as_failed_offers(monkeypatch):
    async def slow_post(self, payload):
        from scripts.v51.service_bench import CLOCK

        start = CLOCK()
        await asyncio.sleep(0.018)
        return {
            "started": start, "sent": start, "completed": CLOCK(), "status": 200,
            "error_kind": "", "error_detail": "", "replica": "0",
            "backend_ms": 1.0, "preprocess_ms": 0.1, "policy_ms": 0.02,
        }

    monkeypatch.setattr(HTTP, "post", slow_post)
    rows, _ = asyncio.run(drive([HTTP("127.0.0.1", 1, 0.75)], [("fixture", b"{}", {})],
                               1000, 0.04, 1000))
    summary = summarize(rows, 0.04)
    assert [row["sequence"] for row in rows] == list(range(40))
    assert 1 <= summary["sent"] < summary["offered"]
    assert summary["client_drops"] == 40 - summary["sent"]
    assert summary["http_errors"] == summary["network_errors"] == 0


def test_goodput_and_success_latency_use_different_explicit_cohorts():
    good = {
        "status": 200, "error_kind": "", "error_detail": "", "started_ms": 70, "sent_ms": 71,
        "scheduled_ms": 60, "completed_ms": 85, "replica": "0",
        "backend_ms": 1.5, "preprocess_ms": 0.4, "policy_ms": 0.1,
    }
    late = {**good, "completed_ms": 125}
    broken = {**late, "status": 503, "error_kind": "http", "error_detail": "replicas_unavailable"}
    result = summarize([good, late, broken], 0.1)
    assert result["success_in_window"] == 1
    assert result["success_cohort"] == 2
    assert result["goodput_rps"] == 10
    assert result["success_http_ms"]["p50"] == 35
    assert result["success_outside_backend_ms"]["p50"] == 33.5
    assert result["failed_fraction_of_offered"] == pytest.approx(1 / 3)
    assert result["http_errors"] == 1


def test_trial_order_alternates_and_keeps_each_pair_adjacent():
    assert list(ordered_trial_plan([1, 3], [250, 800], 2)) == [
        (0, 1, 250), (0, 3, 250), (0, 1, 800), (0, 3, 800),
        (1, 3, 800), (1, 1, 800), (1, 3, 250), (1, 1, 250),
    ]
