import http.client
import json

import pytest

from geopolicy_v5.serve import Metrics, load_model, predict, validate_request
from scripts.v5.load_service import check_parity, inject_fault, local_service, send, Connection


FIXED = [{"pixels": 0, "xyz": None}, {"pixels": 200, "xyz": [0.1, 0.2, 0.3]}]
WRIST = [{"pixels": 100, "xyz": [-0.1, -0.2, 0.3]}, {"pixels": 0, "xyz": None}]
ASK = {"target": 0, "fixed": FIXED}
ACT = {**ASK, "wrist": WRIST}
SETTINGS = {"workers": 1, "queue_size": 4, "timeout_ms": 250}


@pytest.fixture
def checkpoint(tmp_path):
    q = [[[0.0, -0.09] for _ in range(4)] for _ in range(4)]
    q[0][3] = [0.0, 0.91]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"schema": 1, "q": q}), encoding="utf-8")
    return path


@pytest.mark.parametrize("invalid", [
    {**ASK, "target": True},
    {**ASK, "wrist": [{"pixels": 0, "xyz": None}]},
    {**ASK, "fixed": [{"pixels": 1, "xyz": [float("nan"), 0, 0]}, FIXED[1]]},
    {**ASK, "fixed": [{"pixels": 1, "xyz": None}, FIXED[1]]},
    {**ASK, "scene_id": 149},
])
def test_request_validation(invalid):
    with pytest.raises(ValueError):
        validate_request(invalid)


def test_checkpoint_and_two_step_policy(checkpoint):
    model, identity = load_model(checkpoint)
    assert len(identity) == 64
    assert predict(model, validate_request(ASK)) == {"decision": "request_wrist", "target": 0, "xyz": None}
    assert predict(model, validate_request(ACT)) == {"decision": "act", "target": 0, "xyz": [-0.1, -0.2, 0.3]}
    checkpoint.write_text('{"schema": 1, "q": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_model(checkpoint)


@pytest.mark.parametrize(("mode", "connections"), [("fresh", 2), ("keepalive", 1)])
def test_http_parity_connection_and_bad_body(checkpoint, mode, connections):
    parity = [("0", json.dumps(ASK).encode()), ("1", json.dumps(ACT).encode())]
    with local_service(checkpoint, SETTINGS, mode) as (port, *_):
        assert check_parity(port, checkpoint, parity) == {"request_wrist": 1, "act": 1}
        client = Connection("127.0.0.1", port, timeout=2)
        try:
            for _, payload in parity:
                status, _, _ = send(client, payload)
                assert status["status"] == http.client.OK
            assert client.opens == connections
            malformed, _, _ = send(client, b'{"bad":"request"}')
            assert malformed["status"] == http.client.BAD_REQUEST
        finally:
            client.close()


@pytest.mark.parametrize(("mode", "status"), [("timeout", 504), ("worker_stop", 503)])
def test_recovery_and_metrics(checkpoint, mode, status):
    row = inject_fault(checkpoint, SETTINGS, json.dumps(ASK).encode(), mode)
    assert row["inflight_request"]["status"] == status
    assert row["probes"][-1]["status"] == 200
    assert f'geopolicy_inference_requests_total{{status="{status}"}} ' in row["metrics_after"]


def test_histogram_buckets_are_cumulative():
    metrics = Metrics()
    metrics.observe(200, 0.006, 0.001)
    metrics.observe(504, 0.3, 0.0)
    exported = metrics.render(0, 1)
    assert 'geopolicy_inference_duration_seconds_bucket{le="0.005"} 0' in exported
    assert 'geopolicy_inference_duration_seconds_bucket{le="0.01"} 1' in exported
    assert 'geopolicy_inference_duration_seconds_bucket{le="+Inf"} 2' in exported
