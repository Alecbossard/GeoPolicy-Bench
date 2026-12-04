import json
from pathlib import Path
import shutil

import pytest

from scripts.v51.check_view import verify as verify_view
from scripts.v51.service_audit import audit as verify_service


RESULTS = Path(__file__).resolve().parents[2] / "results/v51"


def test_view_audit_rejects_an_inflated_success_total(tmp_path):
    results = shutil.copytree(RESULTS / "view", tmp_path / "view")
    summary_path = results / "summary.json"
    summary = json.loads(summary_path.read_bytes())
    summary["methods"]["value_matched"]["successes"] += 1
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="Summary outcomes differ for value_matched"):
        verify_view(results)


def test_service_audit_rejects_a_claim_above_its_passing_tier(tmp_path):
    results = shutil.copytree(RESULTS / "service", tmp_path / "service")
    summary_path = results / "summary.json"
    summary = json.loads(summary_path.read_bytes())
    summary["aggregate"]["3"]["highest_tested_offered_rps_passing_rule"] = 3000
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="highest passing rate for 3 replicas"):
        verify_service(results)
