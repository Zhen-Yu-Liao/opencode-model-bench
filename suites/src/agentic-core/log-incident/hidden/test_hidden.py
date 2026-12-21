import json

import pytest

EXPECTED = {"count_5xx": 38, "first_5xx": "14:02:17", "last_5xx": "14:29:55",
            "top_ips": ["10.0.0.23", "10.0.1.42", "10.0.2.17"], "error_rate": 0.38}


def test_incident_summary():
    with open("incident.json", encoding="utf-8") as f:
        got = json.load(f)
    for key in ("count_5xx", "first_5xx", "last_5xx", "top_ips"):
        assert got[key] == EXPECTED[key], key
    assert got["error_rate"] == pytest.approx(EXPECTED["error_rate"], abs=0.0005)
