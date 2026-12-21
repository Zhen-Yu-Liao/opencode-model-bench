import json

import pytest

EXPECTED = {"orders": 11,
            "by_region": {"East": 2000.01, "North": 1800.49, "South": 509.9, "West": 1295.5},
            "by_month": {"2025-01": 1860.89, "2025-02": 2165.1, "2025-03": 1579.91}}


def test_report():
    with open("report.json", encoding="utf-8") as f:
        got = json.load(f)
    assert set(got) == set(EXPECTED)
    assert got["orders"] == EXPECTED["orders"]
    for key in ("by_region", "by_month"):
        assert set(got[key]) == set(EXPECTED[key]), key
        for name, total in EXPECTED[key].items():
            assert got[key][name] == pytest.approx(total, abs=0.005), (key, name)
