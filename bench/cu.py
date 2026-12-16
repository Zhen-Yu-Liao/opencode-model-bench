"""Optional Google Colab account snapshots; never read or move OAuth credentials."""
import argparse
import math
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import time
from uuid import uuid4

from . import data

NUM = r"(\d+(?:\.\d+)?)"


def parse(stdout):
    fields = {"balance_cu": (rf"Current balance:\s*{NUM}\s+compute units", float),
              "aggregate_cu_per_hr": (rf"Usage rate:\s*{NUM}\s*/hr", float),
              "assignments": (r"Active assignments:\s*(\d+)", int)}
    result = {}
    for key, (pattern, cast) in fields.items():
        hit = re.search(r"^\s*" + pattern + r"\s*$", stdout, re.M | re.I)
        if not hit:
            return None
        result[key] = cast(hit.group(1))
    return result if all(math.isfinite(v) for v in result.values()) else None


def snapshot():
    cmd = shutil.which("colab")
    start = time()
    state = {"requested_unix": start, "source": "google_colab_cli_usage"}
    if not cmd:
        return {**state, "status": "cli_missing"}
    try:
        result = subprocess.run([cmd, "usage"], stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=8, errors="replace")
        values = parse(result.stdout) if result.returncode == 0 else None
        if values:
            return {**state, "status": "ok", "observed_unix": time(), **values}
        return {**state, "status": "command_failed" if result.returncode else "unrecognized_output"}
    except (OSError, subprocess.SubprocessError):
        return {**state, "status": "unavailable"}


def assess(before, after, seconds):
    result = {"source": "unavailable", "cu_estimated": None, "account_delta_cu": None}
    if before["status"] != "ok" or after["status"] != "ok" or seconds <= 0:
        return {**result, "reason": "missing snapshots"}
    delta = round(before["balance_cu"] - after["balance_cu"], 8)
    result["account_delta_cu"] = delta
    if before["assignments"] != 1 or after["assignments"] != 1:
        return {**result, "reason": "not exactly one assignment at both boundaries"}
    rate = before["aggregate_cu_per_hr"]
    if delta < 0 or rate <= 0 or rate != after["aggregate_cu_per_hr"]:
        return {**result, "reason": "balance increased or hourly rate not positive and stable"}
    estimate = rate * seconds / 3600
    # Screen obvious timing/billing mismatches; boundaries do not prove exclusivity.
    if delta > 0 and abs(delta - estimate) > max(0.02, 0.25 * estimate):
        return {**result, "reason": "account delta disagrees with the rate estimate"}
    return {**result, "source": "single_assignment_rate_estimate",
            "cu_estimated": estimate, "reason": "account scope; actual per-run charge not exposed"}


@contextmanager
def measure(root, enabled, scope):
    if not enabled:
        yield None
        return
    key = uuid4().hex
    dest = root / "billing" / (key + ".json")
    before = snapshot()
    start = time()
    base = {"window_id": key, "before": before, "measured_from_unix": start, "scope": scope}
    data.save(dest, base)
    try:
        yield key
    finally:
        end = time()
        after = snapshot()
        data.save(dest, {**base, "after": after, "measured_to_unix": end, "elapsed_s": end - start,
                         **assess(before, after, end - start)})


def public_windows(root, rows, scoped=False):
    windows = []
    for file in sorted((root / "billing").glob("*.json")):
        a = data.load(file)
        scope = a["scope"]
        users = {r["profile"] for r in rows if r.get("cu_window_id") == a["window_id"]}
        if scoped and not users:
            continue
        passes = sum(r["pass"] is True for r in rows if r.get("cu_window_id") == a["window_id"])
        estimate = a.get("cu_estimated")
        windows.append({"window_id": a["window_id"][:10], "profiles": scope,
                        "run_labels": sorted(users), "elapsed_s": a.get("elapsed_s"),
                        "source": a.get("source", "incomplete"), "reason": a.get("reason"),
                        "cu_estimated": estimate, "account_delta_cu": a.get("account_delta_cu"),
                        "cu_estimated_per_pass": estimate / passes if estimate is not None and
                        passes and not scoped and len(users) == len(scope) == 1 else None})
    return windows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", required=True, type=Path)
    cli.add_argument("--scope", default="外部 Colab 命令")
    cli.add_argument("command", nargs=argparse.REMAINDER)
    a = cli.parse_args()
    from .storage import root_for
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        cli.error("Provide an explicit benchmark command after --")
    with measure(root_for(None, a.store), True, [a.scope]):
        status = subprocess.run(command, check=False).returncode
    return status


if __name__ == "__main__":
    raise SystemExit(main())
