"""Progress events for every stage: a marked JSON line for the notebook panel, or a plain line in a terminal.

`emit` is called from the benchmark's own processes. Under `bench.colab.stream` (BENCH_PANEL=1) each event is one
line starting with MARK, which the notebook turns into a live progress panel; anywhere else it prints a readable
line. In a terminal, running updates of the same bar are rate-limited so a fast loop cannot flood the output.
"""
import json
import os
import shutil
import time

MARK = "@@bench-status "
STATES = ("waiting", "running", "done", "failed", "warning")
_last = {}
sink = None  # a notebook panel's take(); set by Panel.attached() so code run in the kernel draws on that panel


def panel():
    return os.environ.get("BENCH_PANEL") == "1"


def emit(key, label, done=None, total=None, unit="", note="", state="running", force=False):
    if state not in STATES:
        raise ValueError(f"unknown state {state}")
    now = time.monotonic()
    gap = 0.0 if panel() or sink is not None else 15.0  # the panel throttles drawing itself and never misses the latest
    prev = _last.get(key)
    final = total is not None and done is not None and done >= total
    if not force and state == "running" and not final and prev and prev[1] == "running" and now - prev[0] < gap:
        return False
    _last[key] = (now, state)
    event = {"key": key, "label": label, "done": done, "total": total, "unit": unit, "note": note,
             "state": state, "time": time.time()}
    if sink is not None:
        sink(event)
    else:
        print(MARK + json.dumps(event, ensure_ascii=False) if panel() else plain(event), flush=True)
    return True


def amount(value, unit):
    if value is None:
        return "?"
    return f"{value:.1f}" if isinstance(value, float) else str(value)


def plain(e):
    icon = {"waiting": "…", "running": ">", "done": "✓", "failed": "✗", "warning": "!"}[e["state"]]
    count = ""
    if e["total"]:
        filled = int(20 * min(e["done"] or 0, e["total"]) / e["total"])
        count = f" [{'#' * filled}{'.' * (20 - filled)}] {amount(e['done'], e['unit'])}/{amount(e['total'], e['unit'])}"
        count += f" {e['unit']}" if e["unit"] else ""
    elif e["done"] is not None:
        count = f" {amount(e['done'], e['unit'])} {e['unit']}".rstrip()
    return f"{icon} {e['label']}{count}" + (f" | {e['note']}" if e["note"] else "")


def disk_note(path="/"):
    """Free disk space, e.g. '磁碟剩 118 GB'; '' where it cannot be read."""
    try:
        return f"磁碟剩 {shutil.disk_usage(path).free / 1e9:.0f} GB"
    except OSError:
        return ""


def clock(seconds):
    seconds = int(max(0, seconds))
    h, rest = divmod(seconds, 3600)
    return f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60}:{rest % 60:02d}"
