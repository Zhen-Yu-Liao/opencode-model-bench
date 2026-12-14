"""Optional sampling of the machine actually hosting a loopback model."""
import json
import shutil
import subprocess
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlsplit


def command(fields):
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                text=True, capture_output=True, timeout=2, check=True)
        return [[v.strip() for v in row.split(",")] for row in result.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError):
        return []


def local_endpoint(endpoint):
    return urlsplit(endpoint).hostname in {"localhost", "127.0.0.1", "::1"}


def inventory():
    return [{"index": i, "name": name, "capacity_mib": total, "driver": driver}
            for row in command("index,name,memory.total,driver_version") if len(row) == 4
            for i, name, total, driver in [row]]


def host_memory():
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        fields = dict((k, int(v.split()[0])) for k, v in
                      (row.split(":", 1) for row in lines)
                      if k in {"MemTotal", "MemAvailable"})
        return round((fields["MemTotal"] - fields["MemAvailable"]) / 1024, 2)
    except (OSError, ValueError, KeyError):
        return None


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def sample():
    return {"host_used_mib": host_memory(),
            "gpus": [{"index": row[0], "vram_mib": number(row[1]), "busy_pct": number(row[2])}
                     for row in command("index,memory.used,utilization.gpu") if len(row) == 3]}


def summarize(rows, interval_ms):
    def peak(values):
        return max((v for v in values if v is not None), default=None)
    values = [g for s in rows for g in s["gpus"]]
    per_gpu = {}
    for i in sorted({g["index"] for g in values}):
        whole = [g for g in values if g["index"] == i]
        initial = next((g["vram_mib"] for g in rows[0]["gpus"] if g["index"] == i), None)
        per_gpu[i] = {"first_sample_vram_mib": initial, "peak_vram_mib": peak(g["vram_mib"] for g in whole),
                      "peak_gpu_busy_pct": peak(g["busy_pct"] for g in whole)}
    return {"scope": "local_host_and_entire_gpu_device", "sample_interval_ms": interval_ms,
            "samples": len(rows), "peak_host_ram_mib": peak(r["host_used_mib"] for r in rows),
            "gpus": per_gpu}


class Sampler:
    def __init__(self, interval_ms, reader=sample):
        self.ms, self.reader = interval_ms, reader
        self.rows, self.stop = [], Event()
        self.start = monotonic()

    def take(self):
        self.rows.append({"elapsed_s": round(monotonic() - self.start, 4), **self.reader()})

    def loop(self):
        while not self.stop.wait(self.ms / 1000):
            self.take()

    def __enter__(self):
        self.take()
        self.thread = Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.take()

    def save(self, path):
        path.write_text("".join(json.dumps(x) + "\n" for x in self.rows), encoding="utf-8")
        return summarize(self.rows, self.ms)


def total_ram():
    try:
        line = Path("/proc/meminfo").read_text().splitlines()[0]
        return int(line.split()[1]) // 1024 if line.startswith("MemTotal:") else None
    except (OSError, ValueError, IndexError):
        return None


def cpu_count():
    import os
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
