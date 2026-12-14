import csv
from collections import defaultdict

from .events import TOKEN_KEYS

FIELDS = ("attempt_id", "profile", "task", "repeat", "runtime", "wall_s", "event_steps",
          "usage_source", "model_id", "model_version", "run_tag", "run_id", "hardware_label",
          "cli_first_event_s", "cli_first_visible_event_s", "native_session", *TOKEN_KEYS, "sample_interval_ms", "sample_count", "host_ram_peak_mib",
          "max_device_vram_mib", "max_device_gpu_busy_pct", "trace_dir")


def maximum(seq):
    return max((v for v in seq if v is not None), default=None)


def flatten(r):
    h = r.get("hardware", {})
    gpu = list(h.get("gpus", {}).values())
    return {**{k: r.get(k) for k in FIELDS}, **r.get("tokens", {}),
            "sample_interval_ms": h.get("sample_interval_ms"), "sample_count": h.get("samples"),
            "host_ram_peak_mib": h.get("peak_host_ram_mib"),
            "max_device_vram_mib": maximum(x["peak_vram_mib"] for x in gpu),
            "max_device_gpu_busy_pct": maximum(x["peak_gpu_busy_pct"] for x in gpu)}


def export(out, rows):
    grouped = defaultdict(list)
    rows = [flatten(r) for r in rows]
    with (out / "telemetry.csv").open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        grouped[r["profile"]].append(r)
    return [
        {"profile": p, "attempts": len(group), "event_steps": sum(x["event_steps"] or 0 for x in group),
         "token_categories": {k: totals(group, k) for k in TOKEN_KEYS},
         "host_ram_peak_mib": maximum(x["host_ram_peak_mib"] for x in group),
         "max_device_vram_mib": maximum(x["max_device_vram_mib"] for x in group),
         "max_device_gpu_busy_pct": maximum(x["max_device_gpu_busy_pct"] for x in group),
         "sampled_attempts": sum(x["sample_count"] is not None for x in group)}
        for p, group in sorted(grouped.items())
    ]


def totals(rows, field):
    present = [r[field] for r in rows if r[field] is not None]
    return {"sum_reported": sum(present) if present else None, "observed_attempts": len(present)}
