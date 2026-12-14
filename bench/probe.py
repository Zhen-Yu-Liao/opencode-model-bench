"""Measure HTTP streaming separately from OpenCode end-to-end elapsed time."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from .data import experiment, save
from .opencode import config


def stream(base, model, prompt, max_tokens, key):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    start = perf_counter()
    first_event = first_text = last_text = None
    usage = None
    done = False
    try:
        req = Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
        with urlopen(req, timeout=120) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                now = perf_counter()
                first_event = first_event if first_event is not None else now
                event = json.loads(payload)
                if event.get("error"):
                    raise ValueError("provider stream error")
                usage = event.get("usage") or usage
                if any(x.get("delta", {}).get("content") for x in event.get("choices", [])):
                    first_text = first_text if first_text is not None else now
                    last_text = now
    except (OSError, ValueError) as exc:
        return {"status": type(exc).__name__, "http_status": getattr(exc, "code", None)}
    visible_window = (last_text - first_text) if last_text is not None else None
    return {"status": "ok" if done and first_text is not None else "incomplete",
            "wall_s": perf_counter()-start, "first_event_s": first_event-start if first_event else None,
            "first_visible_text_s": first_text-start if first_text else None,
            "visible_stream_s": visible_window, "provider_usage": usage}


def main():
    cli = argparse.ArgumentParser(description="Direct endpoint probe; does not measure ChatGPT subscription.")
    cli.add_argument("--config", required=True)
    cli.add_argument("--profile", required=True)
    cli.add_argument("--prompt-file", required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--requests", type=int, default=4)
    cli.add_argument("--concurrency", type=int, default=1)
    cli.add_argument("--max-tokens", type=int, default=256)
    cli.add_argument("--cache-mode", choices=["unknown", "cold", "warm"], default="unknown")
    a = cli.parse_args()
    if not 1 <= a.concurrency <= a.requests <= 1000 or not 1 <= a.max_tokens <= 8192:
        cli.error("Invalid concurrency, request count or max_tokens")
    p = experiment(a.config)[1][a.profile]
    if p["route"] != "compatible":
        cli.error("The direct probe requires an explicit compatible endpoint")
    endpoint = config(p)["providers"]["bench-local"]["settings"]["baseURL"]
    model = p["model"].split("/", 1)[1].split("#")[0]
    prompt = Path(a.prompt_file).read_text(encoding="utf-8")
    from .data import digest
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        rows = list(pool.map(lambda _: stream(endpoint, model, prompt, a.max_tokens,
                                               os.environ.get(p.get("api_key_env", ""))), range(a.requests)))
    elapsed = perf_counter() - started
    usages = [r["provider_usage"] for r in rows if r["status"] == "ok" and r["provider_usage"]]
    n_ok = sum(r["status"] == "ok" for r in rows)
    counted = [u.get("completion_tokens") for u in usages]
    output_rate = sum(counted) / elapsed if n_ok and len(usages) == n_ok and all(
        type(x) is int and x >= 0 for x in counted) else None
    save(a.out, {"profile": a.profile, "model": model, "prompt_sha256": digest(prompt),
                 "requests": a.requests, "concurrency": a.concurrency, "max_tokens": a.max_tokens,
                 "cache_mode_declared": a.cache_mode, "wall_s": elapsed,
                 "completed_per_s": n_ok / elapsed, "provider_completion_tokens_per_s": output_rate,
                 "rows": rows})
    return int(n_ok != a.requests)


if __name__ == "__main__":
    raise SystemExit(main())
