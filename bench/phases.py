"""Normalize only engine-reported measurements, never subtract TTFT from wall time."""
import json
import math
from time import perf_counter
from urllib.request import Request, urlopen


def nonnegative(value):
    return value if type(value) in {int, float} and math.isfinite(value) and value >= 0 else None


def div(value, elapsed):
    return value / elapsed if value is not None and elapsed else None


def ollama_phases(native):
    prompt = nonnegative(native.get("prompt_eval_count"))
    cache = nonnegative(native.get("prompt_eval_cached_count"))
    uncached = prompt - cache if prompt is not None and cache is not None and prompt >= cache else None
    generated = nonnegative(native.get("eval_count"))
    def seconds(key):
        raw = nonnegative(native.get(key))
        return raw / 1e9 if raw is not None else None
    prefill, decode = seconds("prompt_eval_duration"), seconds("eval_duration")
    return {"source": "ollama_native_api_chat", "load_s": seconds("load_duration"),
            "engine_total_s": seconds("total_duration"), "prefill_s": prefill, "decode_s": decode,
            "prompt_tokens": prompt, "prompt_cached_tokens": cache, "prompt_uncached_tokens": uncached,
            "generated_tokens": generated, "prefill_uncached_tok_s": div(uncached, prefill),
            "decode_tok_s": div(generated, decode)}


def vllm_phases(native, usage):
    keys = ("time_to_first_token_ms", "time_to_first_content_token_ms", "queue_time_ms",
            "generation_time_ms", "mean_itl_ms", "tokens_per_second")
    reported = {key: nonnegative(native.get(key)) for key in keys}
    if not any(v is not None for v in reported.values()):
        return None
    tokens = nonnegative((usage or {}).get("completion_tokens"))
    duration = reported["generation_time_ms"]
    return {"source": "vllm_response_metrics", **reported,
            "decode_tok_s": div(tokens - 1, duration / 1000) if tokens and tokens > 1 and duration else None}


def ollama_stream(base, model, prompt, max_tokens, key, options, think):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "options": {**options, "num_predict": max_tokens}}
    if think is not None:
        body["think"] = think
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    start = perf_counter()
    first_event = first_text = final = None
    try:
        request = Request(base.rstrip("/").removesuffix("/v1") + "/api/chat",
                          json.dumps(body).encode(), headers)
        with urlopen(request, timeout=120) as response:
            for raw in response:
                item = json.loads(raw)
                if item.get("error"):
                    raise ValueError("Ollama stream error")
                now = perf_counter()
                if first_event is None:
                    first_event = now - start
                if first_text is None and item.get("message", {}).get("content"):
                    first_text = now - start
                if item.get("done"):
                    final = item
                    break
    except (OSError, ValueError) as exc:
        return {"status": type(exc).__name__, "http_status": getattr(exc, "code", None)}
    phases = ollama_phases(final) if final else None
    return {"status": "ok" if final and first_text is not None else "incomplete",
            "wall_s": perf_counter() - start, "first_event_s": first_event, "first_visible_text_s": first_text,
            "provider_usage": {"prompt_tokens": phases["prompt_tokens"],
                               "completion_tokens": phases["generated_tokens"]} if phases else None,
            "phases": phases, "finish_reason": final.get("done_reason") if final else None}
