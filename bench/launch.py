"""Start (or connect to) the endpoint for one model JSON."""
import re
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from . import data, ollama, weights
from .serve import serve

REPORTED = re.compile(r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x")


def engine_version(m):
    if m["engine"] != "vllm":  # Ollama: the release the JSON pins; a remote server: only the JSON knows
        return m.get("engine_version")
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return None


def vllm_args(m, concurrency):
    args = []
    for flag, key in (("--revision", "revision"), ("--dtype", "dtype"), ("--quantization", "quantization"),
                      ("--max-model-len", "context"), ("--reasoning-parser", "reasoning_parser")):
        if m.get(key):
            args += [flag, str(m[key])]
    if m.get("tool_parser"):
        args += ["--enable-auto-tool-choice", "--tool-call-parser", m["tool_parser"]]
    user, skip = [], False
    for a in m.get("vllm_args", []):  # the fitted concurrency is the batch size; a user copy would override it
        if not skip and a.split("=")[0] != "--max-num-seqs":
            user.append(a)
        skip = a == "--max-num-seqs"
    return [*args, "--max-num-seqs", str(concurrency), *user]


@contextmanager
def endpoint(m, concurrency, log, port=8000, timeout=3600):
    """Yield the model with base_url set; a vllm model is started and stopped around the block."""
    if m["engine"] == "endpoint":
        yield m
        return
    if m["engine"] == "ollama":
        with ollama.serve(m, concurrency, log, timeout=timeout) as managed:
            yield managed
        return
    with TemporaryDirectory() as tmp:
        spec = Path(tmp) / "deployment.json"
        data.save(spec, {"engine": "vllm", "weights": m["hf_repo"], "served_name": m["served_name"],
                         "port": port, "extra_args": vllm_args(m, concurrency)})
        watch, start = weights.Watch(m, log), time.monotonic()
        offset = Path(log).stat().st_size if Path(log).is_file() else 0  # the log keeps earlier starts
        try:
            with serve(spec, log, timeout=timeout, watch=watch) as url:
                watch.ready(time.monotonic() - start)
                managed = {**m, "base_url": url, "kv_concurrency": reported(log, offset)}
                managed.pop("base_url_env", None)  # direct.endpoint prefers the env var: point it at this server
                yield managed
        except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
            if not watch.up:  # failures after start-up belong to the run, not to the server starting
                watch.failed(exc)
            raise


def reported(log, offset=0):
    """How many full-length requests vLLM itself says fit (it knows sliding-window and linear-attention layers,
    which the plan counts as full attention); None if this start did not log it."""
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            found = REPORTED.findall(f.read().decode("utf-8", "replace"))
    except OSError:
        return None
    return float(found[-1]) if found else None


def batch(live, cap, planned):
    """Requests to keep in flight: about two full-length requests per slot vLLM reports, as the plan allows."""
    kv = live.get("kv_concurrency")
    return max(1, min(cap, int(2 * kv))) if kv else planned
