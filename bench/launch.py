"""Start (or connect to) the endpoint for one model JSON."""
import re
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from . import data, ollama, vllmflags, weights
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
    extra = vllm_args(m, concurrency)
    plain = vllmflags.without_speculation(extra)  # a lossless speed-up may be dropped; a lossy one is the version's
    tries = [extra, plain] if plain != extra and vllmflags.answer_args(extra) == vllmflags.answer_args(plain) else [extra]
    for i, args in enumerate(tries):
        with TemporaryDirectory() as tmp:
            spec = Path(tmp) / "deployment.json"
            data.save(spec, {"engine": "vllm", "weights": m["hf_repo"], "served_name": m["served_name"],
                             "port": port, "extra_args": args})
            watch, start = weights.Watch(m, log), time.monotonic()
            try:
                with serve(spec, log, timeout=timeout, watch=watch) as url:
                    watch.ready(time.monotonic() - start)
                    managed = {**m, "base_url": url, "kv_concurrency": reported(log),  # serve() rewrote the log
                               "speculative": vllmflags.speculative(args)}
                    managed.pop("base_url_env", None)  # direct.endpoint prefers the env var: point it here
                    yield managed
                return
            except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
                if watch.up or i + 1 == len(tries):  # failures after start-up belong to the run
                    if not watch.up:
                        watch.failed(exc)
                    raise
                name = m.get("id") or m["served_name"]
                print(f"{name}: 加速設定（speculative decoding）啟動失敗：{exc}；改用不加速的設定重新啟動，答案設定不變",
                      flush=True)

def reported(log):
    """How many full-length requests vLLM itself says fit (it knows sliding-window and linear-attention layers,
    which the plan counts as full attention); None if the log does not say. serve() starts a fresh log."""
    try:
        found = REPORTED.findall(Path(log).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    return float(found[-1]) if found else None


def batch(live, cap, planned, factor=2):
    """Requests to keep in flight: about `factor` full-length requests per slot vLLM reports, as the plan allows."""
    kv = live.get("kv_concurrency")
    return max(1, min(cap, int(factor * kv))) if kv else planned
