"""Start (or connect to) the endpoint for one model JSON."""
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from . import data
from .serve import serve


def engine_version(m):
    if m["engine"] != "vllm":  # a remote server: only the model JSON knows its version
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
    with TemporaryDirectory() as tmp:
        spec = Path(tmp) / "deployment.json"
        data.save(spec, {"engine": "vllm", "weights": m["hf_repo"], "served_name": m["served_name"],
                         "port": port, "extra_args": vllm_args(m, concurrency)})
        with serve(spec, log, timeout=timeout) as url:
            managed = {**m, "base_url": url}
            managed.pop("base_url_env", None)  # direct.endpoint prefers the env var: point it at this server
            yield managed
