"""Run a model with Ollama inside this runtime, with progress for every step.

Installs the release the model JSON pins, starts `ollama serve` on loopback with the JSON's OLLAMA_* settings, pulls
the model tag, loads it with the same options every request will use (so it is never reloaded), checks how much of
it sits on the GPU, and puts the OpenAI-style gateway in front of it.
"""
import fcntl
import json
import os
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from . import ollamacfg, status
from .ollamainstall import install
from .ollamagate import Gateway

DEFAULT_ENV = {"OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_MAX_LOADED_MODELS": "1"}
PORT = 11500  # not Ollama's default 11434, so a server started by hand is never mistaken for this one


def call(base, path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(Request(base + path, data, {"Content-Type": "application/json"}), timeout=timeout) as response:
        return json.load(response)


def alive(base):
    try:
        return call(base, "/api/version", timeout=3).get("version")
    except (URLError, OSError, ValueError):
        return None


def full(tag):
    return tag if ":" in tag else tag + ":latest"  # how Ollama lists an untagged name


def local(base, tag):
    """The local digest of a pulled tag, or None."""
    return next((m.get("digest") for m in call(base, "/api/tags").get("models", []) if m.get("name") == full(tag)), None)


def pull(base, m):
    tag, key, label = m["ollama_model"], f"{m['id']}:download", f"{m['id']}：下載模型 {m['ollama_model']}"
    if local(base, tag):
        return status.emit(key, label, note="已在本機", state="done", force=True)
    totals, done = {}, {}
    with urlopen(Request(base + "/api/pull", json.dumps({"model": tag, "stream": True}).encode(),
                         {"Content-Type": "application/json"}), timeout=600) as response:
        for raw in response:
            item = json.loads(raw)
            if item.get("error"):
                status.emit(key, label, note=f"下載失敗：{item['error']}"[:300], state="failed")
                raise RuntimeError(f"pulling {tag} failed: {item['error']}")
            if item.get("digest") and item.get("total"):
                totals[item["digest"]], done[item["digest"]] = item["total"], item.get("completed", 0)
            got, need = sum(done.values()) / 1e9, sum(totals.values()) / 1e9
            note = f"{item.get('status', '')} · {status.disk_note()}".strip(" ·")
            status.emit(key, label, round(got, 1) if need else None, round(need, 1) or None, "GB", note)
    if not local(base, tag):
        raise RuntimeError(f"pulling {tag} finished without the model")
    total = round(sum(totals.values()) / 1e9, 1) or None
    status.emit(key, label, total, total, "GB", "下載完成", "done")


def load(base, m, timeout):
    """Load the model as requests will use it; returns (seconds, share on the GPU, note)."""
    start = time.monotonic()
    call(base, "/api/generate", {"model": m["ollama_model"], "prompt": "", "keep_alive": -1, "stream": False,
                                 "options": ollamacfg.request_options(m)}, timeout=timeout)
    seconds = time.monotonic() - start
    row = next((r for r in call(base, "/api/ps").get("models", []) if r.get("name") == full(m["ollama_model"])), {})
    size, vram = row.get("size") or 0, row.get("size_vram") or 0
    share = vram / size if size else None
    note = f"載入 {size / 1e9:.1f} GB，用時 {status.clock(seconds)}"
    if share is not None:
        note += f"，{share:.0%} 在 GPU" + ("" if share >= 0.99 else "（部分放在 CPU，速度會明顯變慢）")
    return seconds, share, note


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def lock_path(port):
    return os.path.join(tempfile.gettempdir(), f"bench-ollama-{port}-uid{os.getuid()}.lock")  # per user: no shared file


@contextmanager
def serve(m, concurrency, log, timeout=3600, port=PORT):
    """Yield the model with base_url pointing at the gateway; the Ollama server stops when the block ends."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path(port), "w") as owner:  # one run owns the install and the port
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another benchmark run is using Ollama in this runtime; wait for it to finish") from None
        with started(m, concurrency, log, timeout, port) as managed:
            yield managed


@contextmanager
def started(m, concurrency, log, timeout, port):
    install(m["engine_version"], log)
    base, key, label = f"http://127.0.0.1:{port}", f"{m['id']}:engine", f"{m['id']}：啟動 Ollama 並載入模型"
    if alive(base):
        raise ValueError(f"port {port} already has an Ollama server; restart the runtime and run again")
    keep = ollamacfg.SPEED_ENV  # an inherited answer-affecting OLLAMA_* is not in the fingerprint: drop it
    host = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_") or k in keep}
    env = {**host, **DEFAULT_ENV, **{k: str(v) for k, v in m.get("ollama_env", {}).items()},
           "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_NUM_PARALLEL": str(concurrency)}
    with log.open("a", encoding="utf-8") as out:
        proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        up = False
        try:
            status.emit(key, label, note="啟動伺服器", force=True)
            end = time.monotonic() + 120
            while not alive(base):
                if proc.poll() is not None or time.monotonic() > end:
                    raise RuntimeError(f"ollama serve did not start; see {log}")
                time.sleep(0.5)
            pull(base, m)
            status.emit(key, label, note=f"載入模型（同時處理 {concurrency} 題）", force=True)
            _, share, note = load(base, m, timeout)
            status.emit(key, label, note=note, state="done" if share is None or share >= 0.99 else "warning")
            with Gateway(m, base, timeout) as gate:
                up = True
                managed = {**m, "base_url": gate.url, "ollama_digest": local(base, m["ollama_model"])}
                managed.pop("base_url_env", None)  # direct.endpoint prefers the env var: point it at this server
                yield managed
        except Exception as exc:
            if not up:  # failures after start-up belong to the run, not to the server starting
                status.emit(key, label, note=f"失敗：{exc}；詳細記錄在 {log}"[:300], state="failed")
            raise
        finally:
            stop(proc)
