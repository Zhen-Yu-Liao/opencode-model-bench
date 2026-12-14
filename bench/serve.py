import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from .data import experiment, load, save


def ready(url, model):
    try:
        with urlopen(url + "/models", timeout=2) as response:
            return any(r["id"] == model for r in json.load(response)["data"])
    except (URLError, TimeoutError, ValueError, KeyError):
        return False


@contextmanager
def serve(deployment_file, log, timeout=360):
    cfg = load(deployment_file)
    if cfg["engine"] != "vllm":
        raise ValueError("Integrated launcher supports vLLM; connect to pre-started Ollama as an endpoint.")
    port = cfg.get("port", 8000)
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Invalid local port")
    extra = cfg.get("extra_args", [])
    if any(x.split("=")[0] in {"--host", "--port", "--served-model-name", "--api-key",
                               "--trust-remote-code"} for x in extra):
        raise ValueError("The starter blocks endpoint overrides, embedded keys and remote model code")
    url = f"http://127.0.0.1:{port}/v1"
    if ready(url, cfg["served_name"]):
        raise ValueError("That endpoint already serves this model; use the existing profile instead")
    path = Path(log)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as dest:
        proc = subprocess.Popen(["vllm", "serve", cfg["weights"], "--served-model-name", cfg["served_name"],
                                 "--host", "127.0.0.1", "--port", str(port), *extra],
                                stdout=dest, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM stopped; see {path}")
                if ready(url, cfg["served_name"]):
                    yield url
                    return
                time.sleep(1)
            raise TimeoutError(f"vLLM not ready; see {path}")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def run_local(deployment_file, profile, config, out):
    cfg, profiles, _, _ = experiment(config)
    cfg.pop("models", None)
    cfg["profiles"] = list(profiles.values())
    deployment = load(deployment_file)
    chosen = profiles[profile]
    if chosen["route"] != "compatible":
        raise ValueError("Managed GPU profiles must use the compatible route")
    chosen["engine"] = deployment["engine"]
    chosen.setdefault("base_url_env", "BENCH_MANAGED_ENDPOINT")
    if chosen["model"].split("/", 1)[1].split("#")[0] != deployment["served_name"]:
        raise ValueError("Profile model ID must match served_name")
    chosen["deployment_requested"] = deployment
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=False)
        chosen["observed_gpu"] = gpu.stdout.strip() or None
    if shutil.which("vllm"):
        engine = subprocess.run(["vllm", "--version"], capture_output=True, text=True, check=False)
        chosen["observed_engine"] = (engine.stdout.strip() or None) if engine.returncode == 0 else None
    locked = Path(out) / f"model-profile-{profile}.json"
    save(locked, cfg)
    with serve(deployment_file, Path(out) / f"{profile}-serve.log") as url:
        env = {**os.environ, chosen["base_url_env"]: url}
        subprocess.run([sys.executable, "-m", "bench", "run", "--profile", profile,
                        "--config", str(locked), "--out", str(out)], env=env, check=True)
