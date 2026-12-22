import json
import os
import signal
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from . import cu, report, report_runs, run, storage
from .data import experiment, load


def ready(url, model):
    try:
        with urlopen(url + "/models", timeout=2) as response:
            return any(r["id"] == model for r in json.load(response)["data"])
    except (URLError, TimeoutError, ValueError, KeyError):
        return False


@contextmanager
def serve(deployment_file, log, timeout=360, watch=None):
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
                if watch:  # progress for the notebook; it must never stop the server from starting
                    try:
                        watch()
                    except Exception:  # noqa: BLE001
                        pass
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


def run_local(deployment_file, profile, config, out, store=None, track_cu=False, retry=False, new=False):
    plan = experiment(config)
    cfg, profiles, tasks, _ = plan
    deployment = load(deployment_file)
    chosen = profiles[profile]
    if chosen["route"] != "compatible":
        raise ValueError("Managed GPU profiles must use the compatible route")
    chosen["engine"] = deployment["engine"]
    if chosen["model"].split("/", 1)[1].split("#")[0] != deployment["served_name"]:
        raise ValueError("Profile model ID must match served_name")
    chosen["deployment_requested"] = deployment
    root = storage.root_for(out, store)
    log = root / "launches" / f"{profile}-{uuid4().hex}.log"
    with ExitStack() as metering:
        window_id = metering.enter_context(cu.measure(root, track_cu, [profile]))
        start = time.perf_counter()
        with serve(deployment_file, log) as url:
            cfg["managed_start_to_ready_s"] = time.perf_counter() - start
            cfg["cu_window_id"] = window_id
            chosen["base_url"] = url
            chosen.pop("base_url_env", None)
            try:
                ok = run.run_plan(plan, root, profile, retry, new=new)
            finally:
                metering.close()
    report.write(Path(out), report.collect(root, tasks), profile, root=root,
                 expected=report_runs.expected(root, tasks))
    return ok
