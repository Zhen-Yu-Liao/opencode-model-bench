"""Run the three pinned A100 deployment profiles sequentially."""
import argparse
import json
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from . import data, hardware, observed, opencode, report, report_runs, run, storage
from .serve import ready, serve

CONFIG = "configs/experiment.a100.json"


def modelfile(deploy):
    return "\n".join([f"FROM {deploy['weights']}", *(
        f"PARAMETER {key} {value}" for key, value in deploy["parameters"].items()
    ), ""])


def api(base, path, body, timeout=1800):
    req = Request(base + path, data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def ollama(profile, log):
    deploy = profile["deployment_requested"]
    base = profile["base_url"].removesuffix("/v1")
    if observed.get(base + "/api/version"):
        raise RuntimeError(f"Ollama already listening at {base}; stop it before launching")
    env = {**os.environ, **deploy["env"], "OLLAMA_HOST": urlsplit(base).netloc}
    with TemporaryDirectory() as temp, log.open("w", encoding="utf-8") as dest:
        proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=dest,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            end = time.monotonic() + 45
            while not (version := observed.get(base + "/api/version")):
                if proc.poll() is not None or time.monotonic() >= end:
                    raise RuntimeError(f"Ollama did not start; see {log}")
                time.sleep(1)
            if version.get("version") != deploy["engine_version"]:
                raise RuntimeError(f"Ollama {deploy['engine_version']} required; observed {version}")
            print(f"Pulling {deploy['weights']} if not cached", flush=True)
            subprocess.run(["ollama", "pull", deploy["weights"]], env=env, check=True)
            tags = observed.get(base + "/api/tags").get("models", [])
            upstream = next((x for x in tags if x["name"] == deploy["weights"]), {})
            if not upstream.get("digest", "").removeprefix("sha256:").startswith(deploy["digest_prefix"]):
                raise RuntimeError("Official Ollama manifest changed; no automatic substitution")
            spec = Path(temp) / "Modelfile"
            spec.write_text(modelfile(deploy), encoding="utf-8")
            subprocess.run(["ollama", "create", deploy["served_name"], "-f", str(spec)],
                           env=env, check=True)
            deploy["upstream_digest"] = upstream["digest"]
            yield env
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass


def qwen4_preflight(profile, env, log):
    base = profile["base_url"].removesuffix("/v1")
    model = profile["deployment_requested"]["served_name"]
    print("Qwen4: one near-limit prefill check (not graded; no parameter variants)", flush=True)
    check = api(base, "/api/chat", {"model": model, "stream": False,
        "messages": [{"role": "user", "content": "Read the following filler:" + " x" * 230000
                      + "\nWhat is 17 times 19? Give just the number."}],
        "options": {"num_predict": 128}})
    models = observed.get(base + "/api/ps").get("models", [])
    loaded = next((x for x in models if x["name"] == model), {})
    ps = subprocess.check_output(["ollama", "ps"], env=env, text=True, timeout=15)
    prompt_tokens = check.get("prompt_eval_count", 0)
    thinking = bool(check.get("message", {}).get("thinking"))
    data.save(log.with_suffix(".preflight.json"), {"prompt_tokens": prompt_tokens,
        "generated_tokens": check.get("eval_count"), "thinking_reported": thinking,
        "context_length": loaded.get("context_length"), "ollama_ps": ps})
    row = next((line for line in ps.splitlines() if line.split()[:1] == [model]), "")
    if not (loaded.get("context_length") == 262144 and 220000 <= prompt_tokens <= 245760
            and thinking and "100% GPU" in row):
        raise RuntimeError(f"Qwen4 context/thinking/placement check failed; see {log.with_suffix('.preflight.json')}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile")
    cli.add_argument("--out", default="runs/a100")
    cli.add_argument("--store", required=True)
    cli.add_argument("--retry-infra", action="store_true")
    args = cli.parse_args()
    plan = data.experiment(CONFIG)
    profiles, tasks = plan[1:3]
    ids = [args.profile] if args.profile else list(profiles)
    if any(p not in profiles for p in ids):
        cli.error("unknown profile")
    gpu = hardware.inventory()
    if len(gpu) != 1 or "A100" not in gpu[0]["name"] or int(gpu[0]["capacity_mib"]) < 75000:
        cli.error("Select a single A100 80GB; this preset never falls back to another GPU")
    opencode.binary()
    out = Path(args.out)
    root = storage.root_for(out, args.store)
    if out.resolve().is_relative_to(root.resolve()):
        cli.error("--out must be outside the private store")
    logdir = root / "launches"
    logdir.mkdir(parents=True, exist_ok=True)
    for name in ids:
        p = profiles[name]
        log = logdir / f"{name}-{uuid4().hex[:10]}.log"
        print(f"Starting {name}. Private log: {log}", flush=True)
        with TemporaryDirectory() as temp:
            if p["engine"] == "vllm":
                spec = Path(temp) / "deployment.json"
                data.save(spec, {"engine": "vllm", **p["deployment_requested"]})
                with serve(spec, log, timeout=3600):
                    ok = run.run_plan(plan, root, name, args.retry_infra)
            else:
                with ollama(p, log) as env:
                    qwen4_preflight(p, env, log)
                    if not ready(p["base_url"], p["deployment_requested"]["served_name"]):
                        raise RuntimeError("Qwen4 alias is not visible at the compatible endpoint")
                    ok = run.run_plan(plan, root, name, args.retry_infra)
        report.write(out, report.collect(root, tasks), ids[0], root=root,
                     expected=report_runs.expected(root, tasks))
        if not ok:
            return 2
    print(out / "report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
