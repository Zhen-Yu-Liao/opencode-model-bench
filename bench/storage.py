"""Immutable model revisions and per-question checkpoints for a single writer."""
import platform
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from time import time

from . import data, hardware, opencode


MODEL_FIELDS = ("route", "engine", "model", "revision", "deployment_requested", "request_body")


def revision(root, profile):
    obs = profile.get("observed", {})
    # Profile descriptions, prices, endpoints and hardware are not model settings.
    settings = {k: profile[k] for k in MODEL_FIELDS if k in profile}
    if "deployment_requested" in settings:
        settings["deployment_requested"] = {k: v for k, v in settings["deployment_requested"].items()
                                            if k not in {"port", "notes", "description"}}
    effective = {k: v for k, v in obs.items() if k != "model_host_gpus" and v is not None}
    settings["reported"] = effective
    key = data.digest(settings)
    parent = root / "models" / data.ident(profile["id"])
    known = {int(f.parent.name[1:]): data.load(f) for f in parent.glob("v*/model.json")
             if f.parent.name[1:].isdigit()}
    version = next((n for n, x in known.items() if x["fingerprint"] == key), None)
    if version is None:
        version = max(known, default=0) + 1
        data.save(parent / f"v{version}" / "model.json", {
            "fingerprint": key, "settings": settings, "version": version,
            "verification": "partial" if effective.get("model_digest_reported") else "declared_unverified"})
    return parent / f"v{version}"


def machine(profile):
    gpus = profile.get("observed", {}).get("model_host_gpus")
    if profile["route"] == "demo":
        label = "Demo"
    elif gpus is None:
        label = "遠端硬體未驗證"
    else:
        label = " + ".join(g["name"] for g in gpus) or "本機 GPU 未偵測"
    return {"label": label, "gpus": gpus, "runner_arch": platform.machine(),
            "runner_cpu_count": hardware.cpu_count(), "runner_ram_mib": hardware.total_ram()}


def run_dir(model, spec, new=False, tag=None):
    key = data.digest(spec)
    pointer = model / "latest" / (key + ".json")
    if not new and pointer.is_file():
        prior = data.load(pointer)
        folder = prior.get("folder", prior["run_id"])
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", folder):
            raise ValueError("Invalid run folder in checkpoint index")
        dest = model / "runs" / folder
        if data.load(dest / "run.json")["fingerprint"] != key:
            raise ValueError("Run index does not match its manifest")
        return dest
    run_id = uuid4().hex[:12]
    folder = f"{tag}--{run_id}" if tag else run_id
    dest = model / "runs" / folder
    data.save(dest / "run.json", {**spec, "fingerprint": key, "run_id": run_id,
                                "run_tag": tag, "started_unix": time()})
    data.save(pointer, {"run_id": run_id, "folder": folder})
    return dest


def checkpoint(root, key, logdir, result):
    # The trace is visible before its receipt, never the other way around.
    nonce = uuid4().hex
    if logdir:
        folder = root / "traces" / key
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".copy-", dir=folder) as tmp:
            shutil.copytree(logdir, Path(tmp) / "trace")
            (Path(tmp) / "trace").replace(folder / nonce)
        result["trace_dir"] = str(Path("traces") / key / nonce)
    saved = root / "attempts" / (key + ".json")
    if saved.is_file():
        data.save(root / "prior" / key / (nonce + ".json"), data.load(saved))
    data.save(saved, result)


def root_for(out, store=None):
    if store is None:
        return Path(out)
    target = Path(store).expanduser().resolve()
    if target.is_relative_to(data.ROOT):
        raise ValueError("--store must be a private directory outside the repo")
    if not target.parent.is_dir():
        raise ValueError("Create the private store's parent first (mount Drive before running)")
    return target


def endpoint_identity(profile):
    return data.digest(opencode.endpoint_for(profile)) if profile["route"] == "compatible" else None
