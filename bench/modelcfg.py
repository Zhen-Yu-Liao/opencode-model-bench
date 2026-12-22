"""One JSON per model; answer-affecting settings decide the version, the GPU only the folder."""
import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import data, direct, hardware, ollamacfg

SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
# Engine flags that change speed or memory, never the tokens a request produces.
SPEED_FLAGS = {"--max-num-seqs", "--gpu-memory-utilization", "--port", "--host", "--max-num-batched-tokens",
               "--enable-prefix-caching", "--no-enable-prefix-caching", "--swap-space", "--enforce-eager",
               "--tensor-parallel-size", "--disable-log-requests", "--disable-log-stats", "--block-size"}
BOOLEAN_SPEED_FLAGS = {"--enable-prefix-caching", "--no-enable-prefix-caching", "--enforce-eager",
                       "--disable-log-requests", "--disable-log-stats"}
ANSWER_KEYS = ("engine", "hf_repo", "revision", "quantization", "dtype", "context", "sampling", "max_tokens",
               "chat_template_kwargs", "system_prompt", "reasoning_parser", "tool_parser", "engine_version",
               "ollama_model", "think")
ALLOWED = set(ANSWER_KEYS) | {"served_name", "base_url", "base_url_env", "api_key_env", "vllm_args",
                              "concurrency", "gpu_label", "notes", "id", "ollama_options", "ollama_env"}


def hub(path):
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = Request(f"https://huggingface.co/{path}", headers=headers)
    with urlopen(req, timeout=10) as response:
        return json.load(response)


def generation_defaults(repo, revision=None):
    """Recommended sampling from the model's own generation_config.json; {} if it has none, None if unreachable."""
    try:
        if os.path.isdir(repo):  # a local checkpoint carries its own file
            local = Path(repo, "generation_config.json")
            cfg = json.loads(local.read_text(encoding="utf-8")) if local.exists() else {}
        else:
            cfg = hub(f"{repo}/resolve/{revision or 'main'}/generation_config.json")
    except HTTPError as exc:
        return {} if exc.code == 404 else None
    except (URLError, OSError, ValueError):
        return None
    return {k: cfg[k] for k in SAMPLING if isinstance(cfg.get(k), (int, float))}


def pin_revision(repo, revision=None):
    """The commit a branch name (default main) points to now, so moving weights open a new version."""
    if revision and re.fullmatch("[0-9a-f]{40}", revision):
        return revision
    try:
        return hub(f"api/models/{repo}/revision/{revision or 'main'}")["sha"]
    except (URLError, OSError, ValueError, KeyError) as exc:
        raise ValueError(f"{repo}: could not look up its current commit ({exc}); set revision in the model JSON "
                         "to a commit hash, or retry when the Hub is reachable") from None


def load(model_id, path, fetch=generation_defaults, pin=pin_revision):
    m = data.load(path)
    unknown = m.keys() - ALLOWED
    if unknown:
        raise ValueError(f"{path}: unknown fields {sorted(unknown)}")
    m["id"] = data.ident(model_id)
    m.setdefault("engine", "vllm")
    if m["engine"] not in {"vllm", "endpoint", "ollama"}:
        raise ValueError(f"{model_id}: engine is vllm, ollama or endpoint")
    if m["engine"] == "ollama":
        ollamacfg.validate(model_id, m)
    if m["engine"] == "vllm" and not m.get("hf_repo"):
        raise ValueError(f"{model_id}: a vllm model needs hf_repo")
    if m["engine"] == "endpoint" and not (m.get("base_url") or m.get("base_url_env")):
        raise ValueError(f"{model_id}: an endpoint model needs base_url or base_url_env")
    m.setdefault("served_name", m.get("ollama_model") or (m.get("hf_repo") or model_id).rsplit("/", 1)[-1])
    own = m.get("sampling", {})
    if m["engine"] == "vllm" and not os.path.isdir(m["hf_repo"]):  # a local folder has no branch to move
        m["revision"] = pin(m["hf_repo"], m.get("revision"))
    defaults = fetch(m["hf_repo"], m.get("revision")) if m.get("hf_repo") else {}
    if defaults is None:  # unreachable: say so rather than silently answer with other sampling
        if not own:
            raise ValueError(f"{model_id}: could not read {m['hf_repo']}'s generation_config.json; retry, or "
                             "write the sampling settings into the model JSON")
        print(f"{model_id}: generation_config.json unreachable; using only the model JSON's sampling", flush=True)
        defaults = {}
    m["sampling"] = {**defaults, **own}
    m["sampling_source"] = {k: "model_json" if k in own else "generation_config" for k in m["sampling"]}
    for key in m["sampling"]:
        if key not in SAMPLING and key != "seed":
            raise ValueError(f"{model_id}: unsupported sampling field {key}")
    return m


def answer_settings(m):
    settings = {k: m[k] for k in ANSWER_KEYS if m.get(k) not in (None, {}, [])}
    args, skip = [], False
    for arg in m.get("vllm_args", []):
        name = arg.split("=", 1)[0]
        if skip:
            skip = False
        elif name in SPEED_FLAGS:
            skip = "=" not in arg and name not in BOOLEAN_SPEED_FLAGS
        else:
            args.append(arg)
    if args:
        settings["vllm_args"] = args
    settings.update(ollamacfg.answer(m))
    if m["engine"] == "endpoint":
        settings["served_name"] = m["served_name"]
        try:  # the resolved URL: a different server is a different model
            settings["endpoint"] = direct.endpoint(m)
        except ValueError:
            settings["endpoint"] = m.get("base_url_env") or m.get("base_url")
    return settings


def gpu_label(m):
    if m.get("gpu_label"):
        return data.ident(m["gpu_label"])
    gpus = hardware.inventory() if m["engine"] != "endpoint" else []
    names = [re.sub(r"^(nvidia|tesla)[ -]+", "", g["name"].lower()) for g in gpus]
    parts = [f"{n}x{k}" if n > 1 else k for k, n in sorted(Counter(names).items())]
    label = re.sub(r"[^a-z0-9.]+", "-", "+".join(parts)).strip("-")
    return label or ("remote" if m["engine"] == "endpoint" else "gpu-unknown")


def version(store, m, write=True):
    """Return (folder, version number, changed keys vs the latest version); plan uses write=False."""
    settings = answer_settings(m)
    key = data.digest(settings)
    ledger_path = Path(store) / "results" / "_versions" / f"{m['id']}.json"
    ledger = data.load(ledger_path) if ledger_path.exists() else {"versions": []}
    known = {v["fingerprint"]: v for v in ledger["versions"]}
    last = ledger["versions"][-1]["settings"] if ledger["versions"] else {}
    changed = sorted(k for k in settings.keys() | last.keys() if settings.get(k) != last.get(k))
    if key in known:
        n = known[key]["version"]
    else:
        n = len(ledger["versions"]) + 1
        if write:
            ledger["versions"].append({"version": n, "fingerprint": key, "settings": settings})
            data.save(ledger_path, ledger)
    folder = Path(store) / "results" / f"{m['id']}_{gpu_label(m)}_v{n}"
    owner = data.load(folder / "model.json") if (folder / "model.json").exists() else None
    if owner and (owner["id"], owner.get("gpu", gpu_label(m))) != (m["id"], gpu_label(m)):
        raise ValueError(f"{folder.name} already holds {owner['id']} on {owner.get('gpu')}; rename the model or GPU label")
    if write:
        data.save(folder / "model.json", {"id": m["id"], "gpu": gpu_label(m), "version": n, "fingerprint": key,
                                          "settings": settings, "sampling_source": m["sampling_source"]})
    return folder, n, changed if key not in known else []
