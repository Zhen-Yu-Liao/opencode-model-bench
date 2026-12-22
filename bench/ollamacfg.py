"""Model JSON fields for the Ollama engine, and which of them can change an answer.

    engine          "ollama"
    engine_version  the Ollama release to install and run, e.g. "0.40.21"
    ollama_model    the model tag to pull, e.g. "qwen4:35b-a3b-q4_K_M" (the quantization is part of the tag)
    think           Ollama's think value: false, true, or a level such as "low", "high", "xhigh"
    context         num_ctx; max_tokens is num_predict; sampling as for every engine
    ollama_options  other request options, e.g. {"draft_num_predict": 2}
    ollama_env      OLLAMA_* server settings, e.g. {"OLLAMA_KV_CACHE_TYPE": "q8_0"}
"""
import re

# Settings that change speed or memory, never the tokens a request can produce; kept out of the version.
SPEED_OPTIONS = {"draft_num_predict", "num_batch", "num_thread", "num_gpu", "main_gpu", "use_mmap", "use_mlock",
                 "low_vram", "keep_alive"}
SPEED_ENV = {"OLLAMA_NUM_PARALLEL", "OLLAMA_KEEP_ALIVE", "OLLAMA_DEBUG", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_MODELS",
             "OLLAMA_MAX_QUEUE", "OLLAMA_SCHED_SPREAD", "OLLAMA_LOAD_TIMEOUT", "OLLAMA_NOPRUNE", "OLLAMA_GPU_OVERHEAD"}
BLOCKED_ENV = {"OLLAMA_HOST", "OLLAMA_ORIGINS"}  # the benchmark binds the server to loopback itself
# These have their own model JSON fields, so a setting has one place and the version sees it.
OWN_FIELD = {"num_ctx": "context", "num_predict": "max_tokens", "temperature": "sampling", "top_p": "sampling",
             "top_k": "sampling", "min_p": "sampling", "presence_penalty": "sampling", "repeat_penalty": "sampling",
             "seed": "sampling"}


def validate(model_id, m):
    if not re.fullmatch(r"\d+\.\d+\.\d+(-rc\d+)?", str(m.get("engine_version", ""))):
        raise ValueError(f"{model_id}: an ollama model needs engine_version, the Ollama release to run (e.g. 0.40.21)")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9._-]+)?", str(m.get("ollama_model", ""))):
        raise ValueError(f"{model_id}: an ollama model needs ollama_model, a tag such as qwen4:35b-a3b-q4_K_M")
    think = m.get("think")
    if think is not None and not isinstance(think, bool) and not re.fullmatch(r"[a-z]+", str(think)):
        raise ValueError(f"{model_id}: think is true, false or a level name such as high")
    options = m.get("ollama_options", {})
    if not isinstance(options, dict):
        raise ValueError(f"{model_id}: ollama_options is an object")
    for key in options:
        if key in OWN_FIELD:
            raise ValueError(f"{model_id}: set {key} with the model JSON's {OWN_FIELD[key]} field, not ollama_options")
    env = m.get("ollama_env", {})
    if not isinstance(env, dict):
        raise ValueError(f"{model_id}: ollama_env is an object")
    for key, value in env.items():
        if not re.fullmatch(r"OLLAMA_[A-Z0-9_]+", key) or key in BLOCKED_ENV or not isinstance(value, (str, int)):
            raise ValueError(f"{model_id}: ollama_env takes OLLAMA_* settings with text or number values "
                             f"(not {key}; the benchmark sets OLLAMA_HOST itself)")
    if "OLLAMA_NUM_PARALLEL" in env and "concurrency" not in m:  # Ollama serves that many requests at once
        m["concurrency"] = int(env["OLLAMA_NUM_PARALLEL"])


def answer(m):
    """The Ollama settings that belong in the version fingerprint."""
    if m.get("engine") != "ollama":
        return {}
    options = {k: v for k, v in m.get("ollama_options", {}).items() if k not in SPEED_OPTIONS}
    env = {k: str(v) for k, v in m.get("ollama_env", {}).items() if k not in SPEED_ENV}
    return {k: v for k, v in (("ollama_options", options), ("ollama_env", env)) if v}


def request_options(m):
    """Options sent with every request (and with the load), so Ollama never reloads the model between them."""
    return {**({"num_ctx": m["context"]} if m.get("context") else {}), **m.get("ollama_options", {})}
