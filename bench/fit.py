"""Will a vLLM model fit on this GPU? Estimate weights + KV cache before starting, and pick the batch size.

The estimate is rough on purpose (weights from the Hub file sizes, KV cache from config.json, a fixed
allowance for activations and CUDA graphs). It refuses only when even one full-length request cannot fit.
"""
import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

from . import hardware

GIB = 1 << 30
OVERHEAD_GIB = 2.5
DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "auto": 2, "half": 2}


def hub_json(path):
    token = os.environ.get("HF_TOKEN")
    req = Request(f"https://huggingface.co/{path}", headers={"Authorization": f"Bearer {token}"} if token else {})
    with urlopen(req, timeout=20) as response:
        return json.load(response)


def hub_facts(repo, revision=None):
    """(total weight bytes, config dict) from the Hub; raises OSError if the Hub cannot be read."""
    rev = revision or "main"
    try:
        info = hub_json(f"api/models/{repo}/revision/{rev}?blobs=true")
        cfg = hub_json(f"{repo}/resolve/{rev}/config.json")
    except (URLError, ValueError) as exc:
        raise OSError(f"cannot read {repo} from the Hugging Face Hub: {exc}") from exc
    files = [(s["rfilename"], s.get("size") or 0) for s in info.get("siblings", [])]
    weights = [size for name, size in files if name.endswith(".safetensors")] or \
              [size for name, size in files if name.endswith(".bin") and "pytorch_model" in name]
    return sum(weights), cfg


def kv_per_token(cfg, kv_bytes=2):
    text = cfg.get("text_config") or cfg
    layers = text["num_hidden_layers"]
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads") or heads
    head_dim = text.get("head_dim") or text["hidden_size"] // heads
    return 2 * layers * kv_heads * head_dim * kv_bytes


def flag(m, name):
    args = m.get("vllm_args", [])
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def round_up(tokens, step=4096):
    return -(-tokens // step) * step


def plan(m, longest_prompt, concurrency, gpus=None, facts=hub_facts):
    """Return a dict: fits, context, concurrency, and the numbers behind them (sizes in GiB)."""
    gpus = hardware.inventory() if gpus is None else gpus
    if not gpus:
        return {"fits": False, "reason": "沒有偵測到 GPU（nvidia-smi 不存在或沒有回應）"}
    weight_bytes, cfg = facts(m["hf_repo"], m.get("revision"))
    if m.get("quantization") == "fp8" and weight_bytes:
        weight_bytes //= 2  # online FP8 quantization of 16-bit weights
    kv_bytes = 1 if (flag(m, "--kv-cache-dtype") or "auto").startswith("fp8") else 2
    per_token = kv_per_token(cfg, kv_bytes)
    tp = int(flag(m, "--tensor-parallel-size") or 1)
    util = float(flag(m, "--gpu-memory-utilization") or 0.9)
    total = sum(float(g["capacity_mib"]) for g in gpus[:tp]) * (1 << 20)
    budget = total * util - weight_bytes - OVERHEAD_GIB * GIB * tp
    kv_tokens = int(budget // per_token) if budget > 0 else 0
    model_max = (cfg.get("text_config") or cfg).get("max_position_embeddings") or 32768
    context = m.get("context") or (min(model_max, round_up(longest_prompt + m["max_tokens"]))
                                   if m.get("max_tokens") else model_max)
    out = {"gpu": f"{len(gpus[:tp])}× {gpus[0]['name']}", "gpu_gib": round(total / GIB, 1),
           "weights_gib": round(weight_bytes / GIB, 1), "kv_tokens": kv_tokens, "context": context,
           "kv_mib_per_1k_tokens": round(per_token * 1000 / (1 << 20), 1)}
    need = longest_prompt + (m.get("max_tokens") or 0)
    if need > context:
        return {**out, "fits": False, "reason": f"最長題目約 {longest_prompt} tokens 加上 max_tokens 超過 context {context}"}
    if kv_tokens < context:
        return {**out, "fits": False, "reason": f"KV cache 只放得下約 {kv_tokens} tokens，少於一個 {context} tokens 的請求；"
                                                "請換大一點的 GPU、用量化模型、設 --kv-cache-dtype fp8 或調小 context"}
    # Most answers stop well before max_tokens, so allow about twice the worst case before vLLM preempts.
    return {**out, "fits": True, "concurrency": max(1, min(concurrency, 2 * kv_tokens // context))}


def prompt_tokens(qs):
    """Conservative token estimate of the longest prompt: one token per 3 UTF-8 bytes, plus chat overhead."""
    return max((len(q["prompt"].encode("utf-8")) // 3 + 64 for q in qs.values()), default=0)


def describe(name, p):
    head = f"{name}: {p.get('gpu', '?')} {p.get('gpu_gib', '?')} GiB，權重約 {p.get('weights_gib', '?')} GiB，" \
           f"KV 可放約 {p.get('kv_tokens', '?')} tokens，context {p.get('context', '?')}"
    return head + (f"，併發上限 {p['concurrency']}" if p.get("fits") else f" → 放不下：{p['reason']}")
