"""Will a vLLM model fit on this GPU? Estimate weights + KV cache before starting, and pick the batch size.

The estimate is rough on purpose (weights from the Hub file sizes, KV cache from config.json, a fixed
allowance for activations and CUDA graphs). It refuses only when even one full-length request cannot fit.
"""
import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from . import hardware

GIB, OVERHEAD_GIB = 1 << 30, 2.5
DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "auto": 2, "half": 2}


def hub_json(path):
    token = os.environ.get("HF_TOKEN")
    req = Request(f"https://huggingface.co/{path}", headers={"Authorization": f"Bearer {token}"} if token else {})
    with urlopen(req, timeout=20) as response:
        return json.load(response)


def hub_facts(repo, revision=None):
    """(total weight bytes, config dict) from the Hub, or from a local checkpoint folder; OSError if unreadable."""
    if os.path.isdir(repo):
        top = [p for p in Path(repo).iterdir() if p.is_file()]
        return sum(weight_files([(p.name, p.stat().st_size) for p in top])), json.loads(Path(repo, "config.json").read_text())
    rev = revision or "main"
    try:
        info = hub_json(f"api/models/{repo}/revision/{rev}?blobs=true")
        cfg = hub_json(f"{repo}/resolve/{rev}/config.json")
    except (URLError, ValueError) as exc:
        raise OSError(f"cannot read {repo} from the Hugging Face Hub: {exc}") from exc
    files = [(s["rfilename"], s.get("size") or 0) for s in info.get("siblings", []) if "/" not in s["rfilename"]]
    return sum(weight_files(files)), cfg


def weight_files(files):
    """Sizes of the top-level weight files vLLM loads; a consolidated copy beside shards is not loaded."""
    safe = [(n, s) for n, s in files if n.endswith(".safetensors")]
    shards = [(n, s) for n, s in safe if not n.startswith("consolidated")]
    picked = shards or safe or [(n, s) for n, s in files if n.endswith(".bin") and "pytorch_model" in n]
    return [s for _, s in picked]


def kv_per_token(cfg, kv_bytes=2, tp=1, context=None):
    """KV bytes per token over all tensor-parallel ranks (each keeps at least one KV head, so vLLM may replicate them).
    A sliding-window layer keeps only its window of a full-length request."""
    text = cfg.get("text_config") or cfg
    layers, window = text["num_hidden_layers"], text.get("sliding_window")
    if context and window and window < context:
        layers -= (text.get("layer_types") or []).count("sliding_attention") * (1 - window / context)
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads") or heads
    head_dim = text.get("head_dim") or text["hidden_size"] // heads
    return int(2 * layers * max(1, kv_heads // tp) * tp * head_dim * kv_bytes)


def flag(m, name):
    args = m.get("vllm_args", [])
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def visible(gpus, env=None, uuids=None):
    """The GPUs vLLM will see, in its order, when CUDA_VISIBLE_DEVICES selects or reorders them."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES") if env is None else env
    if env is None:
        return gpus
    tokens = [t.strip() for t in env.split(",") if t.strip()]
    by_index = {str(g["index"]): g for g in gpus}
    if not all(t.lstrip("-").isdigit() for t in tokens):  # GPU-<uuid> names: map them to indexes
        uuids = {row[1]: row[0] for row in hardware.command("index,uuid") if len(row) == 2} if uuids is None else uuids
        tokens = [uuids.get(t, t) for t in tokens]  # a MIG name stays unknown, so nothing is counted
    out = []
    for t in tokens:
        if t not in by_index:  # CUDA stops at the first invalid entry
            break
        out.append(by_index[t])
    return out


def round_up(tokens, step=4096):
    return -(-tokens // step) * step


def plan(m, longest_prompt, concurrency, gpus=None, facts=hub_facts):
    """Return a dict: fits, context, concurrency, and the numbers behind them (sizes in GiB)."""
    if gpus is None:  # memory in use now is read separately: it must not enter any recorded identity
        used = {row[0]: row[1] for row in hardware.command("index,memory.used") if len(row) == 2}
        gpus = [{**g, "used_mib": used.get(str(g["index"]))} for g in visible(hardware.inventory())]
    if not gpus:
        hint = "nvidia-smi 不存在或沒有回應" if os.environ.get("CUDA_VISIBLE_DEVICES") is None else "CUDA_VISIBLE_DEVICES 沒有選到可辨認的 GPU"
        return {"fits": False, "reason": f"沒有偵測到 GPU（{hint}）"}
    tp = int(flag(m, "--tensor-parallel-size") or 1)
    if tp > len(gpus):
        return {"fits": False, "reason": f"--tensor-parallel-size {tp} 需要 {tp} 張 GPU，只偵測到 {len(gpus)} 張"}
    weight_bytes, cfg = facts(m["hf_repo"], m.get("revision"))
    if not weight_bytes:
        return {"fits": False, "reason": f"{m['hf_repo']} 在 Hub 上找不到 .safetensors 或 pytorch_model 權重檔"}
    text = cfg.get("text_config") or cfg
    stored = DTYPE_BYTES.get(str(text.get("torch_dtype") or cfg.get("torch_dtype") or "auto"), 2)
    runtime = flag(m, "--dtype") or m.get("dtype") or "auto"
    run_bytes = stored if runtime == "auto" else DTYPE_BYTES.get(runtime, 2)
    if not cfg.get("quantization_config"):  # an already-quantized checkpoint loads at its stored size
        quant = flag(m, "--quantization") or m.get("quantization")  # vllm_args wins, as on the server
        weight_bytes = weight_bytes * (1 if quant == "fp8" else run_bytes) // stored
    kv_bytes = 1 if (flag(m, "--kv-cache-dtype") or "auto").startswith("fp8") else run_bytes
    per_token = kv_per_token(cfg, kv_bytes, tp, m.get("context"))
    util = float(flag(m, "--gpu-memory-utilization") or 0.9)
    busy = [g for g in gpus[:tp] if float(g.get("used_mib") or 0) > float(g["capacity_mib"]) * (1 - util) + 512]
    if busy:  # vLLM also refuses to start when the share it asks for is not free
        return {"fits": False, "reason": f"GPU {busy[0]['index']} 已有 {float(busy[0]['used_mib']) / 1024:.1f} GiB 被其他程式"
                                         f"占用，放不下 --gpu-memory-utilization {util}；請先釋放（例如重啟執行階段）"}
    total = min(float(g["capacity_mib"]) for g in gpus[:tp]) * tp * (1 << 20)  # each rank holds an equal shard
    budget = total * util - weight_bytes - OVERHEAD_GIB * GIB * tp
    kv_tokens = int(budget // per_token) if budget > 0 else 0
    longest_prompt += len((m.get("system_prompt") or "").encode("utf-8")) // 3
    model_max = text.get("max_position_embeddings") or 32768
    explicit = m.get("context") or flag(m, "--max-model-len")  # what the server will be started with
    context = int(explicit) if explicit else (min(model_max, round_up(longest_prompt + m["max_tokens"]))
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
    # Heuristic, not a bound: answers mostly stop early, so allow ~2x full-length requests (vLLM queues the rest).
    return {**out, "fits": True, "concurrency": max(1, min(concurrency, 2 * kv_tokens // context))}


def prompt_tokens(qs):
    """Conservative token estimate of the longest prompt: one token per 3 UTF-8 bytes, plus chat overhead."""
    return max((len(q["prompt"].encode("utf-8")) // 3 + 64 + 4096 * len(q.get("images", [])) for q in qs.values()), default=0)


def describe(name, p):
    head = f"{name}: {p.get('gpu', '?')} {p.get('gpu_gib', '?')} GiB，權重約 {p.get('weights_gib', '?')} GiB，" \
           f"KV 可放約 {p.get('kv_tokens', '?')} tokens，context {p.get('context', '?')}"
    return head + (f"，併發上限 {p['concurrency']}" if p.get("fits") else f" → 放不下：{p['reason']}")
