"""Translate between OpenAI chat completions and Ollama's native /api/chat (requests one way, stream events back)."""
import json
import time
from uuid import uuid4

from . import ollamacfg

OPTION = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p", "seed": "seed",
          "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty", "stop": "stop",
          "repetition_penalty": "repeat_penalty", "max_tokens": "num_predict", "max_completion_tokens": "num_predict"}


def text(content):
    if isinstance(content, list):  # OpenAI content parts: only text reaches a text benchmark
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content if isinstance(content, str) else ""


def images(content):
    """Base64 bodies of the data-URI image parts, as the native API takes them (their place in the text is lost)."""
    urls = [(p.get("image_url") or {}).get("url", "") for p in content if isinstance(p, dict)] if isinstance(content, list) else []
    return [u.split(";base64,", 1)[1] for u in urls if u.startswith("data:image/") and ";base64," in u]


def messages(items):
    out, names = [], {}  # names: tool_call_id -> function name, for the native tool_name field
    for m in items if isinstance(items, list) else []:
        if not isinstance(m, dict):
            continue
        role = "system" if m.get("role") == "developer" else m.get("role")
        msg = {"role": role, "content": text(m.get("content"))}
        pictures = images(m.get("content"))
        if pictures:
            msg["images"] = pictures
        if role == "assistant":
            thinking = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(thinking, str) and thinking:
                msg["thinking"] = thinking  # earlier reasoning goes back to the model, as its template expects
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                try:
                    args = json.loads(f.get("arguments") or "{}") if isinstance(f.get("arguments"), str) else f.get("arguments")
                except ValueError:
                    args = {}
                names[c.get("id")] = f.get("name")
                calls.append({"function": {"name": f.get("name"), "arguments": args if isinstance(args, dict) else {}}})
            if calls:
                msg["tool_calls"] = calls
        elif role == "tool":
            msg["tool_name"] = names.get(m.get("tool_call_id")) or m.get("name") or ""
        out.append(msg)
    return out


def native(model, body):
    req = {"model": model["ollama_model"], "messages": messages(body.get("messages")), "stream": True,
           "keep_alive": -1, "options": ollamacfg.request_options(model)}
    for key, option in OPTION.items():
        if body.get(key) is not None:
            req["options"][option] = body[key]
    if body.get("tools"):
        req["tools"] = body["tools"]
    if model.get("think") is not None:
        req["think"] = model["think"]
    if (body.get("response_format") or {}).get("type") == "json_object":
        req["format"] = "json"
    return req


def events(lines, name):
    """OpenAI chunks for the native stream; stops without a finish reason if the stream ends early."""
    base = {"id": f"chatcmpl-{uuid4().hex}", "object": "chat.completion.chunk", "created": int(time.time()), "model": name}
    calls = 0
    for item in lines:
        if item.get("error"):
            yield {"error": {"message": str(item["error"])[:500]}}
            return
        msg, delta = item.get("message") or {}, {}
        if msg.get("thinking"):
            delta["reasoning_content"] = msg["thinking"]
        if msg.get("content"):
            delta["content"] = msg["content"]
        tool_calls = []
        for c in msg.get("tool_calls") or []:
            f = c.get("function") or {}
            tool_calls.append({"index": calls, "id": c.get("id") or f"call_{uuid4().hex[:12]}", "type": "function",
                               "function": {"name": f.get("name"), "arguments": json.dumps(f.get("arguments") or {}, ensure_ascii=False)}})
            calls += 1
        if tool_calls:
            delta["tool_calls"] = tool_calls
        if delta:
            yield {**base, "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None}]}
        if item.get("done"):
            reason = "length" if item.get("done_reason") == "length" else ("tool_calls" if calls else "stop")
            yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
            prompt, completion = item.get("prompt_eval_count") or 0, item.get("eval_count") or 0
            yield {**base, "choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                                    "total_tokens": prompt + completion}}
            return


def collect(chunks):
    """One chat.completion for a request that did not ask for a stream."""
    content, reasoning, calls, finish, usage = [], [], [], None, {}
    for c in chunks:
        if "error" in c:
            return c
        usage = c.get("usage") or usage
        for choice in c["choices"]:
            d = choice["delta"]
            content.append(d.get("content", ""))
            reasoning.append(d.get("reasoning_content", ""))
            calls += d.get("tool_calls", [])
            finish = choice["finish_reason"] or finish
    message = {"role": "assistant", "content": "".join(content), "reasoning_content": "".join(reasoning) or None,
               **({"tool_calls": calls} if calls else {})}
    return {"object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage}
