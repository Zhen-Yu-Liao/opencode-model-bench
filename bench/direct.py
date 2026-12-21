"""Streaming client for one OpenAI-compatible chat completion, with client-side timings."""
import http.client
import json
import os
import re
import time
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

INFRA = {"infra_error", "auth", "quota"}
THINK = re.compile(r"<think>.*?</think>", re.S)


def endpoint(model):
    url = os.environ.get(model.get("base_url_env", ""), "") or model.get("base_url", "")
    parts = urlsplit(url)
    loopback = parts.scheme == "http" and parts.hostname in {"127.0.0.1", "localhost", "::1"}
    if not (loopback or (parts.scheme == "https" and parts.hostname)) or parts.username or parts.password:
        raise ValueError(f"{model['id']}: base_url must be HTTPS or a loopback HTTP address")
    return url.rstrip("/")


def body(model, prompt):
    """prompt is one user message, or a whole conversation as a list of chat messages."""
    messages = list(prompt) if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    req = {"model": model["served_name"], "stream": True, "stream_options": {"include_usage": True},
           "messages": messages}
    if model.get("system_prompt"):
        req["messages"].insert(0, {"role": "system", "content": model["system_prompt"]})
    req.update(model.get("sampling", {}))
    if model.get("max_tokens"):
        req["max_tokens"] = model["max_tokens"]
    if model.get("chat_template_kwargs"):
        req["chat_template_kwargs"] = model["chat_template_kwargs"]
    return req


def classify(code):
    if code in {401, 403}:
        return "auth"
    if code == 429:
        return "quota"
    return "infra_error" if code >= 500 or code == 408 else "request_error"  # 408: the server timed out


def split_thinking(text):
    """Remove inline <think> blocks when the server has no reasoning parser."""
    inline = "".join(m.group(0)[7:-8] for m in THINK.finditer(text))
    text = THINK.sub("", text)
    if "</think>" in text:  # the chat template opened the block, so only its end is in the output
        head, _, text = text.rpartition("</think>")
        inline += head
    return text.strip(), inline


def chat(model, prompt, timeout):
    key = os.environ.get(model.get("api_key_env", ""), "")
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    req = Request(endpoint(model) + "/chat/completions", json.dumps(body(model, prompt)).encode(), headers)
    start = time.perf_counter()
    first, content, reasoning, finish, usage = None, [], [], None, None
    try:
        with urlopen(req, timeout=timeout) as response:
            for raw in response:
                if time.perf_counter() - start > timeout:  # heartbeats must not outlive the deadline
                    return result("timeout", start, first, content, reasoning, finish, usage)
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:") and line[5:].strip() == "[DONE]":
                    break  # some servers keep the connection open after the end marker
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                if not isinstance(event, dict) or event.get("error"):
                    raise ValueError(str(event.get("error") if isinstance(event, dict) else event)[:200])
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    text = delta.get("content") or ""
                    if (think or text) and first is None:
                        first = time.perf_counter() - start
                    reasoning.append(think)
                    content.append(text)
                    finish = choice.get("finish_reason") or finish
    except HTTPError as exc:
        return {**result(classify(exc.code), start, first, content, reasoning, finish, usage),
                "error": f"HTTP {exc.code}"}
    except (URLError, ConnectionError, http.client.HTTPException) as exc:  # e.g. a chunk cut short
        return {**result("infra_error", start, first, content, reasoning, finish, usage), "error": str(exc)}
    except TimeoutError:
        return result("timeout", start, first, content, reasoning, finish, usage)
    except ValueError as exc:
        return {**result("infra_error", start, first, content, reasoning, finish, usage),
                "error": f"bad stream: {exc}"}
    if finish is None:  # the stream ended without a finish reason: the server dropped the connection
        return {**result("infra_error", start, first, content, reasoning, finish, usage), "error": "incomplete stream"}
    return result("ok", start, first, content, reasoning, finish, usage)


def result(status, start, first, content, reasoning, finish, usage):
    text, parsed = "".join(content), "".join(reasoning)
    answer, inline = (text.strip(), "") if parsed else split_thinking(text)  # the server already split them
    status = "truncated" if status == "ok" and finish == "length" else status
    usage = usage or {}
    total = time.perf_counter() - start
    out_tokens = usage.get("completion_tokens")
    decode = total - first if first is not None else None
    return {"status": status, "answer": answer, "reasoning": parsed + inline,
            "finish_reason": finish, "ttft_s": first, "total_s": total,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": out_tokens,
            "output_tok_s": out_tokens / decode if out_tokens and decode else None}
