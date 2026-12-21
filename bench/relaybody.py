"""What the relay sends upstream: the agent's request with the model JSON's settings on top."""
import json
import socket
from urllib.request import HTTPRedirectHandler, build_opener

MAX_BODY = 16 << 20  # a whole long conversation fits; anything bigger is refused before it is read
CHAT = "/chat/completions"  # the only call the agent may make with the API key


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_):  # a redirect would carry the API key to another host
        return None


OPENER = build_opener(NoRedirect)


def request_body(model, body):
    """The agent's request with the model JSON's settings on top: same sampling as the single-turn questions."""
    body = {**body, "model": model["served_name"]}
    if model.get("system_prompt") and isinstance(body.get("messages"), list):
        body["messages"] = with_system(model["system_prompt"], body["messages"])
    body.update(model.get("sampling", {}))
    if model.get("max_tokens"):
        body.pop("max_completion_tokens", None)
        body["max_tokens"] = model["max_tokens"]
    if model.get("chat_template_kwargs"):
        body["chat_template_kwargs"] = model["chat_template_kwargs"]
    return body


def with_system(prompt, messages):
    """The model JSON's system prompt first, merged into OpenCode's own system message (one system message)."""
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        first, content = messages[0], messages[0].get("content")
        merged = [{"type": "text", "text": prompt}, *content] if isinstance(content, list) else f"{prompt}\n\n{content}"
        return [{**first, "content": merged}, *messages[1:]]
    return [{"role": "system", "content": prompt}, *messages]


def output(line):
    """True for a stream event that carries generated text, reasoning or a tool call."""
    try:
        choices = json.loads(line[5:]).get("choices") or [] if line.startswith(b"data:") else []
    except (ValueError, AttributeError):
        return False
    return any(isinstance(c, dict) and any((c.get("delta") or {}).get(k) for k in
                                           ("content", "reasoning_content", "reasoning", "tool_calls")) for c in choices)


def cut(response):
    """Shut the upstream socket down; closing the response itself can block on the reader's lock."""
    try:
        response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
    except (AttributeError, OSError):
        pass


def stream_error(line):
    """The message of an SSE error event (an upstream failure sent inside a 200 stream), else None."""
    if not line.startswith(b"data:") or b'"error"' not in line:
        return None
    try:
        event = json.loads(line[5:])
    except ValueError:
        return None
    error = event.get("error") if isinstance(event, dict) else None
    return str(error.get("message", error) if isinstance(error, dict) else error)[:200] if error else None


def usage(line):
    try:
        return json.loads(line[5:]).get("usage") or {}
    except (ValueError, AttributeError):
        return {}


def drain(stream, size, cap=64 << 20):
    """Read and drop a request body the relay refuses (up to `cap` bytes)."""
    left = min(size, cap)
    while left > 0 and (chunk := stream.read(min(left, 1 << 16))):
        left -= len(chunk)
