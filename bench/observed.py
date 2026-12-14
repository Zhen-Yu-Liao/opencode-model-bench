import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from .hardware import inventory, local_endpoint


def get(url, key=None):
    try:
        request = Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
        with urlopen(request, timeout=3) as response:
            return json.load(response)
    except (OSError, URLError, ValueError):
        return {}


def inspect(profile, endpoint, key=None):
    if profile["route"] != "compatible":
        return {}
    base = endpoint.rstrip("/").removesuffix("/v1")
    model = profile["model"].split("/", 1)[1].split("#", 1)[0]
    engine = profile.get("engine")
    version, digest = None, None
    if engine in {"ollama", "vllm"}:
        version = get(base + ("/api/version" if engine == "ollama" else "/version"), key).get("version")
    if engine == "ollama":
        match = [m for m in get(base + "/api/tags", key).get("models", []) if m.get("name") == model]
        digest = match[0].get("digest") if match else None
    return {"engine_version_reported": version, "model_digest_reported": digest,
            "model_host_gpus": inventory() if local_endpoint(endpoint) else None}
