"""User-facing tags do not influence model identity or checkpoint selection."""
import re
from collections import Counter


def slug(value, fallback):
    return re.sub(r"[^a-z0-9.]+", "-", value.lower()).strip("-.")[:40].rstrip("-.") or fallback


def tag(profile, version, runtime):
    model = profile["id"] if profile["route"] == "demo" else (
        profile.get("model", "").split("#", 1)[0].rsplit("/", 1)[-1] or profile["id"])
    gpu_names = [slug(re.sub(r"^(?:(?:nvidia|tesla|geforce)\s+)+", "", g["name"], flags=re.I), "gpu")
                 for g in runtime.get("gpus") or []]
    gpu = "-".join(f"{n}x-{k}" if n > 1 else k for k, n in sorted(Counter(gpu_names).items()))
    if not gpu:
        gpu = "demo" if profile["route"] == "demo" else "gpu-unknown"
    return f"{slug(model, 'model')}-{version}-{slug(gpu, 'gpu-unknown')}"
