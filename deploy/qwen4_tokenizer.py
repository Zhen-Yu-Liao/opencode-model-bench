"""Put Qwen4's compatible tokenizer where its model JSON expects it (vLLM cannot load the repository's default one)."""
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

DEST = Path("/opt/bench/q4-tokenizer")
CONFIGS = ("config.json", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")

source = Path(snapshot_download("Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
                                allow_patterns=["tokenizer-compat/*", "*.json"]))
shutil.rmtree(DEST, ignore_errors=True)
shutil.copytree(source / "tokenizer-compat", DEST)
for name in CONFIGS:
    shutil.copy(source / name, DEST)
print(DEST)
