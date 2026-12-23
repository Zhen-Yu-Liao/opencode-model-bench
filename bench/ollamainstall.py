"""Install the Ollama release a model JSON pins, with the official installer."""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

from . import status

INSTALLER = "https://ollama.com/install.sh"  # OLLAMA_VERSION picks the release it installs


def installed():
    try:
        found = shutil.which("ollama")
        out = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=20) if found else None
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.findall(r"version is (\S+)", (out.stdout + out.stderr) if out else "")
    return found[-1] if found else None  # without a server it prints a warning, then the client version


def run_installer(version, log):
    if not shutil.which("zstd") and shutil.which("apt-get"):  # recent releases are .tar.zst archives
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as tmp, open(log, "a", encoding="utf-8") as out:
        script = Path(tmp, "install.sh")
        with urlopen(INSTALLER, timeout=60) as response:
            script.write_bytes(response.read())
        try:  # the official installer over HTTPS, run as Ollama documents; the version is checked afterwards
            subprocess.run(["sh", str(script)], env={**os.environ, "OLLAMA_VERSION": version},  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                           stdout=out, stderr=subprocess.STDOUT, timeout=1800)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"installing Ollama {version} took over 30 minutes; see {log}") from None
    if installed() != version:
        raise RuntimeError(f"Ollama {version} did not install (found {installed()}); see {log}")


def install(version, log):
    key, label = "ollama:install", f"安裝 Ollama {version}"
    if installed() == version:
        return status.emit(key, label, note="已安裝", state="done", force=True)
    status.emit(key, label, note="下載並執行官方安裝程式", force=True)
    try:
        run_installer(version, log)
    except Exception as exc:
        status.emit(key, label, note=f"安裝失敗：{exc}"[:300], state="failed")
        raise
    status.emit(key, label, note="安裝完成", state="done")
