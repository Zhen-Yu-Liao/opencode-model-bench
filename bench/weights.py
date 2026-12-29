"""What a vLLM server is doing while it starts: weight download from the Hugging Face cache, then its own log.

vLLM downloads the weights itself and writes everything to engine.log, so without this the notebook shows nothing
for many minutes. `Watch` is called about once a second while the server is not ready yet.
"""
import os
import re
import shutil
import time
from pathlib import Path

from . import fit, status

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PREFIX = re.compile(r"^(\(\w+ pid=\d+\)\s*)?(INFO|WARNING|ERROR|DEBUG)\s+\S+\s+\S+\s+(\[[^\]]*\]\s*)?")


def cache_dir(repo):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    return Path(hub) / ("models--" + repo.replace("/", "--"))


def size(folder):
    """Bytes under blobs/ (finished files and *.incomplete ones); snapshots/ only links to them."""
    total = 0
    for root, _, files in os.walk(Path(folder) / "blobs"):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name), follow_symlinks=False).st_size
            except OSError:
                pass
    return total


def last_line(log, width=150):
    """The latest readable line of a log (progress bars redraw with \\r), without colour codes or the log prefix."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.path.getsize(log) - 8192))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    for line in reversed(re.split(r"[\r\n]+", ANSI.sub("", tail))):
        line = PREFIX.sub("", line.strip())
        if line:
            return line if len(line) <= width else line[:width - 1] + "…"
    return ""


def free(repo):
    """Delete a downloaded model from the cache; False if it was not there."""
    folder = cache_dir(repo)
    if not folder.is_dir():
        return False
    shutil.rmtree(folder, ignore_errors=True)
    sweep(folder.parent)
    return True


def sweep(hub, young_s=600):
    """Newer Hub clients keep the bytes in one shared <hub>/blobs, so removing a model folder frees nothing by itself:
    delete the shared files no model folder uses any more, except recent ones (a download may still be running)."""
    used = set()
    for model in hub.glob("models--*"):
        for path in model.rglob("*"):
            if path.is_file():
                used.add((path.stat().st_dev, path.stat().st_ino))
    for path in (hub / "blobs").rglob("*"):
        if path.is_file() and not path.is_symlink():
            info = path.stat()
            if (info.st_dev, info.st_ino) not in used and time.time() - info.st_mtime > young_s:
                path.unlink()


class Watch:
    def __init__(self, m, log, facts=None):
        self.m, self.log, self.repo = m, log, m["hf_repo"]
        self.local = os.path.isdir(self.repo)
        self.expected = None
        if not self.local:
            try:
                self.expected = (facts or fit.hub_facts)(self.repo, m.get("revision"))[0] or None
            except (OSError, KeyError, ValueError):
                pass
        self.downloading, self.up = self.expected is not None, False
        name = m.get("id") or m.get("served_name") or self.repo
        self.dl_key, self.key = f"{name}:download", f"{name}:engine"
        self.dl_label, self.label = f"{name}：下載權重", f"{name}：啟動 vLLM（載入權重、編譯）"
        status.emit(self.key, self.label, note="啟動中", force=True)

    def __call__(self):
        have = 0 if self.local else size(cache_dir(self.repo))
        if self.downloading:
            gb, total = round(have / 1e9, 1), round(self.expected / 1e9, 1)
            if have < self.expected * 0.995:
                status.emit(self.dl_key, self.dl_label, gb, total, "GB", status.disk_note())
                return
            self.downloading = False
            status.emit(self.dl_key, self.dl_label, total, total, "GB", "已在本機", "done")
        extra = f"已下載 {have / 1e9:.1f} GB · " if have and self.expected is None and not self.local else ""
        status.emit(self.key, self.label, note=extra + (last_line(self.log) or "等待伺服器回應"))

    def ready(self, seconds):
        self.up = True
        if self.downloading:
            total = round(self.expected / 1e9, 1)
            status.emit(self.dl_key, self.dl_label, total, total, "GB", "已在本機", "done")
        status.emit(self.key, self.label, note=f"伺服器就緒（{status.clock(seconds)}）", state="done")

    def failed(self, error):
        status.emit(self.key, self.label, note=f"啟動失敗：{error}；詳細記錄在 {self.log}"[:300], state="failed")
