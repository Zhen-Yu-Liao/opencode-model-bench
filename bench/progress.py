"""Progress lines that work in both a terminal and a Colab cell."""
from collections import Counter
from time import time
from uuid import uuid4

from .data import canonical
from .status import emit, panel

WORDS = {"ok": "完成", "truncated": "截斷", "timeout": "逾時", "infra_error": "連線錯誤", "request_error": "請求錯誤",
         "auth": "認證錯誤", "quota": "額度錯誤", "setup_error": "環境錯誤", "skipped": "略過"}


class Progress:
    def __init__(self, path, label, total, pending, title=None):
        self.path, self.label, self.total = path, label, total
        self.done = total - pending
        self.segment = uuid4().hex
        self.title, self.tally = title or label, Counter()  # the panel's row name; statuses seen this session

    def record(self, event, message, job=None, status=None):
        meta = {"time_unix": time(), "segment": self.segment, "event": event, "label": self.label,
                "checkpointed": self.done, "total": self.total, "status": status, "job": job}
        with self.path.open("a", encoding="utf-8") as log:
            log.write(canonical(meta) + "\n")
        if status:
            self.tally[status] += 1
        if panel():
            return self.show(event, message)
        filled = 20 * self.done // self.total if self.total else 20
        bar = "#" * filled + "." * (20 - filled)
        print(f"{self.label} [{bar}] {self.done}/{self.total} | {message}", flush=True)

    def show(self, event, message):
        counts = " · ".join(f"{WORDS.get(k, k)} {n}" for k, n in self.tally.most_common())
        state = {"blocked": "failed", "finished": "done"}.get(event, "running")
        if event != "blocked" and self.done >= self.total:
            state = "done"
        note = f"本次：{counts}" if counts else message
        if event in {"start", "blocked"}:
            note = message
        emit(self.label, self.title, self.done, self.total, "題", note, state, force=event != "saved")
