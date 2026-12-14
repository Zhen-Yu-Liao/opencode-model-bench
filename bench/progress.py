"""Progress lines that work in both a terminal and a Colab cell."""
from time import time
from uuid import uuid4

from .data import canonical


class Progress:
    def __init__(self, path, label, total, pending):
        self.path, self.label, self.total = path, label, total
        self.done = total - pending
        self.segment = uuid4().hex

    def record(self, event, message, job=None, status=None):
        meta = {"time_unix": time(), "segment": self.segment, "event": event, "label": self.label,
                "checkpointed": self.done, "total": self.total, "status": status, "job": job}
        with self.path.open("a", encoding="utf-8") as log:
            log.write(canonical(meta) + "\n")
        filled = 20 * self.done // self.total
        bar = "#" * filled + "." * (20 - filled)
        print(f"{self.label} [{bar}] {self.done}/{self.total} | {message}", flush=True)
