"""One memory cap for everything a sandboxed run starts, via a cgroup when this machine lets us make one.

RLIMIT_DATA only caps each process, so many processes together could still fill the machine's RAM. A cgroup
caps their total. cgroup v1 (a memory hierarchy we can write to) and v2 (a delegated subtree with the memory
controller enabled) are tried; otherwise `active` is False and only the per-process limit applies.
"""
import os
import uuid
from pathlib import Path

ROOT = Path("/sys/fs/cgroup")


def own(controller):
    """This process's cgroup path for `controller` ("" means the unified v2 hierarchy), or None."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        _, names, path = line.split(":", 2)
        if (controller in names.split(",")) if controller else names == "":
            return path
    return None


class Cap:
    """Context manager: a fresh cgroup limited to `mb` MiB; `join()` runs in the child before it execs."""

    def __init__(self, mb):
        self.mb, self.dir, self.kind = mb, None, None

    def __enter__(self):
        if self.mb:
            for make in (self.v1, self.v2):
                try:
                    make(f"bench-{uuid.uuid4().hex[:12]}")
                    break
                except (OSError, ValueError, TypeError):
                    self.close()
        return self

    def v1(self, name):
        path = own("memory")
        if path is None:
            raise ValueError("no cgroup v1 memory hierarchy")
        self.dir = ROOT / "memory" / path.lstrip("/") / name
        self.dir.mkdir()
        (self.dir / "memory.limit_in_bytes").write_text(str(self.mb << 20))
        swap = self.dir / "memory.memsw.limit_in_bytes"  # RAM plus swap, where swap accounting is on
        if swap.exists():
            swap.write_text(str(self.mb << 20))
        self.kind = "cgroup v1"

    def v2(self, name):
        path = own("")
        if path is None:
            raise ValueError("no cgroup v2 hierarchy")
        parent = ROOT / path.lstrip("/")
        if "memory" not in (parent / "cgroup.subtree_control").read_text().split():
            raise ValueError("memory controller not delegated here")
        self.dir = parent / name
        self.dir.mkdir()
        (self.dir / "memory.max").write_text(str(self.mb << 20))
        swap = self.dir / "memory.swap.max"
        if swap.exists():
            swap.write_text("0")
        self.kind = "cgroup v2"

    @property
    def active(self):
        return self.kind is not None

    def label(self):
        return f"{self.mb} MiB total ({self.kind})" if self.active else "per process only"

    def join(self):
        if self.active:  # moves the child (and so everything it starts) into the cgroup
            (self.dir / "cgroup.procs").write_text(str(os.getpid()))

    def close(self):
        if self.dir is not None:
            try:
                self.dir.rmdir()  # empty once the sandbox's process tree is gone
            except OSError:
                pass
        self.dir, self.kind = None, None

    def __exit__(self, *exc):
        self.close()
