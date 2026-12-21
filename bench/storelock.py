"""One writer per results store: a second run or report on the same store stops instead of mixing files."""
import contextlib
import errno
import fcntl
import os
import socket
from pathlib import Path

BUSY = "another run or report is writing to {store}; wait for it to finish ({how})"


@contextlib.contextmanager
def lock(store):
    path = Path(store, "results", ".writer.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise ValueError(BUSY.format(store=store, how="the lock is held")) from None
            with claimed(path.with_suffix(".owner"), store):  # file systems without flock, e.g. some FUSE mounts
                yield
            return
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def claimed(owner, store):
    """Lock by creating a file; a leftover from a crashed run on this machine is taken over."""
    me = f"{socket.gethostname()} {os.getpid()}"
    for _ in range(2):
        try:
            fd = os.open(owner, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            break
        except FileExistsError:
            take_over(owner, store)
    else:
        raise ValueError(BUSY.format(store=store, how=f"or delete {owner}"))
    os.write(fd, me.encode())
    os.close(fd)
    try:
        yield
    finally:
        owner.unlink(missing_ok=True)


def take_over(owner, store):
    """Remove a dead owner's file. Only one run may try at a time (an exclusive marker file), and it checks
    the owner again while holding the marker, so it never removes a file a live run has just written."""
    busy = ValueError(BUSY.format(store=store, how=f"or delete {owner} if no run is active"))
    marker = owner.with_suffix(".takeover")
    try:
        os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
    except FileExistsError:
        raise busy from None
    try:
        try:
            host, _, pid = owner.read_text(encoding="utf-8").partition(" ")
        except FileNotFoundError:
            return  # released meanwhile: try again
        if host != socket.gethostname() or alive(pid):
            raise busy
        owner.unlink(missing_ok=True)
    finally:
        marker.unlink(missing_ok=True)


def alive(pid):
    try:
        os.kill(int(pid), 0)
    except (ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True
