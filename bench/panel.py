"""The live progress panel in a notebook cell: one row per stage, updated in place.

Fed with the events of `bench.status` (from a child process's output, or called directly in the notebook). Each
row shows what the stage is, a bar with counts, time spent and time left, and its latest status line. Time left
is estimated from progress made since this panel saw the stage start, so answers resumed from an earlier run do not
make the estimate look faster than it is. Without IPython the panel prints plain lines instead.
"""
import html
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import status

ICON = {"waiting": "○", "running": "◐", "done": "✓", "failed": "✗", "warning": "!"}
CSS = "<style>" + (Path(__file__).parent / "panel.css").read_text(encoding="utf-8") + "</style>"


class Panel:
    def __init__(self, title="進度", out=None):
        self.title, self.rows, self.started, self.handle, self.shown = title, {}, time.time(), None, 0.0
        self.out = out  # tests pass a list; None means a notebook display (or print where there is none)
        self.ticker, self.closed, self.lock = None, threading.Event(), threading.RLock()

    def feed(self, line):
        """Take one output line; True when it was a status event (and so should not be printed)."""
        if not line.startswith(status.MARK):
            return False
        try:
            event = json.loads(line[len(status.MARK):])
        except ValueError:
            return False
        self.take(event)
        return True

    def take(self, event):
        self.update(**{k: event.get(k) for k in ("key", "label", "done", "total", "unit", "note", "state")})

    @contextmanager
    def attached(self):
        """bench.status events emitted inside the block (in this process) draw on this panel."""
        previous, status.sink = status.sink, self.take
        try:
            yield self
        finally:
            status.sink = previous

    def update(self, key, label, done=None, total=None, unit="", note="", state="running"):
        with self.lock:  # the ticker thread renders too
            self._update(key, label, done, total, unit, note, state)

    def _update(self, key, label, done, total, unit, note, state):
        now = time.time()
        row = self.rows.setdefault(key, {"first": now, "base": done, "ended": None})
        if row["base"] is None and done is not None:
            row["first"], row["base"] = now, done
        if state in {"done", "failed", "warning"} and row["ended"] is None:
            row["ended"] = now
        if state == "running":
            row["ended"] = None
        row.update(label=label, done=done, total=total, unit=unit or "", note=note or "", state=state, seen=now)
        self.render(force=state != "running" or (total is not None and done is not None and done >= total))

    def eta(self, row):
        done, total, base = row["done"], row["total"], row["base"]
        if row["state"] != "running" or not total or done is None or base is None or done <= base:
            return None
        rate = (done - base) / max(time.time() - row["first"], 1e-6)
        return (total - done) / rate

    def numbers(self, row):
        done, total, unit = row["done"], row["total"], row["unit"]
        spent = (row["ended"] or time.time()) - row["first"]
        parts = []
        if total:
            pct = 100 * min(done or 0, total) / total
            parts.append(f"{status.amount(done, unit)}/{status.amount(total, unit)} {unit} ({pct:.0f}%)".replace("  ", " "))
        elif done is not None:
            parts.append(f"{status.amount(done, unit)} {unit}".strip())
        parts.append(f"已用 {status.clock(spent)}")
        left = self.eta(row)
        if left is not None:
            parts.append(f"剩約 {status.clock(left)}")
        return " · ".join(parts)

    def html(self):
        rows = []
        for row in self.rows.values():
            total, done = row["total"], row["done"]
            if total:
                bar = f'<div class="fill" style="width:{100 * min(done or 0, total) / total:.1f}%"></div>'
            else:  # no total: a moving block while it runs
                bar = '<div class="fill busy"></div>' if row["state"] == "running" else '<div class="fill" style="width:100%"></div>'
            note = f'<div class="note">{html.escape(row["note"])}</div>' if row["note"] else ""
            rows.append(f'<div class="row {row["state"]}"><div class="head"><span>{ICON[row["state"]]}</span>'
                        f'<span class="lab">{html.escape(row["label"])}</span><span class="num">'
                        f'{html.escape(self.numbers(row))}</span></div><div class="track">{bar}</div>{note}</div>')
        top = f"{html.escape(self.title)} · 總用時 {status.clock(time.time() - self.started)}"
        return f'{CSS}<div class="bp"><div class="top">{top}</div>{"".join(rows)}</div>'

    def render(self, force=False):
        if not force and time.time() - self.shown < 0.5:
            return
        self.shown = time.time()
        if self.out is not None:
            self.out.append(self.html())
            return
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display
            notebook = get_ipython() is not None
        except ImportError:
            notebook = False
        if not notebook:  # a plain terminal: print the row that changed
            latest = max(self.rows.values(), key=lambda r: r["seen"])
            print(status.plain(latest), flush=True)
            return
        if self.handle is None:
            self.handle = display(HTML(self.html()), display_id=True)
            self.ticker = threading.Thread(target=self.tick, daemon=True)  # keeps "已用" moving between events
            self.ticker.start()
        else:
            self.handle.update(HTML(self.html()))

    def tick(self):
        while not self.closed.wait(2):
            with self.lock:
                if any(r["state"] == "running" for r in self.rows.values()):
                    self.render()

    @contextmanager
    def step(self, key, label, note=""):
        """A stage run here in the notebook: running while the block runs, then done, or failed with the error."""
        self.update(key, label, note=note)
        try:
            yield
        except BaseException as exc:
            self.update(key, label, note=f"失敗：{type(exc).__name__}: {exc}"[:240], state="failed")
            raise
        self.update(key, label, note=note, state="done")

    def close(self):
        self.closed.set()
        with self.lock:
            if self.rows:
                self.render(force=True)
