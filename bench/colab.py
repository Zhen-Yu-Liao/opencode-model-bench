"""Forward child output through the notebook kernel; status events become a live progress panel."""
import os
import signal
import subprocess

from .panel import Panel


def stream(cmd, panel=None, title="進度", **kwargs):
    """Run cmd, printing its output; lines from bench.status update `panel` (a new one titled `title` if None)."""
    own = panel is None
    panel = panel or Panel(title)
    env = kwargs.pop("env", None)
    env = {**(os.environ if env is None else env), "BENCH_PANEL": "1", "PYTHONUNBUFFERED": "1"}  # {} stays empty
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1,
                          start_new_session=True, env=env, **kwargs) as proc:
        try:
            for line in proc.stdout:
                if not panel.feed(line.rstrip("\n")):
                    print(line, end="", flush=True)
            return subprocess.CompletedProcess(cmd, proc.wait())
        except BaseException:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
        finally:
            if own:
                panel.close()
