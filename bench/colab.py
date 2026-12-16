"""Forward child output through the notebook kernel."""
import signal
import subprocess


def stream(cmd, **kwargs):
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1,
                          start_new_session=True, **kwargs) as proc:
        try:
            for line in proc.stdout:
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
