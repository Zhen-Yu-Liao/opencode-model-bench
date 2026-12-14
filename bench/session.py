"""Capture CLI-visible events and best-effort native session JSON."""
import json
import os
import re
import signal
import subprocess
from threading import Thread
from time import perf_counter


def parse(line):
    try:
        item = json.loads(line)
    except ValueError:
        return {}
    return item if isinstance(item, dict) else {}


def execute(cmd, work, env, timeout):
    out, err, timed = [], [], {}
    session_id = None
    started = perf_counter()

    def consume(stream, dest):
        nonlocal session_id
        for line in stream:
            dest.append(line)
            if dest is not out:
                continue
            event = parse(line)
            if not event:
                continue
            now = round(perf_counter() - started, 6)
            timed.setdefault("cli_first_event_s", now)
            sid = event.get("sessionID")
            if isinstance(sid, str) and re.fullmatch(r"ses_[A-Za-z0-9_-]+", sid):
                session_id = sid
            if event.get("type") == "text" and (event.get("part") or {}).get("text"):
                timed.setdefault("cli_first_visible_event_s", now)

    state = None
    with subprocess.Popen(cmd, cwd=work, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                          errors="replace") as proc:
        threads = [Thread(target=consume, args=(proc.stdout, out)),
                   Thread(target=consume, args=(proc.stderr, err))]
        for thread in threads:
            thread.start()
        try:
            proc.wait(timeout=timeout)
            for thread in threads:
                thread.join(timeout=max(0, timeout - (perf_counter() - started)))
            if any(thread.is_alive() for thread in threads):
                raise subprocess.TimeoutExpired(cmd, timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "timeout"
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            for thread in threads:
                thread.join()
    return ("".join(out), "".join(err), proc.returncode, state, session_id, {
        "wall_s": round(perf_counter() - started, 6), **timed})


def export(path, sid, work, env, logs, redact):
    if not sid:
        return "no_session_id"
    try:
        run = subprocess.run([path, "session", "export", sid, "--standalone"],
                             cwd=work, env=env, capture_output=True, text=True,
                             stdin=subprocess.DEVNULL, timeout=12, check=False, errors="replace")
    except (OSError, subprocess.TimeoutExpired, KeyboardInterrupt):
        return "export_unavailable"
    if run.returncode:
        return "export_failed"
    # Redact string values after parsing so escaping cannot hide a known key.
    try:
        value = json.loads(run.stdout)
    except ValueError:
        return "non_json_export"
    if not isinstance(value, dict) or not value.get("messages"):
        return "empty_export"

    def scrub(item):
        if isinstance(item, str):
            return redact(item)
        if isinstance(item, list):
            return [scrub(x) for x in item]
        if isinstance(item, dict):
            return {redact(k): scrub(v) for k, v in item.items()}
        return item

    (logs / "session.json").write_text(json.dumps(scrub(value), ensure_ascii=False) + "\n", encoding="utf-8")
    return "exported_private"
