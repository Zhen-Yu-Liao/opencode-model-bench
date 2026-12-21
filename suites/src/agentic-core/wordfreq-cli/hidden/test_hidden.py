import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent  # inputs are read here, before any solution code runs
SAMPLE, STOP = (HERE / "sample.txt").read_text(encoding="utf-8"), (HERE / "stop.txt").read_text(encoding="utf-8")


def run(*args):
    return subprocess.run([sys.executable, "wordfreq.py", *args], capture_output=True, text=True, timeout=30)


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_counts_order_and_tokens(tmp_path):
    f = write(tmp_path, "a.txt", "B a b, A-b don't CAFÉ 9lives a")
    out = run(f)
    assert out.returncode == 0
    assert out.stdout.splitlines() == ["a 3", "b 3", "caf 1", "don 1", "lives 1", "t 1"]


def test_top_min_length_and_ignore(tmp_path):
    f = write(tmp_path, "a.txt", "the cat and the hat and the bat sat")
    stop = write(tmp_path, "stop.txt", "THE\n\nsat\n")
    assert run(f, "--top", "2").stdout.splitlines() == ["the 3", "and 2"]
    assert run(f, "--ignore", stop, "--min-length", "3").stdout.splitlines() == ["and 2", "bat 1", "cat 1", "hat 1"]


def test_errors_and_empty(tmp_path):
    missing = str(tmp_path / "nope.txt")
    out = run(missing)
    assert out.returncode == 2 and f"error: cannot read {missing}" in out.stderr
    f = write(tmp_path, "a.txt", "x y")
    assert run(f, "--ignore", missing).returncode == 2
    assert run(f, "--top", "0").returncode == 2
    empty = run(f, "--min-length", "5")
    assert empty.returncode == 0 and empty.stdout == ""


def test_sample_file(tmp_path):
    sample, stop = write(tmp_path, "sample.txt", SAMPLE), write(tmp_path, "stop.txt", STOP)
    lines = run(sample, "--ignore", stop, "--top", "3").stdout.splitlines()
    assert lines == ["fox 3", "quick 3", "dog 2"]
