"""Prepare the machines the agent tasks run in: python -m bench.taskimages --src <downloads> (Linux x86-64, root, Docker).

- a relocatable Python with pytest that is mounted into every task machine (/opt/tbpy)
- the packages a Terminal-Bench test imports (/opt/tbextra/<task>), copied in only after the agent has stopped
- Terminal-Bench machines from Docker Hub, the SpreadsheetBench 2 machine and the SkillsBench machines built here

A build behind a proxy that re-signs TLS needs its certificate: set BENCH_BUILD_CA to the PEM file.
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import public150hard, sheet2
from .dockerenv import EXTRA, PY, PYTHON, docker
from .sources import selection

PYTEST = ("pytest==8.4.1", "pytest-json-ctrf==0.3.5")
CA_ENV = ("SSL_CERT_FILE", "PIP_CERT", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
CA_APT = ("RUN if [ -d /etc/apt ]; then echo 'Acquire::https::CAInfo \"/ca.pem\";' > /etc/apt/apt.conf.d/99ca; "
          "find /etc/apt -name '*.list' -o -name '*.sources' | xargs -r sed -i 's#http://#https://#g'; fi\n")
CLEAN = "/ca.pem /ca.wgetrc /etc/apt/apt.conf.d/99ca"
# What test.sh downloads must already be in the image, because grading has no network: run it once with empty test
# files, then delete every file that run left outside the package folders, so nothing about the tests stays behind.
KEEP = ("/proc/* /sys/* /dev/* /usr/* /var/* /etc/* /root/.cache/* /root/.local/* /root/.config/* /root/.bashrc "
        "/root/.profile /root/.zshrc /root/.bash_profile */site-packages/* /opt/venv/* /ca.* /warm.* /mark").split()
WARM = f"""
USER root
RUN --mount=type=bind,from=verifier,target=/vsrc touch /mark && sleep 1 && mkdir -p /verifier /logs/verifier \\
 && (cd /vsrc && find . -type d -exec mkdir -p /verifier/{{}} \\; && find . -type f -exec touch /verifier/{{}} \\;) \\
 && cp /vsrc/test.sh /verifier/test.sh \\
 && (HOME=/root timeout 500 bash /verifier/test.sh > /warm.log 2>&1 || true) \\
 && tail -c 600 /warm.log && rm -rf /verifier /logs/verifier /warm.log \\
 && find / -xdev -newer /mark -type f {' '.join(f"-not -path '{p}'" for p in KEEP)} -delete && rm -f /mark {CLEAN}
"""


def have(image):
    return docker("image", "inspect", image).returncode == 0


def run(*cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def python():
    if not Path(PY).exists():
        with tempfile.TemporaryDirectory() as tmp:
            run("uv", "python", "install", "--install-dir", tmp, "3.13.14")
            shutil.copytree(next(Path(tmp).glob("cpython-3.13.14-*")), PYTHON, dirs_exist_ok=True)
    run(PY, "-m", "pip", "install", "-q", "--break-system-packages", *PYTEST)


def extras(tests, task):
    """The packages test.sh asks uv for, besides pytest."""
    wanted = re.findall(r"(?:-w|--with)\s+(\S+)", (tests / "test.sh").read_text(encoding="utf-8"))
    folder, wanted = Path(EXTRA, task), [w for w in wanted if not w.startswith("pytest")]
    if wanted and not folder.exists():
        staged = folder.with_name(f".{task}.part")
        shutil.rmtree(staged, ignore_errors=True)
        run(PY, "-m", "pip", "install", "-q", "--break-system-packages", "--target", staged, *wanted)
        staged.rename(folder)


def terminalbench(src):
    root, works = Path(src) / "terminalbench/tasks", set(selection("terminalbench"))
    found = public150hard.eligible(root)
    for level, n in (("medium", 6), ("hard", 4)):
        for name, _, image in [x for x in found[level] if x[0] in works][:n]:
            extras(root / name / "tests", name)
            if not have(image):
                run("docker", "pull", "-q", image)


def build(context, tag, *args):
    """docker build; with BENCH_BUILD_CA the certificate is there during the build only."""
    ca, proxy = os.environ.get("BENCH_BUILD_CA"), []
    if ca:
        shutil.copy(ca, context / "ca.pem")
        (context / "ca.wgetrc").write_text("ca_certificate=/ca.pem\n")
        lines = "".join(f"ARG {k}=/ca.pem\n" for k in CA_ENV) + "ARG WGETRC=/ca.wgetrc\nARG UV_NATIVE_TLS=1\n"
        ignore, file = context / ".dockerignore", context / "Dockerfile"
        if ignore.exists():
            ignore.write_text(ignore.read_text() + "\n!ca.pem\n!ca.wgetrc\n")
        file.write_text(re.sub(r"^(FROM .*)$", lambda m: f"{m[1]}\nUSER root\nCOPY ca.pem ca.wgetrc /\n{lines}{CA_APT}",
                               file.read_text(), flags=re.M) + f"\nUSER root\nRUN rm -f {CLEAN}\n")
        proxy = ["--network", "host"] + [x for k in ("HTTPS_PROXY", "https_proxy") if os.environ.get(k)
                                        for x in ("--build-arg", f"{k}={os.environ[k]}")]
    run("docker", "build", *proxy, *args, "-t", tag, context)


def spreadsheet(src):
    if have(sheet2.IMAGE):
        return
    with tempfile.TemporaryDirectory() as tmp:
        context = Path(tmp, "c")
        shutil.copytree(Path(src) / "spreadsheetbench2", context, ignore=shutil.ignore_patterns(".git"))
        shutil.copy(context / "SWE-agent/spreadsheet.Dockerfile", context / "Dockerfile")
        build(context, sheet2.IMAGE)


def skills(src, name):
    tag, task = f"skillsbench:{name}", Path(src) / "skillsbench/tasks" / name
    if have(tag):
        return
    with tempfile.TemporaryDirectory() as tmp:
        context = Path(tmp, "c")
        shutil.copytree(task / "environment", context)
        for folder in [p for p in context.rglob("skills") if p.is_dir()]:  # the benchmark's written hints stay out
            shutil.rmtree(folder)
            folder.mkdir()
        (context / "Dockerfile").write_text((context / "Dockerfile").read_text() + WARM)
        build(context, tag, "--build-context", f"verifier={task / 'verifier'}")


def prepare(src):
    python()
    spreadsheet(src)
    terminalbench(src)
    for name in selection("skillsbench"):
        skills(src, name)
    print("任務容器準備完成", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--src", required=True)
    prepare(cli.parse_args().src)


if __name__ == "__main__":
    main()
