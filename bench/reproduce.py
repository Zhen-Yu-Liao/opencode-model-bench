"""A whole experiment, step by step or in one go: five-models, or --experiment zh-240. Every step can be repeated: finished work is kept.

python -m bench.reproduce all                         download, build, run and score on one machine
python -m bench.reproduce fetch | images | build      only that step (see README)
python -m bench.reproduce run --only qwen3.8-27b      one model; --pick "*-01" (repeatable) takes only these question ids
python -m bench.reproduce run --part direct --hold 12 on a GPU machine without Docker: answer the direct questions,
                                                      then keep each model served for up to 12 hours
python -m bench.reproduce run --part agent --only NAME --endpoint http://127.0.0.1:18000/v1
                                                      on a Docker machine: the agent tasks, through a tunnel
python -m bench.reproduce release --only NAME         on the GPU machine: the agent tasks are done, go on
python -m bench.reproduce score [--store OTHER] [--cap 60000]
"""
import argparse
import fnmatch
import os
import subprocess
import sys
from pathlib import Path

from . import data, ocagent, packs, public150, scorecard, sources, taskimages, zh240

EXPERIMENTS = data.ROOT / "experiments"
ENVS = Path("/opt/bench")  # made by deploy/setup.sh
AGENT = {"spreadsheetbench", "longbench-v2", "kramabench", "terminalbench", "spreadsheetbench-2", "skillsbench",
         zh240.AGENT}
SERVED = ("context", "max_tokens", "sampling", "chat_template_kwargs")


def experiment(part="all", name="five-models", pick=()):
    """(eval config, lock file), with only the packs of one part and the picked questions."""
    cfg = data.load(EXPERIMENTS / name / "experiment.json")
    if part != "all":
        cfg["suites"] = [s for s in cfg["suites"] if (s["pack"].split("/")[0] in AGENT) == (part == "agent")]
    locked = data.load(EXPERIMENTS / name / "questions.json")
    if pick:
        locked["questions"] = {u: x for u, x in locked["questions"].items()
                               if any(fnmatch.fnmatchcase(u.rsplit("/", 1)[1], p) for p in pick)}
    return cfg, locked


def build(home, a):
    """Build every pack and compare it with the one the published scores were made with."""
    cfg, locked = experiment(a.part, a.experiment)
    private = zh240.fetch(cfg, home, a.packages)
    for name in (s["pack"].split("/")[0] for s in cfg["suites"]):
        folder = home / "suites" / name / "v1"
        if not (folder / "pack.json").exists():
            if name in private:
                zh240.build(name, private[name], home / "suites")
            else:
                public150.build(name, home / "downloads", home / "suites")
        packs.load_pack(folder)
        if data.load(folder / "pack.json")["questions_sha256"] != locked["packs"][name]:
            raise ValueError(f"{folder} differs from the pack of the published run; delete it and build again")
    print(f"{len(cfg['suites'])} 個題包都和原實驗相同")


def config(home, a):
    """The bench.eval config for this machine, with absolute paths."""
    cfg, locked = experiment(a.part, a.experiment, a.pick)
    data.save(home / "questions.json", locked)
    models = {k: (EXPERIMENTS / a.experiment / v).resolve() for k, v in cfg["models"].items() if not a.only or k in a.only}
    if set(a.only) - set(models):
        raise ValueError("unknown models: " + ", ".join(sorted(set(a.only) - set(models))))
    if a.endpoint:
        if len(models) != 1 or a.part != "agent":
            raise ValueError("--endpoint serves one model: use it with --part agent and one --only")
        name, path = next(iter(models.items()))
        m = data.load(path)
        models[name] = home / f"endpoint-{name}.json"
        data.save(models[name], {"engine": "endpoint", "base_url": a.endpoint, "served_name": m["hf_repo"].rsplit("/", 1)[-1],
                                 **{k: m[k] for k in SERVED if k in m}})
    if a.part == "agent":
        cfg.update(speed_sample=0, speed_test=False)
    if a.hold:
        cfg["hold_s"] = a.hold * 3600
    cfg.update(suite_root=str(home / "suites"), questions=str(home / "questions.json"),
               models={k: str(v) for k, v in models.items()})
    path = home / f"eval-{a.part}.json"
    data.save(path, cfg)
    return path, cfg


def run(home, a):
    path, cfg = config(home, a)
    codes = []
    for name in cfg["models"]:
        env = ENVS / (cfg["environments"].get(name) or "env-vllm") / "bin"
        python = sys.executable if a.endpoint or not env.is_dir() else str(env / "python")
        codes.append(subprocess.run(
            [python, "-m", "bench.eval", "run", "--config", str(path), "--store", str(home / "store"),
             "--out", str(home / "report"), "--only", name], cwd=data.ROOT,
            env={"BENCH_OPENCODE": "/opt/opencode/opencode", "BENCH_IMAGES": str(home / "images"), **os.environ, "PATH": f"{env}:{os.environ['PATH']}",
                 "BENCH_AGENT_PARALLEL": str(cfg["agent"]["concurrency"])}).returncode)
    return max(codes)


def score(home, a):
    cfg, locked = experiment(a.part, a.experiment, a.pick)
    cfg.update(suite_root=str(home / "suites"), questions=locked["questions"])
    qs = packs.questions(cfg)
    wanted = {u: x for u, x in locked["questions"].items() if u in qs}
    scorecard.write([Path(s) for s in a.store or [home / "store"]], qs, wanted, home / "report", a.cap)


def release(home, a):
    for folder in [f for name in a.only for f in (home / "store/results").glob(f"{name}_*_v*")]:
        (folder / "agent_done").touch()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("step", choices=["all", "fetch", "images", "build", "run", "release", "score"])
    cli.add_argument("--experiment", choices=["five-models", "zh-240"], default="five-models")
    cli.add_argument("--home", help="where everything is kept (default: $BENCH_HOME or runs/<experiment>)")
    cli.add_argument("--packages", help="zh-240: folder with the two package files, instead of reading Google Drive")
    cli.add_argument("--only", action="append", default=[], help="model name (repeatable)")
    cli.add_argument("--pick", action="append", default=[], help="question ids or patterns (repeatable)")
    cli.add_argument("--part", choices=["all", "direct", "agent"], default="all")
    cli.add_argument("--endpoint", help="an already served model, for --part agent on a second machine")
    cli.add_argument("--hold", type=float, help="hours to keep a model served for the second machine")
    cli.add_argument("--store", action="append", help="score these stores together (repeatable)")
    cli.add_argument("--cap", type=int, help="count direct answers longer than this many tokens as unfinished")
    a = cli.parse_args(argv)
    home, code = Path(a.home or os.environ.get("BENCH_HOME") or data.ROOT / "runs" / a.experiment).resolve(), 0
    home.mkdir(parents=True, exist_ok=True)
    home.chmod(0o700)  # it holds the answers: the user that runs what a model wrote must not get in
    cfg, _ = experiment(a.part, a.experiment)
    if a.step in {"all", "fetch"} and not zh240.fetch(cfg, home, a.packages):
        sources.fetch(home / "downloads")
    if a.step in {"all", "images"}:
        ocagent.install()
        cfg, locked = experiment("agent", a.experiment, a.pick)
        private = zh240.fetch(cfg, home, a.packages)
        zh240.images(private[zh240.AGENT], home, locked, a.packages) if private else taskimages.prepare(home / "downloads")
    if a.step in {"all", "build"}:  # after images: SpreadsheetBench 2 is written with its machine's LibreOffice
        build(home, a)
    if a.step in {"all", "run"}:
        code = run(home, a)
    release(home, a) if a.step == "release" else None
    if a.step in {"all", "score"}:
        score(home, a)
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"停止：{exc}")
