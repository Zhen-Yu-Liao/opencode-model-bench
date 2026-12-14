"""Run profiles with known local vLLM startup parameters, one GPU server at a time."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import experiment, save
from .serve import run_local


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--profile")
    cli.add_argument("--store")
    cli.add_argument("--cu", action="store_true")
    cli.add_argument("--retry-infra", action="store_true")
    cli.add_argument("--new-run", action="store_true")
    a = cli.parse_args()
    profiles = experiment(a.config)[1]
    for name in ([a.profile] if a.profile else profiles):
        p = profiles[name]
        settings = {"engine": p.get("engine"), **p.get("deployment_requested", {})}
        expected = {"weights", "served_name", "engine"}
        if (not expected <= settings.keys() or settings["engine"] != "vllm"
                or str(settings["weights"]).startswith("REPLACE_")):
            cli.error(f"{name}: managed mode requires engine vllm plus weights and served_name")
        with TemporaryDirectory() as work:
            deploy = Path(work) / "deployment.json"
            save(deploy, settings)
            if not run_local(deploy, name, a.config, a.out, a.store, a.cu, a.retry_infra, a.new_run):
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
