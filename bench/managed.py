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
            run_local(deploy, name, a.config, a.out)


if __name__ == "__main__":
    main()
