"""Bundle a completed benchmark run without uploading anything."""
import argparse
from pathlib import Path
from shutil import make_archive


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_dir")
    cli.add_argument("--dest", help="Optional .zip path; can be a trusted mounted Drive location")
    a = cli.parse_args()
    source = Path(a.run_dir).resolve()
    if not any((source / name).exists() for name in ("summary.json", "run.json", "models", "results")):
        cli.error("Expected a benchmark report directory, private store, or individual run directory")
    target = Path(a.dest).resolve() if a.dest else source.with_suffix(".zip")
    if target.suffix != ".zip" or target.is_relative_to(source):
        cli.error("Destination must be a .zip outside the run directory")
    if target.exists():
        cli.error("Archive already exists; pick a new filename")
    target.parent.mkdir(parents=True, exist_ok=True)
    path = make_archive(str(target.with_suffix("")), "zip", root_dir=source.parent, base_dir=source.name)
    print(path)


if __name__ == "__main__":
    main()
