"""Task machines kept as files instead of being built again: `docker save` archives with pinned hashes.

They come from the folder `agent容器` inside --packages, or from Google Drive. An archive stays a file under <home>/images
and is loaded only while its task runs (dockerenv.stored_image), so the disk never holds all machines unpacked.
"""
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import drive, sources
from .dockerenv import EXTRA, PYTHON
from .sheet2 import IMAGE as SHEET

FOLDER = "agent容器"


def machine(x):
    """The image one item of the agent package runs in; None for a task that needs no container."""
    known = {"terminal": x.get("image"), "sheet": SHEET, "skills": "skillsbench:" + x.get("task", "").split("/")[-1]}
    return known.get(x["kind"])


def archive(image):
    return image.replace("/", "_").replace(":", "_") + ".tar"


def get(name, want, dest, folder):
    path = dest / name
    if not path.exists():
        part = dest / (name + ".part")
        if folder:
            shutil.copyfile(Path(folder, FOLDER, name), part)
        else:
            drive.download(name, want["sha256"], part)
        if sources.sha256(part) != want["sha256"]:
            part.unlink()
            raise ValueError(f"{name} is not the version this experiment uses")
        part.rename(path)
        print("完成", name, flush=True)
    return path


def unpack(path, dest):
    """A folder of packages, outside any image: the test runner's Python, or what one task's tests import."""
    if not dest.exists():
        staged = dest.with_name(f".{dest.name}.part")
        shutil.rmtree(staged, ignore_errors=True)
        with tarfile.open(path) as t:
            t.extractall(staged, filter="tar")  # hash-checked; "data" would refuse links a Python install has
        (staged / dest.name).rename(dest)
        staged.rmdir()
    path.unlink()


def restore(items, listed, home, folder=None):
    """Fetch the machines of these items; returns the ids that are not kept and have to be built."""
    dest = home / "images"
    dest.mkdir(exist_ok=True)
    missing = [x["id"] for x in items if machine(x) and archive(machine(x)) not in listed]
    extra = {f"tbextra_{x['id']}.tar": Path(EXTRA, x["id"]) for x in items}
    folders = {n: d for n, d in {"tbpy.tar": Path(PYTHON), **extra}.items() if n in listed and not d.exists()}
    names = {archive(machine(x)) for x in items if machine(x)} & set(listed)
    with ThreadPoolExecutor(3) as pool:
        got = dict(zip([*names, *folders], pool.map(lambda n: get(n, listed[n], dest, folder), [*names, *folders]), strict=True))
    for name, target in folders.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        unpack(got[name], target)
    return missing
