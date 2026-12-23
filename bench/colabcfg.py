"""Notebook cell 3: each model's JSON on Drive, copied from the repo's same-named setting the first time."""
import json
import shutil
import subprocess
from pathlib import Path

REPO = Path("configs/models")  # relative: the notebook runs from the repo's root


def settings(text):
    """What a JSON sets, ignoring its notes, key order and layout; None if it is not a JSON object."""
    try:
        return {k: v for k, v in json.loads(text).items() if k != "notes"}
    except (ValueError, AttributeError):
        return None


def earlier(ready):
    """The settings of every committed version of a repo JSON (a Drive copy matching one was never edited)."""
    out = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout  # noqa: E731
    return [settings(out("show", f"{h}:{ready.as_posix()}")) for h in out("log", "--format=%H", "--", str(ready)).split()]


def prepare(models, folder):
    """{name: path on Drive}; stops when a model would run the example's model instead of its own."""
    paths, made = {}, []
    examples = [p.read_text() for p in REPO.glob("example-*.json")]
    for name, file in models.items():
        path = Path(file) if Path(file).is_absolute() else Path(folder) / file
        ready = REPO / path.name  # the repo's same-named setting, when it has one
        if path.exists() and ready.exists() and path.read_text() in examples:  # made from the example by mistake
            shutil.copy(ready, path)
            print(f"{path} 原本是沒改過的範例，已換成 {ready}")
        elif path.exists() and ready.exists() and settings(path.read_text()) not in (None, settings(ready.read_text())) \
                and settings(path.read_text()) in earlier(ready):
            shutil.copy(ready, path)  # an unedited older repo setting follows the repo (e.g. a new speed-up)
            print(f"{path} 是沒改過的舊版 repo 設定，已更新成最新的 {ready}")
        elif path.exists() and path.read_text() in examples and not path.name.startswith("example-"):
            made.append(str(path))  # still the example and no repo setting to swap in: do not run the example
        if not path.exists():
            if ready.exists():
                shutil.copy(ready, path)
                print(f"已從 {ready} 建立 {path}；之後要調參數就改 Drive 上這個檔案")
            else:  # only the example: made for the user to edit, never run as is
                shutil.copy(REPO / ("example-ollama.json" if "ollama" in path.name else "example-vllm.json"), path)
                made.append(str(path))
        paths[name] = str(path)
        print(name, "->", path, json.loads(path.read_text()))
    if made:
        raise RuntimeError("repo 裡沒有這些模型的設定，已從範例建立，裡面還是範例的模型：" + "、".join(made)
                           + "。請先把 hf_repo（或 ollama_model）等欄位改成你要測的模型，再重跑這格；或先重跑第 2 格取得最新的設定。")
    return paths
