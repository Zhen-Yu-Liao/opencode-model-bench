"""Verify and stage declared case inputs only. This is not an OS sandbox."""
import hashlib
from pathlib import Path, PurePosixPath

from . import data


def confined(path, root):
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path escaped case directory: {path.name}")
    return resolved


def original_path(entry, task):
    p = PurePosixPath(entry["path"])
    if p.parts[:2] != ("candidate", f"task{task}") or len(p.parts) < 3 or ".." in p.parts:
        raise ValueError("Case input must be beneath its candidate directory")
    return Path(*p.parts[2:])


def load_bytes(root, case, entry):
    rel = original_path(entry, case["task"])
    base = root / "candidate" / f"task{case['task']}"
    src = confined(base / rel, root / "candidate")
    if src != (base.resolve() / rel) or not src.is_file():
        raise ValueError("Case input must be a regular file, not a link")
    if src.stat().st_size != entry["bytes"] or src.stat().st_size > 32 * 1024**2:
        raise ValueError(f"Case input size mismatch: {rel}")
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Case input checksum mismatch: {rel}")
    return rel, raw


class Stage:
    def __init__(self, root, case, candidate):
        self.root, self.case = Path(root), case
        self.path, self.index, self.inputs = Path(candidate), 0, {}
        self.path.mkdir(parents=True, exist_ok=False)

    def next(self):
        turn = self.case["turns"][self.index]
        for rel, original in self.inputs.items():
            current = confined(self.path / rel, self.path)
            if not current.is_file() or current.read_bytes() != original:
                raise ValueError(f"Previous case input changed: {rel}")
        _, prompt = load_bytes(self.root, self.case, turn["prompt_file"])
        staged = []
        for f in turn["attachments"]:
            rel, raw = load_bytes(self.root, self.case, f)
            dest = confined(self.path / rel, self.path)
            if rel not in self.inputs:
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Do not let model artifacts replace future evidence.
                with dest.open("xb") as target:
                    target.write(raw)
                dest.chmod(0o444)
                self.inputs[rel] = raw
            staged.append(dest)
        self.index += 1
        return prompt.decode("utf-8"), staged


def cases(private_root):
    root = Path(private_root)
    return data.unique(data.load(root / "inventory.json")["cases"])
