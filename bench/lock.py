"""A lock file names the questions of an experiment and the hash each one had when it was run."""


def locked(qs, lock):
    """Only the questions a lock file names (uid -> {"sha256": ...}), and exactly as they were when it was written."""
    names = {q["benchmark"] for q in qs.values()}
    want = {u: x for u, x in lock.items() if u.split("/")[0] in names}
    bad = [u for u, x in want.items() if u not in qs or qs[u]["prompt_sha256"] != x["sha256"]]
    if bad:
        raise ValueError(f"{len(bad)} questions are missing or differ from the lock file, e.g. {bad[0]}; rebuild the packs")
    return {u: qs[u] for u in want}
