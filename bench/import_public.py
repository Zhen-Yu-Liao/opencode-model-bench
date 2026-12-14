import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlopen

REV = "44e38fe4c27c8b499a575c6186fae6bb41b4c592"
URL = f"https://huggingface.co/datasets/google/IFEval/resolve/{REV}/ifeval_input_data.jsonl"
SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
CHECKS = {"punctuation:no_comma", "startend:quotation", "keywords:forbidden_words",
          "length_constraints:number_words"}


def fetch(output, take, seed):
    with urlopen(URL, timeout=30) as response:
        raw = response.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("Unexpectedly large IFEval download")
    sha = hashlib.sha256(raw).hexdigest()
    if sha != SHA256:
        raise ValueError("Pinned IFEval download did not match its expected digest")
    groups = {check: [] for check in sorted(CHECKS)}
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        ids = row["instruction_id_list"]
        if len(ids) != 1 or ids[0] not in CHECKS:
            continue
        checks = list(zip(ids, row["kwargs"], strict=True))
        rows = groups[ids[0]]
        rows.append({"id": f"ifeval-{row['key']}", "family": ids[0], "source": f"IFEval:{REV}",
                     "prompt": row["prompt"], "grader": {"kind": "ifeval", "checks": checks},
                     "source_sha256": sha})
    if not 1 <= take <= sum(map(len, groups.values())):
        raise ValueError("Invalid requested subset size")
    rng = random.Random(seed)
    for rows in groups.values():
        rng.shuffle(rows)
    selected = []
    while len(selected) < take:
        for rows in groups.values():
            if rows and len(selected) < take:
                selected.append(rows.pop())
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    print(f"Saved {len(selected)} IFEval prompts; sha256={sha}. Local strict checker, not official score.")
