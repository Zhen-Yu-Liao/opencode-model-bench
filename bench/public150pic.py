"""The picture half of the public set (see public150.py): MMMU-Pro and EEE-Bench."""
import ast
import hashlib
import io
import random
import re

from . import packrows
from .public150draw import QUOTA20, harder, quota, rows_of

MAX_SIDE = 2048  # larger pictures are scaled down, the same way for every model


def picture(blob, name):
    from PIL import Image
    im = Image.open(io.BytesIO(blob))
    if im.format in {"PNG", "JPEG"} and max(im.size) <= MAX_SIDE and im.mode in {"RGB", "L"}:
        return f"images/{name}.{'png' if im.format == 'PNG' else 'jpg'}", blob
    im = im.convert("RGBA")
    flat = Image.new("RGB", im.size, "white")  # transparent line drawings would turn black otherwise
    flat.paste(im, mask=im.getchannel("A"))
    flat.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    flat.save(buf, "PNG")
    return f"images/{name}.png", buf.getvalue()


def with_images(q, blobs, assets):
    """Renumber the <image N> marks in reading order (a picture used twice is attached twice)."""
    order = [int(n) for n in re.findall(r"<image (\d+)>", q["prompt"])]
    marks = iter(range(1, len(order) + 1))
    q["prompt"] = re.sub(r"<image \d+>", lambda _: f"<image {next(marks)}>", q["prompt"])
    q["images"] = []
    for i, n in enumerate(order, 1):
        rel, blob = picture(blobs[n], f"{q['id']}-{i}")
        assets[rel] = blob
        q["images"].append({"file": rel, "sha256": hashlib.sha256(blob).hexdigest()})
    return q


def mmmu_pro(src, extra=False):
    files = [src / f"mmmu_pro_{i}.parquet" for i in (0, 1)]
    rows = [r for f in files for r in rows_of(f, ["id", "question", "options", "answer", "topic_difficulty", "subject"])]
    picked = quota(rows, lambda r: r["topic_difficulty"].lower(), QUOTA20)
    if extra:
        picked = harder(rows, lambda r: r["topic_difficulty"].lower(), {r["id"] for _, r in picked}, 8)
    ids = {r["id"] for _, r in picked}
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    full = {}
    for f in files:
        table = pq.read_table(f)
        full.update((r["id"], r) for r in table.filter(pc.is_in(table["id"], value_set=pa.array(sorted(ids)))).to_pylist())
    out, assets = [], {}
    for level, r in picked:
        q = packrows.multiple_choice(r["id"], level, r["question"], ast.literal_eval(r["options"]), r["answer"])
        q["subject"] = r["subject"]
        blobs = {n: full[r["id"]][f"image_{n}"]["bytes"] for n in range(1, 8) if full[r["id"]][f"image_{n}"]}
        out.append(with_images(q, blobs, assets))
    return out, assets


def eee_bench(src):
    rows = [{**r, "id": f"eee-{i:03d}"} for i, r in enumerate(rows_of(src / "eee.parquet"))]
    rows = [r for r in rows if r["solution"].strip() in "ABCD" and "correct option letter" in r["problem"] and "D." in r["problem"]]
    out, assets = [], {}
    for r in random.Random(42).sample(rows, 20):
        text = r["problem"].split("Question:", 1)[1].strip()
        prompt = ("<image 1>\nAnswer the following multiple choice question about the figure. The last line of your response "
                  f"should be of the form 'Answer: LETTER' where LETTER is one of A, B, C, D. Think step by step before answering.\n\n{text}")
        q = {"id": r["id"], "category": "electrical", "prompt": prompt,
             "grader": {"kind": "choice", "letters": "ABCD", "value": r["solution"].strip()}}
        out.append(with_images(q, {1: r["image"]["bytes"]}, assets))
    return out, assets
