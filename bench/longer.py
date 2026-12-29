"""Write on answers that were cut at the output limit, from the exact tokens the model had, up to a larger limit.

python -m bench.longer --config eval.json --store <store> --only MODEL --cap 256000
Serves the model again with the same settings, rebuilds the prompt and the cut answer as tokens and lets the model go on.
Picture questions cannot be sent as tokens, so those are asked again from the start. The cut answer is kept in the model
folder under cut/, and the longer one takes its place.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from . import data, direct, eval as bench_eval, images, launch, modelcfg, packs, storelock

SLACK = 120  # tokens the rebuilt answer may differ by from the server's own count (end marks, special tokens)


def post(model, path, body, timeout=120):
    base = direct.endpoint(model).rsplit("/v1", 1)[0]
    req = Request(base + path, json.dumps({"model": model["served_name"], **body}).encode(), {"Content-Type": "application/json"})
    return urlopen(req, timeout=timeout)


def tokens(model, **body):
    with post(model, "/tokenize", body) as r:
        return json.load(r)["tokens"]


def marks(model):
    """How this model writes the start and end of its thinking and of its answer, read off one short reply."""
    body = {**direct.body(model, "What is 17*23? Think briefly, then answer."), "stream": False, "max_tokens": 4000,
            "return_token_ids": True}
    body.pop("stream_options")
    with post(model, "/v1/chat/completions", body, 600) as r:
        choice = json.load(r)["choices"][0]
    with post(model, "/detokenize", {"tokens": choice["token_ids"]}) as r:
        raw = json.load(r)["prompt"]
    message = choice["message"]
    think = (message.get("reasoning") or message.get("reasoning_content") or "").strip()
    answer = (message["content"] or "").strip()
    start = raw.index(think)
    rest = raw[start + len(think):]
    end = rest.index(answer)
    return raw[:start], rest[:end], rest[end + len(answer):]


def stream(model, body, timeout):
    """(new text, finish reason) of one raw completion."""
    text, finish, start = [], None, time.perf_counter()
    with post(model, "/v1/completions", {**body, "stream": True}, timeout) as r:
        for line in r:
            line = line.decode().strip()
            if line == "data: [DONE]":
                break
            if line.startswith("data:"):
                event = json.loads(line[5:])
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                for choice in event["choices"]:
                    text.append(choice["text"])
                    finish = choice.get("finish_reason") or finish
            if time.perf_counter() - start > timeout:
                return "".join(text), "timeout"
    if finish is None:
        raise RuntimeError("the stream ended early")
    return "".join(text), finish


def go_on(model, q, cut, mark, cap, timeout):
    opening, middle, end = mark
    so_far = opening + (cut["reasoning"] or "") + (middle + cut["answer"] if cut["answer"] else "")
    prompt = tokens(model, messages=direct.body(model, images.chat_prompt(q))["messages"], add_generation_prompt=True,
                    chat_template_kwargs=model.get("chat_template_kwargs", {}))
    had = tokens(model, prompt=so_far, add_special_tokens=False)
    if abs(len(prompt) - cut["prompt_tokens"]) > 2 or abs(len(had) - cut["completion_tokens"]) > SLACK:
        raise ValueError(f"rebuilt {len(prompt)}+{len(had)} tokens, the answer had {cut['prompt_tokens']}+{cut['completion_tokens']}")
    room, start = min(cap - len(had), model["context"] - len(prompt) - len(had) - 8), time.perf_counter()
    new, finish = stream(model, {"prompt": prompt + had, "max_tokens": room, "skip_special_tokens": False,
                                 **model.get("sampling", {})}, timeout)
    think, mark_found, answer = (so_far + new).rpartition(middle.strip())
    answer = answer.strip().removesuffix(end.strip()).strip() if end.strip() else answer.strip()
    return {"status": {"stop": "ok", "length": "truncated"}.get(finish, "timeout"), "finish_reason": finish,
            "answer": answer if mark_found else "", "reasoning": think if mark_found else so_far + new,
            "completion_tokens": len(had) + len(tokens(model, prompt=new, add_special_tokens=False)),
            "total_s": cut["total_s"] + time.perf_counter() - start, "output_tok_s": None, "method": "continued"}


def one(model, folder, q, mark, cap, timeout):
    path = folder / "attempts" / packs.attempt_name(q["uid"], 0)
    cut = data.load(path)
    try:
        if q.get("images") or mark is None:
            room = min(cap, model["context"] - cut["prompt_tokens"] - 64)
            new = {**direct.chat({**model, "max_tokens": room}, images.chat_prompt(q), timeout), "method": "asked again"}
        else:
            new = go_on(model, q, cut, mark, cap, timeout)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        new = {"status": "infra_error", "error": repr(exc)[:300]}
    print(q["uid"], new["status"], new.get("method"), new.get("completion_tokens"), new.get("error") or "", flush=True)
    if new["status"] in direct.INFRA:
        return False
    data.save(folder / "cut" / path.name, cut)
    data.save(path, {**cut, **new, "limit": cap, "finished_unix": time.time()})
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--config", required=True, help="the eval config the answers came from (for the questions)")
    cli.add_argument("--model", required=True, help="NAME=model.json, with a context large enough for --cap")
    cli.add_argument("--folder", required=True, help="the model version folder, <store>/results/<name>_<gpu>_v<n>")
    cli.add_argument("--cap", type=int, required=True)
    cli.add_argument("--parallel", type=int, default=8)
    cli.add_argument("--timeout", type=int, default=21600)
    a = cli.parse_args()
    folder = Path(a.folder)
    name, _, file = a.model.partition("=")
    qs = packs.questions(bench_eval.config(a.config, [a.model], [name]))
    saved = [data.load(p) for p in sorted((folder / "attempts").glob("*.json"))]
    todo = [qs[x["uid"]] for x in saved if x["status"] == "truncated" and x["uid"] in qs and x["completion_tokens"] < a.cap]
    print(f"{len(todo)} 題被輸出上限切斷，接著寫到 {a.cap:,} tokens", flush=True)
    if not todo:
        return 0
    m = modelcfg.load(name, file)
    with storelock.lock(folder.parent.parent), launch.endpoint(m, a.parallel, folder / "longer.log") as live:
        try:
            mark = marks(live)
        except (OSError, ValueError, KeyError) as exc:
            print("無法照原 token 接寫，改為整題重問：", repr(exc)[:200], flush=True)
            mark = None
        mark = mark if mark and mark[1].strip() else None
        with ThreadPoolExecutor(launch.batch(live, a.parallel, a.parallel)) as pool:
            good = list(pool.map(lambda q: one(live, folder, q, mark, a.cap, a.timeout), todo))
    return 0 if all(good) else 2


if __name__ == "__main__":
    raise SystemExit(main())
