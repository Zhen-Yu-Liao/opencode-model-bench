"""A100 entry point for the full, original privately stored Qwen3.8 suite."""
import argparse
import csv
import html
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import a100, data, hardware, opencode, storage
from .import_legacy import collect
from .legacy_case import run_case
from .legacy_grade import grade
from .legacy_sandbox import preflight
from .legacy_stage import cases
from .progress import Progress
from .serve import ready, serve

DEPS=("fitz","docx","openpyxl","reportlab")


def doctor(deps,sandbox_only=False):
    if not sandbox_only and not shutil.which("pdftotext"):
        raise RuntimeError("Install poppler-utils to read the original PDFs")
    with TemporaryDirectory(prefix="legacy-check-") as temp:
        candidate=Path(temp)
        (candidate/"work").mkdir()
        preflight(candidate,deps=deps,needs=() if sandbox_only else DEPS)
    print("CPU preflight passed: Python input read, output write and isolation",flush=True)


@contextmanager
def engine(profile,log):
    if profile["engine"]=="ollama":
        with a100.ollama(profile,log) as env:
            a100.qwen4_preflight(profile,env,log)
            if not ready(profile["base_url"],profile["deployment_requested"]["served_name"]):
                raise RuntimeError("Ollama compatible endpoint is not ready")
            yield
        return
    deploy=profile["deployment_requested"].copy()
    parser="gemma4" if profile["model"].startswith("bench-local/gemma") else "qwen3_coder"
    args=[x for x in deploy["extra_args"] if x!="--language-model-only"]
    deploy["extra_args"]=args+["--enable-auto-tool-choice","--tool-call-parser",parser,
                              "--limit-mm-per-prompt",json.dumps({"image":5,"video":0,"audio":0})]
    with TemporaryDirectory() as temp:
        spec=Path(temp)/"deployment.json"
        data.save(spec,{"engine":"vllm",**deploy})
        with serve(spec,log,timeout=3600):
            yield


def output_report(batch,out,rows):
    out.mkdir(parents=True,exist_ok=True)
    cols=["profile","case","state","verdict","turns","seconds"]
    with (out/"attempts.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,cols,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    esc=lambda text:html.escape(str(text))
    table="".join("<tr>"+"".join(f"<td>{esc(r.get(k,''))}</td>" for k in cols)+"</tr>" for r in rows)
    (out/"report.html").write_text(
        '<!doctype html><html lang="zh-Hant"><meta charset=utf-8>'
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        '<title>Qwen3.8 Legacy Agent Bench</title><style>body{font:16px system-ui;max-width:960px;'
        'margin:auto;padding:20px;background:#f2f5ee;color:#14372d}table{width:100%;border-collapse:collapse}'
        'th,td{text-align:left;padding:.6em;border-bottom:1px solid #b9cbb7;overflow-wrap:anywhere}</style>'
        '<h1>舊題庫 Agent 評測</h1><p>原題執行。pending_review 尚待人審，不是通過或失敗。'
        '本頁不含作答、答案或私人檔案。</p>'
        f'<p>批次：{esc(batch)} · {len(rows)} 筆</p>'
        '<table><thead><tr><th>模型</th><th>案例</th><th>執行</th><th>評分</th><th>輪次</th><th>秒</th>'
        '</tr></thead><tbody>'+table+'</tbody></table>',encoding="utf-8")


def execute(models, inventory, store, out, source, deps=None):
    exe=opencode.binary()
    batch=uuid4().hex[:12]
    root=store/"legacy-original-runs"/batch
    root.mkdir(parents=True,exist_ok=False)
    data.save(root/"batch.json",{"profiles":list(models),"case_ids":list(inventory),
              "archive_sha256":data.load(source/"inventory.json")["source_sha256"],
              "mode":"legacy-native-mcp-v1"})
    bar=Progress(root/"progress.jsonl","legacy-original",len(models)*len(inventory),len(models)*len(inventory))
    rows=[]
    for i,(name,profile) in enumerate(models.items(),1):
        if profile["route"]!="compatible":
            raise ValueError("Only local legacy profiles are supported")
        folder=root/name
        folder.mkdir()
        print(f"模型 {i}/{len(models)} · {name} · 準備引擎",flush=True)
        with engine(profile,folder/"engine.log"):
            for id,case in inventory.items():
                attempt=folder/id
                bar.record("start",f"{name} · {id}")
                ran=run_case(exe,profile,source,case,attempt,deps)
                scored=grade(source,case,attempt,ran,deps)
                row={"profile":name,"case":id,"state":ran["runtime"],"verdict":scored["verdict"],
                     "turns":len(ran["turns"]),
                     "seconds":round(sum(x["wall_s"] for x in ran["turns"]),2)}
                data.save(attempt/"result.json",{**row,"evaluation":scored,"attempt":ran})
                rows.append(row)
                bar.done+=1
                bar.record("saved",f"{name} · {id} · {row['state']} / {row['verdict']}")
                output_report(batch,out,rows)
                if row["state"] in {"infra_error","auth","quota","interrupted"}:
                    raise RuntimeError("Infrastructure stopped the batch; existing private results were retained.")
    print(out/"report.html")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--zip",type=Path,required=True)
    cli.add_argument("--store",required=True)
    cli.add_argument("--out",type=Path,default=Path("runs/legacy"))
    cli.add_argument("--profile")
    cli.add_argument("--deps",type=Path)
    cli.add_argument("--doctor",action="store_true",help="CPU-only runtime isolation check")
    cli.add_argument("--sandbox-only",action="store_true",help="check kernel isolation without dependencies")
    cli.add_argument("--execute",action="store_true",help="Launch all selected real cases")
    args=cli.parse_args()
    with TemporaryDirectory(prefix="legacy-private-source-") as temp:
        source=Path(temp)/"source"
        collect(args.zip,source)
        inventory=cases(source)
        models=data.experiment(a100.CONFIG)[1]
        if args.profile:
            if args.profile not in models:
                cli.error("Unknown profile")
            models={args.profile:models[args.profile]}
        print(f"{len(inventory)} cases × {len(models)} profiles = {len(inventory)*len(models)} attempts")
        if args.doctor or args.execute or args.sandbox_only:
            doctor(args.deps,sandbox_only=args.sandbox_only and not args.execute)
        if args.execute:
            gpu=hardware.inventory()
            if len(gpu)!=1 or "A100" not in gpu[0]["name"] or int(gpu[0]["capacity_mib"])<75000:
                cli.error("The pinned full suite requires a single A100 80GB")
            execute(models,inventory,storage.root_for(args.out,args.store),args.out,source,args.deps)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
