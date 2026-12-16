"""Run the original per-case/turn protocol with only its declared MCP tools."""
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urlsplit

from . import data, opencode
from .legacy_mcp import catalog
from .legacy_stage import Stage, original_path
from .legacy_workspace import relative

IMAGES={".png",".jpg",".jpeg",".webp"}
FILES={"read_only","python_workspace","coding_workspace"}


def configuration(profile, spec, spec_path, has_images):
    cfg=opencode.config({**profile,"benchmark_image_input":has_images})
    mode=spec["mode"]
    if mode not in FILES | {"function_calling"}:
        return cfg
    opts={"type":"local","command":[sys.executable,"-m","bench.legacy_mcp",str(spec_path)],
          "cwd":str(data.ROOT),"protocol":"legacy","codemode":False,"timeout":65_000}
    name="casebench"
    # Keep deny-all followed by individually enumerated MCP exceptions.
    rules=[*opencode.DENY,*({"action":f"{name}_{t['name']}","resource":"*","effect":"allow"}
                           for t in catalog(mode,spec["pdf_artifact"]))]
    cfg["mcp"]={"servers":{name:opts}}
    cfg["permissions"]=rules
    cfg["agents"]["benchmark"]["permissions"]=rules
    cfg["agents"]["benchmark"]["description"]="Use only the task materials and allowed casebench tools."
    return cfg


def copy_artifacts(candidate, outputs, dest):
    safe=[]
    for name in outputs:
        target=candidate/relative(name)
        if (target.resolve()!=target or not target.is_file()
                or not 0<target.stat().st_size<=8*1024**2):
            continue
        p=dest/name
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(target,p)
        safe.append(name)
    return safe


def run_case(binary,profile,source,case,logs,deps=None):
    if profile["route"]!="compatible" or urlsplit(opencode.endpoint_for(profile)).hostname not in {
        "localhost","127.0.0.1","::1"
    }:
        raise ValueError("This private suite is restricted to local compatible endpoints")
    logs.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="legacy-run-") as tmp:
        root=Path(tmp)
        stage=Stage(source,case,root/"candidate")
        cwd=root/"opencode"
        cwd.mkdir()
        mode=case["mode"]
        outputs=list(dict.fromkeys([*case["required_outputs"],*case["mutable_paths"]]))
        for n in outputs:
            relative(n)
        (stage.path/"work").mkdir()
        pdf="final_report.pdf" in outputs
        if pdf:
            (stage.path/"final_report.pdf").touch(exist_ok=False)
        trace=logs/"tool-trace.jsonl"
        trace.touch(exist_ok=False)
        state=root/"allowed.json"
        spec={"mode":mode,"candidate":str(stage.path),"state":str(state),"logs":str(logs),
              "trace":str(trace),"deps":str(deps) if deps else None,"pdf_artifact":pdf}
        spec_path=root/"server.json"
        data.save(spec_path,spec)
        all_inputs=[]
        session=None
        result=[]
        images=any(Path(x["path"]).suffix.lower() in IMAGES
                   for t in case["turns"] for x in t["attachments"])
        data.save(cwd/"opencode.json",configuration(profile,spec,spec_path,images))
        deadline=monotonic()+case["timeout_seconds"]
        for k,turn in enumerate(case["turns"],1):
            timeout=deadline-monotonic()
            if timeout<=0:
                result.append({"runtime":"timeout","wall_s":0,"session_id":session})
                break
            prompt, files=stage.next()
            all_inputs.extend(original_path(x,case["task"]).as_posix() for x in turn["attachments"])
            data.save(state,{"inputs":list(dict.fromkeys(all_inputs)),"outputs":outputs})
            data.save(logs/f"staged-turn-{k:02}.json",{"new":turn["attachments"],"visible":all_inputs.copy()})
            photos=[p for p in files if p.suffix.lower() in IMAGES]
            if mode in FILES:
                prompt+="\nUse only the available casebench tools for workspace operations."
            if mode=="coding_workspace":
                prompt+=" The tool names have a casebench_ prefix."
            r=opencode.run_turn(binary,profile,prompt,timeout,logs/f"turn-{k:02}",
                                cwd,root,photos,resume=session,isolate_data=True)
            current=r.get("session_id")
            if r["runtime"]=="ok" and (not current or (session and current!=session)):
                r["runtime"]="infra_error"
                r["infra_reason"]="Expected the same native session for every turn"
            result.append(r)
            if r["runtime"]!="ok":
                break
            session=current
        # Revalidate every immutable input, excluding the one explicitly mutable Code repair file.
        altered=[]
        for turn in case["turns"][:len(result)]:
            for obj in turn["attachments"]:
                n=original_path(obj,case["task"]).as_posix()
                if n not in case["mutable_paths"]:
                    actual=stage.path/n
                    if (actual.resolve()!=actual or not actual.is_file() or
                        hashlib.sha256(actual.read_bytes()).hexdigest()!=obj["sha256"]):
                        altered.append(n)
        copied=copy_artifacts(stage.path,outputs,logs/"artifacts")
        return {"turns":result,"runtime":"protocol_failure" if altered else result[-1]["runtime"],
                "artifacts":copied,"altered_inputs":altered}
