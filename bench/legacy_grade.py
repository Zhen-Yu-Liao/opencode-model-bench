"""Keep objective checks separate from legacy human-review criteria."""
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import data
from .import_legacy import logic_rubric
from .legacy_answer import difference_answer
from .legacy_logic import evaluate
from .legacy_sandbox import invoke
from .legacy_stage import Stage
from .legacy_tool_math import dispatch, final_capacitance


def staged_evaluator(source,case,logs,deps):
    with TemporaryDirectory(prefix="legacy-private-grade-") as tmp:
        root=Path(tmp)
        stage=Stage(source,case,root/"check")
        stage.next()
        case_root=stage.path
        artifacts=case_root/"work"
        artifacts.mkdir()
        for f in (logs/"artifacts").glob("work/*"):
            if f.is_file() and not f.is_symlink():
                shutil.copyfile(f,artifacts/f.name)
        code=source/"evaluator"/f"task{case['task']}"/"check.py"
        shutil.copyfile(code,case_root/"check.py")
        report=invoke(case_root,"import sys,runpy; sys.argv=['check.py','/case']; "
                      "runpy.run_path('/case/check.py',run_name='__main__')",timeout=45,deps=deps)
        data.save(logs/"legacy-checker.json",report)
        return report["exit_code"]==0


def format_turn4(answer):
    names=("結論","直接原因","系統因素","下一步")
    lines=answer.strip().splitlines()
    cites=re.compile(r"\[evidence_([123])\.pdf p\.([1-9]\d*)\]")
    limits=(26,44,118)
    return len(lines)==4 and all(
        line.startswith(label+"：") and bool(cites.search(line)) and
        all(int(page)<=limits[int(i)-1] for i,page in cites.findall(line)) and
        len(re.sub(r"\s+","",cites.sub("",line)))<=70 for line,label in zip(lines,names)
    )


def quixbugs(source,case,logs,deps):
    with TemporaryDirectory(prefix="legacy-quix-check-") as tmp:
        stage=Stage(source,case,Path(tmp)/"check")
        stage.next()
        (stage.path/"work").mkdir()
        file="starter/python_programs/max_sublist_sum.py"
        (stage.path/file).unlink()
        shutil.copyfile(logs/"artifacts"/file,stage.path/file)
        result=invoke(stage.path,"import runpy; runpy.run_path('/case/starter/run_tests.py',"
                      "run_name='__main__')",deps=deps)
        data.save(logs/"legacy-checker.json",result)
        return result["exit_code"]==0 and "RESULT: 6 passed, 0 failed" in result["stdout"].splitlines()


def pdf_artifact(logs,deps):
    with TemporaryDirectory(prefix="legacy-pdf-check-") as tmp:
        root=Path(tmp)
        (root/"work").mkdir()
        shutil.copyfile(logs/"artifacts/final_report.pdf",root/"report.pdf")
        required=["Executive Summary","Project Status","Key Findings","Experiment Comparison Table",
                  "Risks","Evidence / Source References","Recommended Next Steps"]
        code=("import fitz; doc=fitz.open('/case/report.pdf'); assert 0<len(doc)<=100; "
              "text=' '.join(' '.join(p.get_text() for p in doc).split()).casefold(); "
              f"assert all(x.casefold() in text for x in {required!r}); print(len(doc))")
        result=invoke(root,code,deps=deps)
        data.save(logs/"legacy-checker.json",result)
        return result["exit_code"]==0


def grade(source,case,logs,result,deps=None):
    if result["runtime"]!="ok":
        return {"verdict":"not_scored","checks":{},"human_review":False}
    i=case["task"]
    gold=(source/case["reference_file"]).read_text(encoding="utf-8")
    answer=result["turns"][-1]["answer"]
    checks={}
    human=i in {2,3,4,7,8,9,10}
    if i==1:
        rubric=evaluate(logic_rubric(gold)[case["case_id_original"]],answer)
        return {"verdict":"pass" if rubric["pass"] else "partial" if rubric["points"] else "fail",
                "checks":rubric["checks"],"format_ok":rubric["format_ok"],"score":rubric["points"],
                "max_score":rubric["max_points"],"human_review":False}
    if case["required_outputs"]:
        checks["required_outputs"]=set(case["required_outputs"])<=set(result["artifacts"])
    if i==4:
        a,b=map(float,re.findall(r"US\$([\d.]+) trillion",gold)[:2])
        cites=[(p,int(n)) for p,n in re.findall(r'`(D\d+\.pdf)`, PDF page (\d+)',gold)[:2]]
        if len(cites)!=2:
            raise ValueError("Private document reference did not resolve citation labels")
        checks.update(difference_answer(answer,a,b,1000,cites,.05))
        checks.pop("citation_claim_entailment",None)
    if i==5 and checks.get("required_outputs"):
        checks["public_test_suite"]=quixbugs(source,case,logs,deps)
    if i==6:
        record=json.loads(re.search(r'(?ms)^```json\s*(\{.*?\})\s*^```',gold)[1])
        tool,target=next(iter(record["ground_truth"][0].items()))
        actual=data.jsonl(logs/"tool-trace.jsonl")
        wanted=tool.split(".")[0]
        expected={name:values[0] for name,values in target.items()}
        one=actual[0] if len(actual)==1 else {}
        args=one.get("arguments",{})
        value=dispatch(wanted,expected)
        checks.update(tool_once=len(actual)==1,correct_tool=one.get("name")==wanted,
                      correct_args=(set(args)<=set(expected) and all(
                          type(args.get(k,1 if k=="K" else None)) in (int,float) and
                          args.get(k,1 if k=="K" else None)==v for k,v in expected.items())),
                      tool_result=not one.get("error",True) and one.get("result")==value,
                      final_answer=final_capacitance(answer,value["capacitance_farads"]))
    if i in {7,9} and checks.get("required_outputs"):
        checks["original_objective_checker"]=staged_evaluator(source,case,logs,deps)
    if i==8:
        checks.update(all_four_turns=len(result["turns"])==4,final_format=format_turn4(answer))
    if i==10 and checks.get("required_outputs"):
        checks["valid_pdf_and_required_headings"]=pdf_artifact(logs,deps)
    verdict="fail" if not all(checks.values()) else "pending_review" if human else "pass"
    return {"verdict":verdict,"checks":checks,"human_review":human}
