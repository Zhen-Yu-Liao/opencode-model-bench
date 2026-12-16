"""Private stdio MCP bridge. Each invocation has a fixed per-case capability set."""
import json
import os
import sys
from pathlib import Path

from bench import data, legacy_tool_math
from bench.legacy_sandbox import invoke
from bench.legacy_workspace import Workspace, MAX_RESULT

STR = {"type":"string"}
INT = {"type":"integer"}


def tool(name,desc,props=None,required=()):
    return {"name":name,"description":desc,"inputSchema":{"type":"object",
            "properties":props or {},"required":list(required),"additionalProperties":False}}


def catalog(mode, pdf_artifact=False):
    if mode=="function_calling":
        return [tool(name,desc,props,needed) for name,desc,props,needed in legacy_tool_math.shapes()]
    common=[
        tool("list_files","List candidate files available at this turn."),
        tool("read_text","Read a page of a declared text/CSV/source file.",{"path":STR,"offset":INT,"limit":INT},("path",)),
        tool("pdf_text","Read one to five physical PDF pages.",{"path":STR,"page":INT,"last_page":INT},("path","page")),
        tool("pdf_search","Find literal evidence, returning physical page numbers.",{"path":STR,"query":STR},("path","query")),
    ]
    if mode in ("python_workspace","coding_workspace"):
        common.append(tool("coding_write" if mode=="coding_workspace" else "write_text",
                           "Write an explicitly allowed result or mutable source file.",
                           {"path":STR,"text":STR},("path","text")))
    if mode=="coding_workspace":
        common.append(tool("coding_test","Run the original fixed test wrapper in the isolated case."))
    if mode=="python_workspace":
        common.append(tool("python","Execute Python in the isolated case with read-only inputs and writable work/."
                           + (" Write the final PDF to /case/final_report.pdf." if pdf_artifact else ""),
                           {"code":STR},("code",)))
    return common


class Server:
    def __init__(self,spec):
        self.spec=spec
        self.mode=spec["mode"]
        self.work=Workspace(Path(spec["candidate"]),Path(spec["state"]),Path(spec["logs"]))
        self.trace_path=Path(spec["trace"])
        self.tools={x["name"]:x for x in catalog(self.mode,spec.get("pdf_artifact",False))}

    def call(self,name,args):
        if name not in self.tools or not isinstance(args,dict):
            raise ValueError("Tool not available for this case")
        schema=self.tools[name]["inputSchema"]
        if set(args)-schema["properties"].keys() or set(schema["required"])-args.keys():
            raise ValueError("Unexpected or missing arguments")
        if self.mode=="function_calling":
            return legacy_tool_math.dispatch(name,args)
        if name in {"python","coding_test"}:
            code=("import runpy; runpy.run_path('/case/starter/run_tests.py', run_name='__main__')"
                  if name=="coding_test" else args["code"])
            return invoke(self.work.candidate,code,output_pdf=self.spec.get("pdf_artifact",False),
                          deps=self.spec.get("deps"))
        return {"list_files":self.work.list_files,"read_text":self.work.read_text,
                "write_text":self.work.write_text,"coding_write":self.work.write_text,"pdf_text":self.work.pdf_text,
                "pdf_search":self.work.pdf_search}[name](**args)

    def respond(self,msg):
        method=msg.get("method")
        if "id" not in msg:
            return None
        if method=="initialize":
            response={"protocolVersion":"2024-11-05","capabilities":{"tools":{}},
                      "serverInfo":{"name":"legacy-candidate","version":"1"}}
        elif method=="tools/list":
            response={"tools":list(self.tools.values())}
        elif method=="ping":
            response={}
        elif method=="tools/call":
            p=msg.get("params") or {}
            name,args=p.get("name"),p.get("arguments",{})
            failed=False
            try:
                out=self.call(name,args)
                if isinstance(out,dict) and out.get("exit_code",0)!=0:
                    failed=True
            except Exception as exc:
                failed=True
                out={"error":type(exc).__name__,"message":str(exc)[:500]}
            with self.trace_path.open("a",encoding="utf-8") as f:
                f.write(data.canonical({"name":name,"arguments":args,"result":out,"error":failed})+"\n")
            response={"isError":failed,"content":[{"type":"text",
                        "text":data.canonical(out)[:MAX_RESULT]}]}
        else:
            return {"jsonrpc":"2.0","id":msg["id"],"error":{"code":-32601,"message":"Method not found"}}
        return {"jsonrpc":"2.0","id":msg["id"],"result":response}


def main():
    server=Server(data.load(Path(sys.argv[1])))
    for line in sys.stdin:
        try:
            if len(line)>512_000:
                continue
            res=server.respond(json.loads(line))
            if res is not None:
                print(data.canonical(res),flush=True)
        except (ValueError,TypeError):
            continue


if __name__=="__main__":
    main()
