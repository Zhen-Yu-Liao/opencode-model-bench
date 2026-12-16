"""Narrow file tools: private manifests and undeclared host paths are never exposed."""
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from . import data
from .legacy_stage import confined

MAX_RESULT = 24_000
MAX_WRITE = 256_000


def relative(name):
    if not isinstance(name, str) or not name or len(name)>200 or "\\" in name:
        raise ValueError("A relative workspace path is required")
    p = PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(x == ".." or x.startswith(".") for x in p.parts):
        raise ValueError("Path outside public case workspace")
    return p.as_posix()


def positive(value, cap):
    if type(value) is not int or not 1 <= value <= cap:
        raise ValueError("Invalid bounded integer argument")
    return value


class Workspace:
    def __init__(self, candidate, state, logs):
        self.candidate = candidate.resolve()
        self.state, self.logs = state, logs

    def visible(self):
        limits=data.load(self.state)
        return set(limits["inputs"]), set(limits["outputs"])

    def filename(self, name, write=False):
        name=relative(name)
        inputs,outputs=self.visible()
        if name not in outputs and (write or name not in inputs):
            raise ValueError("File not authorized for this turn")
        p=confined(self.candidate / name,self.candidate)
        if p != self.candidate / name:
            raise ValueError("Links are not allowed")
        return p

    def list_files(self):
        inputs, outputs=self.visible()
        present=[name for name in (inputs | outputs) if self.filename(name).is_file()]
        return {"readable":sorted(present),"writable":sorted(outputs)}

    def read_text(self, path, offset=1, limit=200):
        p=self.filename(path)
        if p.suffix.lower() not in {".csv",".txt",".md",".log",".py",".json",".data"}:
            raise ValueError("Use the typed document tool for PDFs")
        if not p.is_file() or p.stat().st_size > 12*1024**2:
            raise ValueError("Missing or too large")
        offset,limit=positive(offset,300_000),positive(limit,300)
        from itertools import islice
        with p.open(encoding="utf-8",errors="strict") as f:
            lines=list(islice(f,offset-1,offset-1+limit))
        return {"offset":offset,"lines": [s.rstrip()[:1500] for s in lines][:limit],
                "eof":len(lines)<limit}

    def write_text(self, path, text):
        p=self.filename(path,write=True)
        if p.suffix.lower() not in {".py",".txt",".md",".json",".csv"}:
            raise ValueError("Only the approved text outputs can be edited via this tool")
        if not isinstance(text,str) or len(text.encode("utf-8"))>MAX_WRITE:
            raise ValueError("Output text too large")
        p.parent.mkdir(parents=True,exist_ok=True)
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile("w",encoding="utf-8",dir=p.parent,delete=False) as f:
            f.write(text)
            temp=Path(f.name)
        try:
            temp.replace(p)
        finally:
            temp.unlink(missing_ok=True)
        return {"path":relative(path),"bytes":p.stat().st_size}

    def pdf_text(self,path,page,last_page=None):
        p=self.filename(path)
        if p.suffix.lower()!=".pdf" or not p.is_file() or not shutil.which("pdftotext"):
            raise ValueError("A declared PDF and pdftotext are required")
        page=positive(page,2_000)
        last_page=positive(last_page if last_page is not None else page,2_000)
        if not page <= last_page < page+5:
            raise ValueError("Read at most five physical pages")
        q=subprocess.run(["pdftotext","-f",str(page),"-l",str(last_page),"-layout",str(p),"-"],
                         timeout=20,capture_output=True,check=True,text=True)
        return {"path":relative(path),"first_page":page,"last_page":last_page,
                "text":q.stdout[:MAX_RESULT],"truncated":len(q.stdout)>MAX_RESULT}

    def pdf_search(self,path,query):
        p=self.filename(path)
        if p.suffix.lower()!=".pdf" or not p.is_file() or not shutil.which("pdftotext"):
            raise ValueError("A declared PDF and pdftotext are required")
        if not isinstance(query,str) or not 2 <= len(query) <= 100:
            raise ValueError("Search 2–100 characters of literal text")
        raw=subprocess.run(["pdftotext","-layout",str(p),"-"],timeout=30,
                           capture_output=True,check=True,text=True).stdout
        needle=" ".join(query.casefold().split())
        hits=[]
        for i,page in enumerate(raw.split("\f"),1):
            compact=re.sub(r"\s+"," ",page)
            loc=compact.casefold().find(needle)
            if loc>=0:
                hits.append({"page":i,"excerpt":compact[max(0,loc-220):loc+220]})
        return {"matches":hits[:30],"total":len(hits)}
