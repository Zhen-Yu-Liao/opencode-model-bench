"""A small JSON RPC between the trusted check process and the process that runs the model's code.

The check process never executes model code: the solution is imported through proxies whose operations run in a
separate process, and only plain data or opaque handles cross back. Sent as source text, so no repo imports.
"""
import base64
import builtins
import importlib
import json
import operator
import os

LIMIT = 32 << 20  # bytes per message
TAGS = {list: "l", tuple: "t", set: "s", frozenset: "f"}
KINDS = {v: k for k, v in TAGS.items()}
TRUSTED_OPS = ("call", "hash", "eq", "ne", "iter", "next")
OPS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le, "gt": operator.gt,
       "ge": operator.ge, "hash": hash, "len": len, "iter": iter, "next": next, "str": str, "repr": repr,
       "bool": bool, "getitem": operator.getitem, "setitem": operator.setitem, "delitem": operator.delitem,
       "contains": operator.contains, "add": operator.add, "sub": operator.sub, "mul": operator.mul,
       "truediv": operator.truediv, "floordiv": operator.floordiv, "mod": operator.mod}


class RPCError(Exception):
    pass


class Endpoint:
    def __init__(self, rfd, wfd, trusted):
        self.r, self.w, self.trusted = os.fdopen(rfd, "rb"), os.fdopen(wfd, "wb"), trusted
        self.objs, self.ids, self.proxies, self.seq = {}, {}, {}, 0

    def send(self, msg):
        self.w.write(json.dumps(msg).encode() + b"\n")
        self.w.flush()

    def recv(self):
        line = self.r.readline(LIMIT + 1)
        if not line or len(line) > LIMIT:
            raise RPCError("the solution process stopped answering" if not line else "message too large")
        msg = json.loads(line)
        if type(msg) is not dict:
            raise RPCError("bad message")
        return msg

    def export(self, x):
        if id(x) not in self.ids:
            self.ids[id(x)] = len(self.objs)
            self.objs[len(self.objs)] = x  # kept alive, so id(x) is never reused for another object
        return self.ids[id(x)]

    def enc(self, x, depth=0):
        if depth > 200:
            raise RPCError("value nested too deeply")
        t = type(x)
        if x is None or t in (bool, int, float, str):
            return x
        if t is bytes:
            return ["b", base64.b64encode(x).decode()]
        if t in TAGS or t is range:
            return [TAGS.get(t, "l"), [self.enc(v, depth + 1) for v in x]]
        if t is dict:
            return ["d", [[self.enc(k, depth + 1), self.enc(v, depth + 1)] for k, v in x.items()]]
        if isinstance(x, Proxy) and x._rpc_end is self:
            return ["h", x._rpc_id]  # the other side's own object, going back
        if isinstance(x, type) and MIRRORS.get(getattr(x, "_rpc_key", None)) is x and x._rpc_end is self:
            return ["h", x._rpc_id]
        if isinstance(x, BASES) and not isinstance(x, bool):
            return self.enc(plain(x), depth + 1)
        if not self.trusted and isinstance(x, type) and issubclass(x, BaseException):
            names = [c.__name__ for c in x.__mro__ if getattr(builtins, c.__name__, None) is c]
            return ["x", self.export(x), x.__qualname__, names]
        return ["o", self.export(x)]

    def dec(self, v, depth=0):
        if v is None or type(v) in (bool, int, float, str):
            return v
        if type(v) is not list or not v or depth > 200:
            raise RPCError("bad value")
        tag, rest = v[0], v[1:]
        if tag in KINDS:
            return KINDS[tag](self.dec(i, depth + 1) for i in rest[0])
        if tag == "d":
            return {self.dec(k, depth + 1): self.dec(i, depth + 1) for k, i in rest[0]}
        if tag == "b":
            return base64.b64decode(rest[0], validate=True)
        if tag == "h":
            return self.objs[rest[0]]  # KeyError for a handle this side never gave out
        if tag == "o":
            return self.proxies.setdefault(rest[0], Proxy(self, rest[0]))
        if tag == "x" and self.trusted:
            return mirror(self, rest[0], str(rest[1]), tuple(map(str, rest[2])))
        raise RPCError("bad value")

    def error(self, err):
        try:
            cls, args = self.dec(err[0]), self.dec(err[1])
            if isinstance(cls, type) and issubclass(cls, Exception) and type(args) is tuple:
                return cls(*args)
        except Exception:  # noqa: BLE001 - any malformed error report becomes an RPCError below
            pass
        return RPCError(str(err[2])[:2000] if type(err) is list and len(err) > 2 else "bad error report")

    def request(self, op, ref, name=None, args=(), kw=None):
        self.seq += 1
        n = self.seq
        self.send({"n": n, "op": op, "ref": ref, "name": name, "args": [self.enc(a) for a in args],
                   "kw": [[k, self.enc(v)] for k, v in (kw or {}).items()]})
        while True:
            msg = self.recv()
            if "op" in msg:
                self.serve(msg)
                continue
            if msg.get("re") != n:
                raise RPCError("reply out of order")
            if "err" in msg:
                raise self.error(msg["err"])
            return self.dec(msg.get("ok"))

    def serve(self, msg):
        try:
            op = msg["op"]
            if self.trusted and op not in TRUSTED_OPS:  # the check process only runs the callbacks it handed over
                raise PermissionError("not allowed")
            obj = None if op == "import" else self.objs[msg["ref"]]
            args = [self.dec(a) for a in msg["args"]]
            kw = {str(k): self.dec(v) for k, v in msg["kw"]}
            if op == "import":
                out = importlib.import_module(msg["name"])
            elif op == "call":
                out = obj(*args, **kw)
            elif op == "getattr":
                out = getattr(obj, msg["name"])
            elif op == "setattr":
                out = setattr(obj, msg["name"], args[0])
            else:
                out = OPS[op](obj, *args)
            reply = {"re": msg["n"], "ok": self.enc(out)}
        except Exception as exc:  # noqa: BLE001 - reported to the caller, which raises it there
            try:
                reply = {"re": msg.get("n"), "err": [self.enc(type(exc)), self.enc(exc.args), repr(exc)[:2000]]}
            except Exception:  # noqa: BLE001
                reply = {"re": msg.get("n"), "err": [None, ["t", []], repr(exc)[:2000]]}
        self.send(reply)


try:  # as a module; the check sends this file and rpcproxy.py as one source text instead
    from .rpcproxy import BASES, MIRRORS, Proxy, mirror, plain  # noqa: E402
except ImportError:
    pass
