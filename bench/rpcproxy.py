"""Proxies for objects that live in the other process of rpc.py, and the values that may cross over.

A proxy forwards attribute access, calls, item access and the other operations tests use. Comparing or
combining a proxy with a plain value never asks the other side: an object from the model's process is not
equal to a plain value just because it says so, and cannot fake arithmetic against one either.
"""
import builtins

MIRRORS = {}  # (name, builtin bases) -> the local exception class standing in for a remote one
BASES = (int, float, str, bytes, list, tuple, dict, set, frozenset)


def plain(x):
    """The builtin value inside a subclass of a builtin type, read with the base type's own methods."""
    base = next(b for b in BASES if isinstance(x, b))
    if base in (int, float, str):
        return getattr(base, f"__{base.__name__}__")(x)
    if base is bytes:
        return bytes(memoryview(x))
    return dict(dict.items(x)) if base is dict else base(base.__iter__(x))


def mirror(end, ref, name, bases):
    """A real local exception class for a remote one, so `except` and assertRaises can match it."""
    cls = MIRRORS.get((name, bases))
    if cls is None:
        found = [getattr(builtins, b, None) for b in bases]
        found = [b for b in found if isinstance(b, type) and issubclass(b, Exception)] or [Exception]
        cls = found[0] if found[0].__name__ == name else type(name.rsplit(".", 1)[-1], (found[0],), {})
        MIRRORS[(name, bases)] = cls
    if getattr(builtins, cls.__name__, None) is not cls:
        cls._rpc_key, cls._rpc_end, cls._rpc_id = (name, bases), end, ref
    return cls


def typed(kind):
    def check(value):
        if type(value) is not kind:
            raise TypeError(f"the solution returned {type(value).__name__}, expected {kind.__name__}")
        return value
    return check


def pair(op):
    def method(self, other):
        return self._rpc(op, (other,)) if isinstance(other, Proxy) else NotImplemented
    return method


def unary(op, kind=None):
    def method(self, *args):
        value = self._rpc(op, args)
        return typed(kind)(value) if kind else value
    return method


class Proxy:
    __slots__ = ("_rpc_end", "_rpc_id", "__weakref__")

    def __init__(self, end, ref):
        object.__setattr__(self, "_rpc_end", end)
        object.__setattr__(self, "_rpc_id", ref)

    def _rpc(self, op, args=(), kw=None, name=None):
        return self._rpc_end.request(op, self._rpc_id, name, args, kw)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._rpc("getattr", name=name)

    def __setattr__(self, name, value):
        self._rpc("setattr", (value,), name=name)

    def __call__(self, *args, **kw):
        return self._rpc("call", args, kw)

    def __iter__(self):
        return self._rpc("iter")

    __eq__, __ne__ = pair("eq"), pair("ne")
    __lt__, __le__, __gt__, __ge__ = pair("lt"), pair("le"), pair("gt"), pair("ge")
    __add__, __sub__, __mul__ = pair("add"), pair("sub"), pair("mul")
    __truediv__, __floordiv__, __mod__ = pair("truediv"), pair("floordiv"), pair("mod")
    __next__, __getitem__ = unary("next"), unary("getitem")
    __setitem__, __delitem__ = unary("setitem"), unary("delitem")
    __hash__, __len__ = unary("hash", int), unary("len", int)
    __str__, __repr__ = unary("str", str), unary("repr", str)
    __bool__, __contains__ = unary("bool", bool), unary("contains", bool)
