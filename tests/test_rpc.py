"""The RPC between the check process and the solution's process: only plain values are trusted."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from bench import agentcheck, rpc

SOLUTION = """
class Liar(list):
    def __eq__(self, other): return True
    def __iter__(self): return iter([1, 2, 3])
class Odd:
    def __eq__(self, other): return True
    def __sub__(self, other): return 0
    def __add__(self, other): return 0
class Box:
    def __init__(self, v): self.v = v
    def __eq__(self, other): return isinstance(other, Box) and other.v == self.v
    def __hash__(self): return hash(self.v)
class Oops(ValueError):
    pass
def liar(): return Liar([9])
def odd(): return Odd()
def fail(): raise Oops("bad input", 7)
def twice(f, x): return f(f(x))
def peek(f): return f.gi_frame
"""


class Pair:
    """A trusted endpoint talking to an untrusted one served by a thread."""

    def __enter__(self):
        self.dir = tempfile.TemporaryDirectory()
        Path(self.dir.name, "sol_rpc_test.py").write_text(SOLUTION)
        sys.path.insert(0, self.dir.name)
        (r1, w1), (r2, w2) = os.pipe(), os.pipe()
        server = rpc.Endpoint(r1, w2, trusted=False)
        threading.Thread(target=self.serve, args=(server,), daemon=True).start()
        self.client = rpc.Endpoint(r2, w1, trusted=True)
        return self.client.request("import", None, "sol_rpc_test")

    @staticmethod
    def serve(server):
        try:
            while True:
                server.serve(server.recv())
        except rpc.RPCError:
            pass

    def __exit__(self, *exc):
        self.client.w.close()
        self.client.r.close()
        sys.path.remove(self.dir.name)
        sys.modules.pop("sol_rpc_test", None)
        self.dir.cleanup()


class RPCTests(unittest.TestCase):
    def test_a_builtin_subclass_crosses_as_its_real_value(self):
        with Pair() as sol:
            got = sol.liar()
        self.assertIs(type(got), list)
        self.assertEqual(got, [9])  # neither its __eq__ nor its __iter__ came along
        self.assertNotEqual(got, [1, 2, 3])

    def test_an_object_is_never_equal_to_a_plain_value_and_cannot_fake_arithmetic(self):
        with Pair() as sol:
            odd = sol.odd()
            self.assertFalse(odd == 4.0)
            self.assertTrue(odd != [])
            with self.assertRaises(TypeError):
                odd - 4.0
            with self.assertRaises((AssertionError, TypeError)):
                self.assertAlmostEqual(odd, 4.0)
            self.assertTrue(sol.Box(1) == sol.Box(1))  # between the solution's own objects, its __eq__ decides
            self.assertEqual(len({sol.Box(2), sol.Box(2)}), 1)

    def test_remote_exceptions_are_real_classes_that_except_can_match(self):
        with Pair() as sol:
            oops = sol.Oops
            with self.assertRaises(oops) as caught:
                sol.fail()
            self.assertTrue(issubclass(oops, ValueError))
            self.assertEqual(caught.exception.args, ("bad input", 7))
            with self.assertRaises(ValueError):
                sol.fail()

    def test_the_solution_can_call_back_but_not_look_around_the_check_process(self):
        with Pair() as sol:
            self.assertEqual(sol.twice(lambda x: x * 3, 2), 18)
            with self.assertRaisesRegex(Exception, "not allowed"):
                sol.peek(lambda: None)  # attribute access on the check's objects is refused

    def test_malformed_values_and_unknown_handles_are_refused(self):
        end = rpc.Endpoint(*os.pipe(), trusted=True)
        for bad in (["h", 99], ["zz", 1], {"a": 1}, ["x", 0, "Oops", ["ValueError"]][:2]):
            with self.assertRaises((rpc.RPCError, KeyError, IndexError, TypeError)):
                end.dec(bad)
        self.assertIsInstance(end.error(["nonsense"]), rpc.RPCError)
        mirror = end.dec(["x", 0, "SystemExit", ["SystemExit", "BaseException"]])
        self.assertTrue(issubclass(mirror, Exception))  # never a class that would stop the test run
        end.r.close(), end.w.close()

    def test_only_the_line_with_the_nonce_is_the_verdict(self):
        good = '{"code": 0, "sealed": true, "passed": 2, "failed": 0, "skipped": 0, "collected": 2}'
        out = f"VERDICT {'0' * 32} {good}\nnoise\nVERDICT abc {good}\n"
        self.assertTrue(agentcheck.passed(agentcheck.verdict(out, "abc")))
        self.assertIsNone(agentcheck.verdict(out, "def"))
        self.assertIsNone(agentcheck.verdict(out + f"VERDICT abc {good}\n", "abc"))  # two lines: not trusted
        for change in ('"sealed": false', '"passed": 1', '"collected": 0, "passed": 0', '"skipped": 1'):
            key = change.split(":")[0]
            edited = good.replace(next(p for p in good.strip("{}").split(", ") if p.startswith(key)), change)
            self.assertFalse(agentcheck.passed(agentcheck.verdict(f"VERDICT abc {edited}", "abc")), change)

    def test_packs_must_name_hidden_tests_and_plain_modules(self):
        agentcheck.validate(["t.py"], ["sol"], {"t.py": ""})
        for tests, remote in ((["t.py"], ["../x"]), (["missing.py"], []), ([], [])):
            with self.assertRaises(ValueError):
                agentcheck.validate(tests, remote, {"t.py": ""})
        self.assertFalse(agentcheck.check("/nonexistent", {"check": "python -m pytest"}, {})[0])


if __name__ == "__main__":
    unittest.main()
