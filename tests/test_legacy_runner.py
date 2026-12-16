import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench import data, legacy_a100, legacy_sandbox
from bench.legacy_case import copy_artifacts, configuration
from bench.legacy_grade import format_turn4
from bench.legacy_mcp import Server
from bench.legacy_tool_math import dispatch, final_capacitance


class NativeRunnerTests(unittest.TestCase):
    def test_mcp_has_exact_tools_only_and_real_result(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            spec={"mode":"function_calling","candidate":str(root),"state":str(root/"state"),
                  "logs":str(root),"trace":str(root/"trace.jsonl"),"pdf_artifact":False}
            s=Server(spec)
            out=s.respond({"id":1,"method":"tools/list"})
            names={x["name"] for x in out["result"]["tools"]}
            self.assertEqual(names,{"resistance_calculator","capacitance_calculator","magnetic_field"})
            self.assertNotIn("python",names)
            good=s.respond({"id":2,"method":"tools/call","params":{"name":"capacitance_calculator",
                                                                   "arguments":{"A":1,"d":1}}})
            self.assertFalse(good["result"]["isError"])
            self.assertTrue(final_capacitance(r"Answer: $8.854 \times 10^{-12}\text{ F}$",
                                              dispatch("capacitance_calculator",{"A":1,"d":1})["capacitance_farads"]))
            bad=s.respond({"id":3,"method":"tools/call","params":{"name":"python","arguments":{}}})
            self.assertTrue(bad["result"]["isError"])
            self.assertEqual(len(data.jsonl(root/"trace.jsonl")),2)
            profile={"route":"compatible","base_url":"http://127.0.0.1:1/v1","model":"bench-local/example"}
            settings=configuration(profile,spec,root/"spec.json",False)
            self.assertEqual(settings["permissions"][0]["effect"],"deny")
            self.assertEqual({p["action"] for p in settings["permissions"][1:]},
                             {"casebench_"+n for n in names})

    def test_four_turn_format_rejects_nonexistent_page(self):
        text="結論：甲 [evidence_1.pdf p.1]\n直接原因：乙 [evidence_2.pdf p.4]\n系統因素：丙 [evidence_3.pdf p.1]\n下一步：丁 [evidence_3.pdf p.2]"
        self.assertTrue(format_turn4(text))
        self.assertFalse(format_turn4(text.replace("p.4","p.1000")))
        self.assertFalse(format_turn4(text.replace("乙","乙"*80)))

    def test_gate_failure_does_not_run_candidate(self):
        with TemporaryDirectory() as d:
            root=Path(d); (root/"work").mkdir()
            with patch.object(legacy_sandbox,"invoke",return_value={"exit_code":1,"stdout":"","stderr":"fixture denied"}) as f:
                with self.assertRaisesRegex(RuntimeError,"no candidate executed"):
                    legacy_sandbox.preflight(root)
                f.assert_called_once()
            self.assertFalse((root/".probe-input").exists())

    def test_do_not_copy_symlink_artifacts(self):
        with TemporaryDirectory() as d:
            root=Path(d); candidate=root/"case";candidate.mkdir()
            (root/"secret.txt").write_text("private")
            (candidate/"solution.json").symlink_to(root/"secret.txt")
            self.assertEqual(copy_artifacts(candidate,["solution.json"],root/"out"),[])

    def test_45_slots_without_merging_human_review_as_pass(self):
        with TemporaryDirectory() as d:
            root=Path(d);source=root/"source";source.mkdir()
            data.save(source/"inventory.json",{"source_sha256":"fixture"})
            profiles={n:{"route":"compatible"} for n in ("one","two","three")}
            cases={f"q{i}":{} for i in range(15)}
            attempted=[]
            def fake(exe,p,src,case,attempt,deps):
                attempted.append(attempt)
                return {"runtime":"ok","turns":[{"wall_s":1}]}
            with patch.object(legacy_a100.opencode,"binary",return_value="test"),\
                 patch.object(legacy_a100,"engine",side_effect=lambda *_:nullcontext()),\
                 patch.object(legacy_a100,"run_case",side_effect=fake),\
                 patch.object(legacy_a100,"grade",return_value={"verdict":"pending_review","human_review":True}),\
                 patch.object(legacy_a100.Progress,"record"):
                legacy_a100.execute(profiles,cases,root/"private",root/"html",source)
            self.assertEqual(len(attempted),45)
            self.assertEqual((root/"html/attempts.csv").read_text().count("pending_review"),45)
