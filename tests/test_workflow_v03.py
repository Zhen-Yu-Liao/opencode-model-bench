import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import cu, data, names, report, run, storage


class WorkflowV03(unittest.TestCase):
    def test_version_revert_and_separate_gpu_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = data.experiment(data.ROOT / "configs/demo.json")
            p = plan[1]["demo-baseline"]
            self.assertTrue(run.run_plan(plan, root, p["id"], demo=True))
            self.assertTrue(run.run_plan(plan, root, p["id"], demo=True))
            self.assertEqual(len(list(root.glob("models/*/v*/runs/*/run.json"))), 1)
            p.update(notes="not a revision", rates_usd_per_m={"output": 1})
            self.assertEqual(storage.revision(root, p).name, "v1")
            p["revision"] = "new-weights"
            self.assertTrue(run.run_plan(plan, root, p["id"], demo=True))
            p.pop("revision")
            self.assertEqual(storage.revision(root, p).name, "v1")
            with patch.object(storage, "machine", return_value={"label": "other GPU"}):
                self.assertTrue(run.run_plan(plan, root, p["id"], demo=True))
            rows = report.collect(root, plan[2])
            self.assertEqual(len(rows), 36)
            self.assertEqual({r["model_version"] for r in rows}, {"v1", "v2"})
            self.assertEqual(len({r["profile"] for r in rows}), 3)

    def test_new_process_resumes_after_partial_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = data.ROOT / "configs/demo.json"
            original = run.run_job
            seen = []

            def interrupted(*args):
                if seen:
                    raise KeyboardInterrupt
                seen.append(args[4]["attempt_id"])
                return original(*args)

            with patch.object(run, "run_job", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    run.run_plan(data.experiment(config), root, "demo-baseline", demo=True)
            saved, = root.glob("models/*/v*/runs/*/attempts/*.json")
            before = saved.stat().st_mtime_ns
            self.assertTrue(run.run_plan(data.experiment(config), root, "demo-baseline", demo=True))
            self.assertEqual(len(list(root.glob("models/*/v*/runs/*/attempts/*.json"))), 12)
            self.assertEqual(saved.stat().st_mtime_ns, before)

    def test_live_labels_and_progress_resume_legacy_folder(self):
        spec = {"id": "qwen-local", "route": "compatible", "model": "bench-local/Qwen3.8:27B"}
        self.assertEqual(names.tag(spec, "v2", {"gpus": [{"name": "NVIDIA Tesla T4"}]}),
                         "qwen3.8-27b-v2-t4")
        self.assertEqual(names.tag(spec, "v2", {"gpus": []}), "qwen3.8-27b-v2-gpu-unknown")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = data.ROOT / "configs/demo.json"
            old_dir = storage.run_dir
            with patch.object(storage, "run_dir", side_effect=lambda model, s, new, _: old_dir(model, s, new)):
                run.run_plan(data.experiment(config), root, "demo-baseline", demo=True)
            manifest, = root.glob("models/*/v*/runs/*/run.json")
            index, = root.glob("models/*/v*/latest/*.json")
            previous = data.load(index)
            previous.pop("folder")
            data.save(index, previous)
            attempts = {f: f.stat().st_mtime_ns for f in manifest.parent.glob("attempts/*.json")}
            with patch("builtins.print") as console:
                run.run_plan(data.experiment(config), root, "demo-baseline", demo=True)
                self.assertIn("12/12", str(console.call_args_list[-1]))
            self.assertEqual(len(list(root.glob("models/*/v*/runs/*/run.json"))), 1)
            self.assertEqual(attempts, {f: f.stat().st_mtime_ns for f in attempts})
            events = data.jsonl(manifest.parent / "progress.jsonl")
            self.assertEqual(events[-2]["event"], "resume")
            self.assertEqual(events[-1]["checkpointed"], 12)
            plan = data.experiment(config)
            self.assertTrue(all(r["run_tag"] == "demo-baseline-v1-demo" for r in report.collect(root, plan[2])))
            run.run_plan(plan, root, "demo-baseline", demo=True, new=True)
            self.assertEqual(len(list(root.glob("models/*/v*/runs/demo-baseline-v1-demo--*/run.json"))), 1)

    def test_live_route_warmup_and_question_both_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = data.ROOT / "suites/smoke.jsonl"
            suite = root / "one.jsonl"
            task = data.jsonl(source)[0]
            suite.write_text(data.canonical(task) + "\n")
            config = root / "config.json"
            data.save(config, {"suite": str(suite), "sample_ms": 0, "profiles": [
                {"id": "test", "route": "compatible", "model": "bench-local/test",
                 "base_url": "http://localhost:11434/v1"}]})

            def answer(exe, profile, prompt, timeout, logs):
                self.assertIsInstance(logs, Path)
                (logs / "events.jsonl").write_text("{}\n")
                return {"runtime": "ok", "wall_s": 0.1, "tokens": {}, "answer": "test"}

            with patch.object(run.opencode, "binary", return_value="mock"), \
                 patch.object(run.observed, "inspect", return_value={}), \
                 patch.object(run.opencode, "run", side_effect=answer) as call:
                self.assertTrue(run.run_plan(data.experiment(config), root / "store"))
            self.assertEqual([c.args[2] for c in call.call_args_list], [run.WARMUP, task["prompt"]])
            self.assertEqual(len(list((root / "store").rglob("events.jsonl"))), 2)
            self.assertEqual(len(report.collect(root / "store", {task["id"]: task})), 1)

    def test_checkpoint_retry_and_trace_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs = root / "logs"
            logs.mkdir()
            (logs / "session.json").write_text('{"private": "payload"}')
            attempt = {"runtime": "quota"}
            storage.checkpoint(root, "abc", logs, attempt)
            job = {"attempt_id": "abc", "profile": "p", "task": "s01", "repeat": 0}
            self.assertEqual(list(run.pending(root, [job], False)), [])
            self.assertEqual(list(run.pending(root, [job], True)), [job])
            storage.checkpoint(root, "abc", logs, {"runtime": "ok"})
            self.assertTrue((root / attempt["trace_dir"] / "session.json").is_file())
            self.assertEqual(len(list((root / "prior/abc").glob("*.json"))), 1)
            self.assertEqual(list(run.pending(root, [job], True)), [])

    def test_cu_only_account_delta_or_eligible_estimate(self):
        value = "Current balance: 123.45 compute units\nUsage rate: 6.25/hr\nActive assignments: 1\n"
        fields = cu.parse(value)
        self.assertEqual(fields["aggregate_cu_per_hr"], 6.25)
        self.assertIsNone(cu.parse("Sign in first"))
        a = {"status": "ok", **fields}
        b = {**a, "balance_cu": 123.35}
        self.assertAlmostEqual(cu.assess(a, b, 60)["cu_estimated"], 6.25 / 60)
        for bad in ({**b, "assignments": 2}, {**b, "balance_cu": 100},
                    {**b, "balance_cu": 300}, {"status": "cli_missing"}):
            self.assertIsNone(cu.assess(a, bad, 60)["cu_estimated"])

    def test_phase_probe_separate(self):
        from bench.report_runs import probes
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "probe.json"
            data.save(f, {"profile": "demo", "transport": "openai", "concurrency": 1,
                          "rows": [{"status": "ok", "first_visible_text_s": 0.2,
                                    "phases": {"queue_time_ms": 12, "decode_tok_s": 21}}]})
            r = probes([f])[0]
            self.assertIsNone(r["ttft_s"])
            self.assertEqual(r["queue_s"], 0.012)
            self.assertEqual(r["decode_tok_s"], 21)
