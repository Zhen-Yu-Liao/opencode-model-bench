import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import data, direct, eval as bench_eval, modelcfg, packs, scoring  # noqa: E402

SMOKE = data.jsonl(data.ROOT / "suites/packs/smoke/v1/questions.jsonl")


def setup(tmp, url, concurrency=4, suites=None, sampling=None):
    tmp = Path(tmp)
    model = {"engine": "endpoint", "base_url": url, "served_name": "fake", "gpu_label": "test-gpu",
             "sampling": sampling or {"temperature": 0.6}}
    data.save(tmp / "m.json", model)
    data.save(tmp / "eval.json", {"suites": suites or [{"repo": "suites/packs/smoke/v1"}],
                                  "models": {"fake-model": "m.json"}, "concurrency": concurrency,
                                  "speed_sample": 3, "timeout_s": 30})
    (tmp / "store").mkdir(exist_ok=True)
    return ["--config", str(tmp / "eval.json"), "--store", str(tmp / "store"), "--out", str(tmp / "out")]


class EvalTests(unittest.TestCase):
    def test_end_to_end_resume_and_concurrency(self):
        answers = {q["prompt"]: q["demo_answer"] for q in SMOKE}
        answers[SMOKE[0]["prompt"]] = "wrong"
        with tempfile.TemporaryDirectory() as t, FakeModel(answers, delay=0.05) as fake:
            args = setup(t, fake.url)
            self.assertEqual(bench_eval.main(["run", *args]), 0)
            self.assertGreater(fake.peak, 1)
            folder = Path(t, "store/results/fake-model_test-gpu_v1")
            self.assertEqual(len(list((folder / "attempts").glob("*.json"))), 12)
            self.assertEqual(len(list((folder / "speed").glob("*.json"))), 3)
            summary = json.loads(Path(t, "out/summary.json").read_text())["summary"][0]
            self.assertEqual((summary["correct"], summary["scored"]), (11, 12))
            self.assertEqual(fake.requests[0]["temperature"], 0.6)
            sent = len(fake.requests)
            self.assertEqual(bench_eval.main(["run", *args]), 0)
            self.assertEqual(len(fake.requests), sent)  # everything was checkpointed

    def test_infrastructure_failures_stop_then_retry(self):
        with tempfile.TemporaryDirectory() as t:
            with FakeModel({}, fail=True) as fake:
                args = setup(t, fake.url, concurrency=1)
                self.assertEqual(bench_eval.main(["run", *args]), 2)
                self.assertEqual(len(fake.requests), 3)
            answers = {q["prompt"]: q["demo_answer"] for q in SMOKE}
            with FakeModel(answers) as fake:
                args = setup(t, fake.url, concurrency=1)
                self.assertEqual(bench_eval.main(["run", *args]), 0)
                self.assertEqual(len(fake.requests), 12 + 3)

    def test_versions_follow_answer_settings_only(self):
        with tempfile.TemporaryDirectory() as t:
            def ver(**extra):
                m = {"id": "a", "engine": "vllm", "hf_repo": "org/a", "served_name": "a",
                     "sampling": {"temperature": 1.0}, "sampling_source": {}, **extra}
                folder, n, changed = modelcfg.version(t, m)
                return folder.name, n, changed
            self.assertEqual(ver(gpu_label="a100")[:2], ("a_a100_v1", 1))
            speed_only = ["--max-num-seqs", "64", "--gpu-memory-utilization=0.8"]
            self.assertEqual(ver(gpu_label="a100", concurrency=64, vllm_args=speed_only)[:2], ("a_a100_v1", 1))
            self.assertEqual(ver(gpu_label="l4")[:2], ("a_l4_v1", 1))
            name, n, changed = ver(gpu_label="a100", sampling={"temperature": 0.6})
            self.assertEqual((name, n, changed), ("a_a100_v2", 2, ["sampling"]))
            self.assertEqual(ver(gpu_label="a100", vllm_args=["--kv-cache-dtype", "fp8"])[1], 3)
            self.assertEqual(ver(gpu_label="a100")[:2], ("a_a100_v1", 1))  # reverting returns to v1

    def test_generation_config_fills_unset_sampling(self):
        with tempfile.TemporaryDirectory() as t:
            data.save(Path(t, "m.json"), {"hf_repo": "org/a", "revision": "a" * 40, "sampling": {"top_p": 0.9}})
            m = modelcfg.load("a", Path(t, "m.json"), fetch=lambda repo, rev: {"temperature": 0.7, "top_p": 1})
            self.assertEqual(m["sampling"], {"temperature": 0.7, "top_p": 0.9})
            self.assertEqual(m["sampling_source"], {"temperature": "generation_config", "top_p": "model_json"})
            data.save(Path(t, "bad.json"), {"hf_repo": "org/a", "temprature": 1})
            with self.assertRaises(ValueError):
                modelcfg.load("a", Path(t, "bad.json"), fetch=lambda *_: {})

    def test_added_questions_continue_the_same_folder(self):
        answers = {q["prompt"]: q["demo_answer"] for q in SMOKE}
        with tempfile.TemporaryDirectory() as t, FakeModel(answers) as fake:
            first = [{"repo": "suites/packs/smoke/v1", "take": 4}]
            self.assertEqual(bench_eval.main(["run", *setup(t, fake.url, suites=first)]), 0)
            before = len(fake.requests)
            self.assertEqual(bench_eval.main(["run", *setup(t, fake.url)]), 0)
            folder = Path(t, "store/results/fake-model_test-gpu_v1")
            self.assertEqual(len(list((folder / "attempts").glob("*.json"))), 12)
            self.assertTrue(8 <= len(fake.requests) - before <= 8 + 3)  # 8 new questions plus new speed picks

    def test_pack_hash_and_stratified_take(self):
        with tempfile.TemporaryDirectory() as t:
            rows = [{"id": f"q{i}", "category": "ab"[i % 2], "prompt": "p", "grader": {"kind": "exact",
                     "value": "x"}} for i in range(10)]
            folder = packs.write_pack(Path(t, "p"), "p", "v1", rows)
            picked = packs.select(rows, {"take": 4, "seed": 1})
            self.assertEqual(sorted(q["category"] for q in picked), ["a", "a", "b", "b"])
            (folder / "questions.jsonl").write_text("{}\n")
            with self.assertRaises(ValueError):
                packs.load_pack(folder)

    def test_review_fixes(self):
        m = {"engine": "vllm", "vllm_args": ["--enforce-eager", "--kv-cache-dtype", "fp8"]}
        self.assertEqual(modelcfg.answer_settings(m)["vllm_args"], ["--kv-cache-dtype", "fp8"])
        for bad in ["http://localhost.example.com/v1", "https://user:pw@api.example.com/v1", "ftp://x/v1"]:
            with self.assertRaises(ValueError):
                direct.endpoint({"id": "m", "base_url": bad})
        self.assertEqual(direct.endpoint({"id": "m", "base_url": "http://[::1]:8000/v1/"}), "http://[::1]:8000/v1")
        rows = [{"folder": "f", "model": "m", "benchmark": "b", "uid": u, "phase": "attempts", "status": "ok",
                 "correct": c} for u, c in [("q1", True)] * 4 + [("q2", False)]]
        rows.append({"folder": "f", "phase": "speed", "status": "timeout", "ttft_s": 99, "total_s": 99,
                     "output_tok_s": 1})
        out = scoring.summarize(rows)
        self.assertEqual((out["summary"][0]["accuracy"], out["summary"][0]["questions"]), (0.5, 2))
        self.assertEqual(out["speed"], [])
        with FakeModel({}, drop=True) as fake:
            r = direct.chat({"id": "m", "base_url": fake.url, "served_name": "fake"}, "hi", 10)
        self.assertEqual((r["status"], r["error"]), ("infra_error", "incomplete stream"))

    def test_second_review_fixes(self):
        with FakeModel({}, heartbeat=2.0) as fake:  # heartbeats must not keep a request past its deadline
            r = direct.chat({"id": "m", "base_url": fake.url, "served_name": "fake"}, "hi", 0.3)
        self.assertEqual(r["status"], "timeout")
        self.assertLess(r["total_s"], 1.5)
        with FakeModel({"q": "<think>literal</think>"}) as fake:  # the server parsed reasoning already
            r = direct.chat({"id": "m", "base_url": fake.url, "served_name": "fake"}, "q", 10)
        self.assertEqual((r["answer"], r["reasoning"]), ("<think>literal</think>", "thinking..."))
        self.assertEqual(direct.split_thinking("plan steps</think>Answer: 4"), ("Answer: 4", "plan steps"))
        self.assertEqual(direct.classify(408), "infra_error")
        m = {"engine": "endpoint", "served_name": "x", "base_url_env": "BENCH_TEST_URL", "id": "m"}
        with unittest.mock.patch.dict("os.environ", {"BENCH_TEST_URL": "https://a.example/v1"}):
            first = modelcfg.answer_settings(m)
        with unittest.mock.patch.dict("os.environ", {"BENCH_TEST_URL": "https://b.example/v1"}):
            self.assertNotEqual(first, modelcfg.answer_settings(m))
        with tempfile.TemporaryDirectory() as tmp:  # repeats beyond the current count are not reported
            folder = Path(tmp, "results/m_g_v1")
            data.save(folder / "model.json", {})
            q = {"uid": "u", "prompt_sha256": "p", "repeats": 1, "grader": {"kind": "exact", "value": "4"}}
            for rep, ans in [(0, "4"), (1, "5")]:
                data.save(folder / f"attempts/u__r{rep}.json", {"uid": "u", "repeat": rep, "prompt_sha256": "p",
                                                                 "status": "ok", "answer": ans})
            self.assertEqual([r["correct"] for r in scoring.collect(tmp, {"u": q})], [True])


if __name__ == "__main__":
    unittest.main()
