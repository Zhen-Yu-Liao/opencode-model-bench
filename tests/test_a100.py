import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench import a100, data, opencode


class A100Tests(unittest.TestCase):
    def setUp(self):
        self.config, self.profiles, _, self.jobs = data.experiment(a100.CONFIG)

    def test_one_profile_per_model_and_explicit_sampling(self):
        self.assertEqual(len(self.jobs), 36)
        for name, p in self.profiles.items():
            b = opencode.config(p)["providers"]["bench-local"]["body"]
            self.assertEqual((b["temperature"], b["top_p"], b["max_tokens"]), (1.0, 0.95, 16384))
            self.assertTrue(p["capture_visible_reasoning"])
            if p["engine"] == "vllm":
                self.assertIs(b["chat_template_kwargs"]["enable_thinking"], True)
                self.assertEqual(b["top_k"], 64 if name.startswith("gemma") else 20)
                args = p["deployment_requested"]["extra_args"]
                self.assertEqual(args[args.index("--max-model-len") + 1], "262144")
                self.assertEqual(args[args.index("--max-num-seqs") + 1], "1")
            else:
                self.assertNotIn("reasoning_effort", b)
                spec = a100.modelfile(p["deployment_requested"])
                for line in ("FROM qwen4:35b-a3b-q4_K_M", "PARAMETER num_ctx 262144",
                             "PARAMETER num_predict 16384", "PARAMETER draft_num_predict 2",
                             "PARAMETER top_k 20"):
                    self.assertIn(line, spec.splitlines())
                self.assertNotIn("num_batch", spec)

    def test_preflight_rejects_partial_offload(self):
        p = self.profiles["qwen4-35b-a3b"]
        name = p["deployment_requested"]["served_name"]
        valid = {"models": [{"name": name, "context_length": 262144}]}
        with TemporaryDirectory() as temp, patch.object(a100, "api") as api, \
                patch.object(a100.observed, "get", return_value=valid), \
                patch.object(a100.subprocess, "check_output") as ps:
            api.return_value = {"prompt_eval_count": 230010, "message": {"thinking": "yes"}}
            log = Path(temp) / "smoke.log"
            ps.return_value = f"{name} something 100% GPU "
            a100.qwen4_preflight(p, dict(os.environ), log)
            self.assertTrue(data.load(log.with_suffix(".preflight.json"))["thinking_reported"])
            ps.return_value = f"{name} something 32%/68% CPU/GPU "
            with self.assertRaisesRegex(RuntimeError, "placement check failed"):
                a100.qwen4_preflight(p, dict(os.environ), log)
