import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import data, hardware, observed, opencode, phases, report, run


class WorkflowTests(unittest.TestCase):
    def test_model_map_paths_and_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "p.json"
            config = root / "experiment.json"
            profile = {"route": "compatible", "engine": "ollama", "model": "bench-local/model",
                       "base_url": "http://127.0.0.1:11434/v1", "revision": "v1"}
            data.save(model, profile)
            data.save(config, {"repeats": 2, "models": {"a": "p.json"}})
            plan = data.experiment(config)
            self.assertEqual(len(plan[-1]), 24)
            before = run.identity(plan, "a", "s01", 0)
            data.save(model, {**profile, "revision": "v2"})
            self.assertNotEqual(before, run.identity(data.experiment(config), "a", "s01", 0))
            self.assertEqual(opencode.endpoint_for(profile), profile["base_url"])
            data.save(model, {**profile, "id": "different"})
            with self.assertRaises(ValueError):
                data.experiment(config)

    def test_hardware_capture_and_scope(self):
        one = {"host_used_mib": 1250, "gpus": [{"index": "0", "vram_mib": 64, "busy_pct": 4}]}
        two = {"host_used_mib": 1800, "gpus": [{"index": "0", "vram_mib": 465, "busy_pct": 59}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            reader = iter([one, two]).__next__
            with hardware.Sampler(60000, reader) as sampler:
                pass
            snap = sampler.save(path)
            self.assertEqual((snap["samples"], snap["peak_host_ram_mib"]), (2, 1800))
            self.assertEqual(snap["gpus"]["0"]["peak_vram_mib"], 465)
            self.assertEqual(len(data.jsonl(path)), 2)
        self.assertFalse(hardware.local_endpoint("https://remote.example/v1"))

    def test_token_coverage_never_turns_unknown_to_zero(self):
        rows = [{"profile": "x", "attempt_id": "a", "tokens": {"input": 100, "reasoning": 0}},
                {"profile": "x", "attempt_id": "b", "tokens": {"input": 60, "reasoning": None}}]
        from bench.telemetry_csv import export
        with tempfile.TemporaryDirectory() as tmp:
            result = export(Path(tmp), rows)[0]["token_categories"]
            self.assertEqual(result["input"], {"sum_reported": 160, "observed_attempts": 2})
            self.assertEqual(result["reasoning"], {"sum_reported": 0, "observed_attempts": 1})
            self.assertIsNone(result["provider_total"]["sum_reported"])

    def test_engine_phases_never_fabricate_prefill(self):
        native = {"eval_count": 20, "eval_duration": 500_000_000,
                  "prompt_eval_count": 30, "prompt_eval_duration": 100_000_000}
        info = phases.ollama_phases(native)
        self.assertEqual(info["decode_tok_s"], 40)
        self.assertIsNone(info["prefill_uncached_tok_s"])
        info = phases.ollama_phases({**native, "prompt_eval_cached_count": 5})
        self.assertEqual(info["prefill_uncached_tok_s"], 250)
        v = phases.vllm_phases({"generation_time_ms": 500, "time_to_first_token_ms": 200},
                              {"completion_tokens": 21})
        self.assertEqual(v["decode_tok_s"], 40)
        self.assertNotIn("prefill_s", v)
        self.assertIsNone(phases.vllm_phases({}, {}))

    def test_endpoint_observations_do_not_claim_remote_gpu(self):
        p = {"route": "compatible", "engine": "ollama", "model": "bench-local/model"}
        with patch.object(observed, "get", side_effect=[{"version": "one"}, {
            "models": [{"name": "model", "digest": "abc"}]
        }]), patch.object(observed, "inventory") as inv:
            info = observed.inspect(p, "https://remote.example/v1")
        self.assertEqual(info["model_digest_reported"], "abc")
        self.assertIsNone(info["model_host_gpus"])
        inv.assert_not_called()

    def test_legacy_report_without_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report.write(out, [], "old")
            self.assertTrue((out / "telemetry.csv").exists())
            self.assertEqual(data.load(out / "summary.json")["telemetry"], [])


if __name__ == "__main__":
    unittest.main()
