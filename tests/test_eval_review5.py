"""Review fixes: settings that would silently change results now stop the run or open a new version."""
import errno
import tempfile
import unittest
import unittest.mock
from concurrent.futures import wait as real_wait
from pathlib import Path

from bench import archive, data, evalrun, modelcfg, packs, scoring, storelock

ROWS = [{"id": f"q{i}", "prompt": f"p{i}", "grader": {"kind": "exact", "answer": "a"}} for i in range(4)]


def model_json(t, **fields):
    data.save(Path(t, "m.json"), {"hf_repo": "org/a", "gpu_label": "g", **fields})
    return Path(t, "m.json")


class ReviewFive(unittest.TestCase):
    def test_unpinned_weights_are_pinned_to_the_current_commit(self):
        with tempfile.TemporaryDirectory() as t:
            path = model_json(t, sampling={"temperature": 0})
            names = []
            for sha in ("1" * 40, "2" * 40):  # the default branch moved
                m = modelcfg.load("a", path, fetch=lambda *_: {}, pin=lambda repo, rev, s=sha: s)
                names.append(modelcfg.version(t, m)[0].name)
            self.assertEqual(names, ["a_g_v1", "a_g_v2"])
            self.assertEqual(modelcfg.pin_revision("org/a", "f" * 40), "f" * 40)  # a hash needs no lookup

            def offline(*_):
                raise ValueError("could not look up its current commit")
            with self.assertRaisesRegex(ValueError, "current commit"):
                modelcfg.load("a", path, fetch=lambda *_: {}, pin=offline)

    def test_unreachable_generation_config_is_not_silent(self):
        with tempfile.TemporaryDirectory() as t:
            pin = {"pin": lambda *_: "1" * 40}
            with self.assertRaisesRegex(ValueError, "generation_config"):
                modelcfg.load("a", model_json(t), fetch=lambda *_: None, **pin)
            m = modelcfg.load("a", model_json(t, sampling={"temperature": 0.2}), fetch=lambda *_: None, **pin)
            self.assertEqual(m["sampling"], {"temperature": 0.2})

    def test_bad_suite_settings_are_refused(self):
        with tempfile.TemporaryDirectory() as t:
            packs.write_pack(Path(t, "p"), "p", "v1", ROWS)
            for spec, message in (({"repeats": 0}, "repeats"), ({"repeats": 1.5}, "repeats")):
                with self.assertRaisesRegex(ValueError, message):
                    packs.questions({"suite_root": t, "suites": [{"pack": "p", **spec}]})
            with self.assertRaisesRegex(ValueError, "two suite entries"):
                packs.questions({"suite_root": t, "suites": [{"pack": "p", "take": 2}, {"pack": "p", "repeats": 3}]})
            with self.assertRaisesRegex(ValueError, "speed_sample"):
                packs.sample_of({"speed_sample": -1}, {"p/v1/q0": {}})
            packs.write_pack(Path(t, "w"), "w\\..", "v1", ROWS)
            with self.assertRaisesRegex(ValueError, "Invalid ID"):
                packs.questions({"suite_root": t, "suites": [{"pack": "w"}]})

    def test_a_failed_rebuild_leaves_the_old_pack_usable(self):
        with tempfile.TemporaryDirectory() as t:
            folder = packs.write_pack(Path(t, "p"), "p", "v1", ROWS)
            with unittest.mock.patch.object(packs.data, "save", side_effect=OSError("disk full")), \
                    self.assertRaises(OSError):
                packs.write_pack(folder, "p", "v1", ROWS[:2])
            self.assertEqual(len(packs.load_pack(folder)[1]), 4)

    def test_speed_table_uses_only_the_current_sample(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t, "results", "a_g_v1")
            data.save(folder / "model.json", {"id": "a"})
            qs = {f"p/v1/q{i}": {"prompt_sha256": "h", "repeats": 1} for i in range(3)}
            for u in qs:
                data.save(folder / "speed" / packs.attempt_name(u, 0), {"uid": u, "prompt_sha256": "h", "status": "ok"})
            with unittest.mock.patch.object(scoring, "judge", return_value=None):
                rows = scoring.collect(t, qs, sample=["p/v1/q0"])
            self.assertEqual([r["uid"] for r in rows], ["p/v1/q0"])

    def test_failure_streak_does_not_depend_on_batch_order(self):
        statuses = iter(["ok"] + ["infra_error"] * 4)

        def chat(*_):
            return {"status": next(statuses), "answer": ""}

        def wait_all(running, return_when):  # the whole batch at once, the success listed first
            real_wait(running)
            return sorted(running, key=lambda f: f.result()["status"] != "ok"), set()
        qs = {f"u{i}": {"prompt": "x", "uid": f"u{i}", "benchmark": "b", "prompt_sha256": "h", "grader": {"kind": "exact"}}
              for i in range(5)}
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(evalrun.direct, "chat", chat), \
                unittest.mock.patch.object(evalrun, "wait", wait_all):
            ok = evalrun.ask_all(Path(t), {"id": "m"}, qs, [(u, 0) for u in qs], {"timeout_s": 5}, 3, {}, "quality")
        self.assertTrue(ok)  # ok, infra, infra | infra, infra: the success broke the streak

    def test_one_writer_per_store(self):
        with tempfile.TemporaryDirectory() as t:
            with storelock.lock(t), self.assertRaisesRegex(ValueError, "another run"):
                with storelock.lock(t):
                    pass
            nosys = OSError(errno.ENOSYS, "no flock here")
            with unittest.mock.patch.object(storelock.fcntl, "flock", side_effect=nosys):
                with storelock.lock(t), self.assertRaisesRegex(ValueError, "another run"):
                    with storelock.lock(t):
                        pass
                owner = Path(t, "results", ".writer.owner")
                owner.write_text(f"{storelock.socket.gethostname()} 999999999")  # left by a crashed run
                with storelock.lock(t):
                    self.assertIn(str(storelock.os.getpid()), owner.read_text())
                self.assertFalse(owner.exists())

    def test_a_direct_runner_store_can_be_archived(self):
        with tempfile.TemporaryDirectory() as t:
            data.save(Path(t, "store", "results", "a_g_v1", "model.json"), {"id": "a"})
            with unittest.mock.patch("sys.argv", ["archive", str(Path(t, "store"))]):
                archive.main()
            self.assertTrue(Path(t, "store.zip").exists())


if __name__ == "__main__":
    unittest.main()
