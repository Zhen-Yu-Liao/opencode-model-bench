"""Third-round review fixes for the direct runner."""
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench import data, direct, launch, modelcfg, packs  # noqa: E402


def cut_chunk_server():
    """Answer once with a chunked response whose first chunk is cut short."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        conn, _ = srv.accept()
        conn.settimeout(5)
        conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     b"Transfer-Encoding: chunked\r\n\r\n400\r\ndata: {\"choices\"")
        conn.shutdown(socket.SHUT_WR)  # a clean end of stream mid-chunk, not a reset
        while conn.recv(65536):
            pass
        conn.close()
        srv.close()
    threading.Thread(target=serve, daemon=True).start()
    return f"http://127.0.0.1:{srv.getsockname()[1]}/v1"


class ThirdReview(unittest.TestCase):
    def test_cut_chunk_is_an_infra_error(self):
        r = direct.chat({"id": "m", "base_url": cut_chunk_server(), "served_name": "x"}, "hi", 5)
        self.assertEqual(r["status"], "infra_error")
        self.assertIn(r["status"], direct.INFRA)  # retried, never scored

    def test_remote_engine_version_comes_from_the_model_json(self):
        self.assertEqual(launch.engine_version({"engine": "endpoint", "engine_version": "v2"}), "v2")
        self.assertIsNone(launch.engine_version({"engine": "endpoint"}))

    def test_remote_engine_upgrade_opens_a_new_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = []
            for v in ("engine-v1", "engine-v2"):
                path = Path(tmp) / "m.json"
                data.save(path, {"engine": "endpoint", "base_url": "http://127.0.0.1:1/v1", "served_name": "x",
                                 "gpu_label": "g", "sampling": {"temperature": 0}, "engine_version": v})
                m = modelcfg.load("m", path)
                m["engine_version"] = launch.engine_version(m)
                folders.append(modelcfg.version(tmp, m, write=True)[0].name)
            self.assertEqual(folders, ["m_g_v1", "m_g_v2"])

    def test_folder_names_never_mix_two_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            def model(name, gpu):
                path = Path(tmp) / f"{name}.json"
                data.save(path, {"engine": "endpoint", "base_url": "http://127.0.0.1:1/v1", "served_name": "x",
                                 "gpu_label": gpu, "sampling": {"temperature": 0}})
                return modelcfg.load(name, path)
            first = modelcfg.version(tmp, model("foo_bar", "baz"), write=True)[0]
            self.assertEqual(first.name, "foo_bar_baz_v1")
            with self.assertRaisesRegex(ValueError, "already holds foo_bar"):
                modelcfg.version(tmp, model("foo", "bar_baz"), write=True)
            self.assertEqual(modelcfg.version(tmp, model("foo_bar", "baz"), write=True)[0], first)


    def test_managed_vllm_ignores_the_endpoint_env_var(self):
        import contextlib
        import os
        import unittest.mock

        @contextlib.contextmanager
        def fake_serve(spec, log, timeout, watch=None):  # watch: start-up progress for the notebook
            yield "http://127.0.0.1:8000/v1"
        os.environ["BENCH_REMOTE_URL"] = "https://remote.example/v1"
        try:
            with unittest.mock.patch.object(launch, "serve", fake_serve):
                m = {"engine": "vllm", "hf_repo": "o/m", "served_name": "m", "base_url_env": "BENCH_REMOTE_URL"}
                with launch.endpoint(m, 1, "/dev/null") as live:
                    self.assertEqual(direct.endpoint(live), "http://127.0.0.1:8000/v1")
        finally:
            os.environ.pop("BENCH_REMOTE_URL")

    def test_ids_that_would_share_a_checkpoint_file_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, qid in (("p", "x__q"), ("p__v1", "q")):
                folder = packs.write_pack(Path(tmp, qid.replace("/", "-")), name, "v1", [{"id": qid, "prompt": "hi",
                                                                  "grader": {"kind": "exact", "value": "x"}}])
                with self.assertRaisesRegex(ValueError, "may not contain"):
                    packs.questions({"suites": [{"repo": str(folder)}]})


if __name__ == "__main__":
    unittest.main()
