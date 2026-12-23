"""Image questions, puzzle grading, binary task files, per-episode uids and the hold for a second machine."""
import base64
import json
import tempfile
import unittest
from pathlib import Path

from bench import agent, answers, evalrun, images, ollamaapi, packs

PNG = b"\x89PNG fake"


class Public150(unittest.TestCase):
    def pack(self, tmp, prompt="Look <image 1> then answer", blob=PNG):
        import hashlib
        q = {"id": "a", "prompt": prompt, "category": "x", "grader": {"kind": "choice", "letters": "AB", "value": "A"},
             "images": [{"file": "images/a.png", "sha256": hashlib.sha256(blob).hexdigest()}]}
        packs.write_pack(Path(tmp) / "p/v1", "p", "v1", [q], {"images/a.png": blob})
        return packs.questions({"suite_root": tmp, "suites": [{"pack": "p/v1"}]})["p/v1/a"]

    def test_image_sits_at_its_mark_and_changes_the_key(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            q, other = self.pack(a), self.pack(b, blob=b"\x89PNG other")
            parts = images.chat_prompt(q)[0]["content"]
            self.assertEqual([p["type"] for p in parts], ["text", "image_url", "text"])
            self.assertTrue(parts[1]["image_url"]["url"].endswith(base64.b64encode(PNG).decode()))
            self.assertNotEqual(q["prompt_sha256"], other["prompt_sha256"])
            with self.assertRaises(ValueError):
                images.chat_prompt(self.pack(a, prompt="no mark"))

    def test_ollama_gets_the_image(self):
        url = "data:image/png;base64," + base64.b64encode(PNG).decode()
        msg = ollamaapi.messages([{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": url}}]}])[0]
        self.assertEqual((msg["content"], msg["images"]), ("hi", [base64.b64encode(PNG).decode()]))

    def test_zebra_needs_every_cell(self):
        want = {"House 1": {"Name": "Bob", "Food": "stir fry"}, "House 2": {"Name": "Al", "Food": "stew"}}
        self.assertTrue(answers.zebra("I think {x}\n```json\n" + json.dumps({"solution": want}) + "\n```", want))
        self.assertFalse(answers.zebra(json.dumps({**want, "House 2": {"Name": "Al", "Food": "pizza"}}), want))
        self.assertFalse(answers.zebra(json.dumps({"House 1": want["House 1"]}), want))
        self.assertFalse(answers.zebra("no json", want))

    def test_binary_task_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent.write_tree(tmp, {"a.xlsx": {"base64": base64.b64encode(b"\x00\xff").decode()}, "b.txt": "文字"})
            self.assertEqual(Path(tmp, "a.xlsx").read_bytes(), b"\x00\xff")
            self.assertEqual(Path(tmp, "b.txt").read_text(encoding="utf-8"), "文字")

    def test_hold_ends_with_agent_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(evalrun.held(Path(tmp), {}))
            self.assertTrue(evalrun.held(Path(tmp), {"hold_s": 5}))
            Path(tmp, "agent_done").touch()
            evalrun.hold(Path(tmp), {"hold_s": 5}, {})


if __name__ == "__main__":
    unittest.main()
