"""The check report is read by the host, so a model-planted file there must never hang or fool it."""
import os
import tempfile
import unittest
from pathlib import Path

from bench import agentcheck


class ReportTests(unittest.TestCase):
    def test_report_that_is_not_a_file_never_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            fifo = Path(t, "r.xml")
            os.mkfifo(fifo)  # opening a FIFO for reading would wait forever for a writer
            self.assertFalse(agentcheck.verdict(fifo))
            Path(t, "bad.xml").write_text('<testsuite tests="x"/>')
            self.assertFalse(agentcheck.verdict(Path(t, "bad.xml")))
            Path(t, "ok.xml").write_text('<testsuite tests="2" failures="0" errors="0" skipped="0"/>')
            self.assertTrue(agentcheck.verdict(Path(t, "ok.xml")))


if __name__ == "__main__":
    unittest.main()
