"""Fourth-round review fixes: probe failures are reported, test data is never shared between questions."""
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_code import STDIN, lcb_row  # noqa: E402

from bench import packbuild, sandbox  # noqa: E402


class FourthReview(unittest.TestCase):
    def test_probe_reports_a_work_folder_it_cannot_make(self):
        with unittest.mock.patch.object(sandbox.tempfile, "mkdtemp", side_effect=OSError("no space")):
            self.assertEqual(sandbox.probe(), ["probe failed: no space"])

    def test_two_questions_never_share_a_test_file(self):
        rows = [lcb_row("a b", "hard", STDIN), lcb_row("a-b", "hard", STDIN)]  # both sanitize to a-b
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(ValueError, "used twice"):
            packbuild.build("livecodebench-v6", t, rows=rows)


if __name__ == "__main__":
    unittest.main()
