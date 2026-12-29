"""BIG-Bench Extra Hard answers are matched the way its own evaluate.py does."""
import unittest

from bench import grade


CASES = [
    ("Work.\nThe answer is: 7", "7", True), ("The answer is: **7**.", "7.0", True), ("The answer is: \\boxed{yes, no, unknown}", "yes, no, unknown", True),
    ("**The answer is:** (B)", "b", True), ("The answer is: yes,no,no", "yes, no, unknown", False), ("7", "7", False),
    ("The answer is: 3\nWait.\nThe answer is: 4", "4", True), ("The answer is: 3\nThe answer is: 4", "3", False), ("", "7", False),
    ("The answer is: $\\text{Blue Jay}$", "blue jay", True)]


class Bbeh(unittest.TestCase):
    def test_matching(self):
        for answer, want, ok in CASES:
            with self.subTest(answer=answer, want=want):
                self.assertIs(grade.score({"kind": "bbeh", "value": want}, answer), ok)


if __name__ == "__main__":
    unittest.main()
