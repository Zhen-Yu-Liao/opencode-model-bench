import unittest

from bench.legacy_answer import difference_answer


class EvidenceScoreTests(unittest.TestCase):
    def test_citation_bullets_cannot_satisfy_subtraction(self):
        def check(op):
            return difference_answer(
                f"Answer: 300 USD billion\nCalculation: 1.7 {op} 1.4 = 0.3 trillion = 300 billion"
                "\n- A.pdf, PDF page 2: excerpt\n- B.pdf, PDF page 4: excerpt",
                1.7, 1.4, 1000, [("A.pdf",2),("B.pdf",4)], 0.05,
            )
        good, bad = check("-"), check("+")
        self.assertTrue(good["calculation"])
        self.assertTrue(bad["citation_labels_present"])
        self.assertFalse(bad["calculation"])
        self.assertIsNone(good["citation_claim_entailment"])
