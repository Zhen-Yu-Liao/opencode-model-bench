import unittest

from bench import answers, grade, ifbench_rules, ifeval_rules, packrows, scoring

YES = {
    "keywords:existence": ({"keywords": ["apple", "pear"]}, "An apple and a pear.", "Only an apple."),
    "keywords:frequency": ({"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat Cat", "one cat"),
    "keywords:forbidden_words": ({"forbidden_words": ["bad"]}, "all good", "a bad day"),
    "keywords:letter_frequency": ({"letter": "z", "let_frequency": 2, "let_relation": "less than"}, "zoo", "zzz"),
    "length_constraints:number_sentences": ({"num_sentences": 3, "relation": "less than"}, "One. Two.",
                                            "One. Two. Three."),
    "length_constraints:number_paragraphs": ({"num_paragraphs": 2}, "a\n***\nb", "a\n***\n\n***\nb"),
    "length_constraints:number_words": ({"num_words": 3, "relation": "at least"}, "one two three", "one two"),
    "length_constraints:nth_paragraph_first_word": (
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"}, "First.\n\nThen, more.", "First.\n\nNo."),
    "detectable_content:number_placeholders": ({"num_placeholders": 2}, "[name] at [place]", "[name] only"),
    "detectable_content:postscript": ({"postscript_marker": "P.S."}, "Hi.\nP.S. bye", "Hi. bye"),
    "detectable_format:number_bullet_lists": ({"num_bullets": 2}, "* a\n* b", "* a\n* b\n* c"),
    "detectable_format:constrained_response": ({}, "My answer is yes.", "Yes."),
    "detectable_format:number_highlighted_sections": ({"num_highlights": 2}, "*a* and *b*", "*a* only"),
    "detectable_format:multiple_sections": ({"section_spliter": "Section", "num_sections": 2},
                                            "Section 1\nx\nSection 2\ny", "Section 1\nx"),
    "detectable_format:json_format": ({}, '```json\n{"a": 1}\n```', "{a: 1}"),
    "detectable_format:title": ({}, "<<Poem>>\ntext", "Poem\ntext"),
    "combination:two_responses": ({}, "first******second", "same******same"),
    "combination:repeat_prompt": ({"prompt_to_repeat": "Say hi"}, "say hi. Hi!", "Hi!"),
    "startend:end_checker": ({"end_phrase": "Any questions?"}, "Done. Any questions?", "Done."),
    "change_case:capital_word_frequency": ({"capital_frequency": 2, "capital_relation": "at least"},
                                           "WOW so COOL", "wow so COOL"),
    "change_case:english_capital": ({}, "ALL CAPS HERE", "Not caps"),
    "change_case:english_lowercase": ({}, "all lower", "Not lower"),
    "punctuation:no_comma": ({}, "no commas here", "one, two"),
    "startend:quotation": ({}, '"quoted"', "not quoted"),
}


class GraderTests(unittest.TestCase):
    def test_every_ifeval_rule_has_a_pass_and_a_fail(self):
        self.assertEqual(set(YES), set(ifeval_rules.RULES))
        for name, (opts, good, bad) in YES.items():
            self.assertTrue(ifeval_rules.check(name, opts, good), name)
            self.assertFalse(ifeval_rules.check(name, opts, bad), name)
        self.assertFalse(ifeval_rules.check("punctuation:no_comma", {}, "   "))

    def test_choice_math_int_and_text(self):
        mc = {"kind": "choice", "letters": "ABCD", "value": "C"}
        for ok in ["Reasoning...\nAnswer: C", "The answer is (C).", "\\boxed{C}", "C"]:
            self.assertTrue(grade.score(mc, ok), ok)
        for bad in ["Answer: B", "C or D", "It could be C. Answer: D", ""]:
            self.assertFalse(grade.score(mc, bad), bad)
        math = {"kind": "math", "value": "\\frac{1}{2}"}
        self.assertTrue(grade.score(math, "so \\boxed{\\dfrac{1}{2}}"))
        self.assertTrue(grade.score(math, "Answer: 0.5"))
        self.assertFalse(grade.score(math, "\\boxed{\\frac{1}{3}}"))
        self.assertTrue(grade.score({"kind": "int", "value": 70}, "...\\boxed{070}"))
        self.assertFalse(grade.score({"kind": "int", "value": 70}, "\\boxed{71}"))
        self.assertFalse(grade.score(mc, "Answer: C or D"))
        self.assertTrue(grade.score(mc, "Answer: C. A short reason."))
        self.assertFalse(grade.score({"kind": "int", "value": 5}, "Steps give 70.5, so it is unclear"))
        self.assertTrue(grade.score({"kind": "int", "value": 5}, "5"))
        text = {"kind": "exact_norm", "value": "Marie Curie"}
        self.assertTrue(grade.score(text, "Explanation...\nAnswer: marie curie."))
        self.assertFalse(grade.score(text, "Answer: Pierre Curie"))
        for bad, value in [("Answer: 1,2", "1.2"), ("Answer: 3:14", "3.14")]:  # punctuation inside a number counts
            self.assertFalse(grade.score({"kind": "exact_norm", "value": value}, bad))
        self.assertTrue(grade.score({"kind": "exact_norm", "value": "3.14"}, "Answer: 3.14."))
        blocked = type("Blocked", (), {"unavailable": lambda self: True})()
        code_q = {"grader": {"kind": "code"}}
        self.assertIsNone(scoring.judge(code_q, {"status": "truncated", "answer": ""}, blocked))
        self.assertFalse(grade.score({"kind": "math", "value": "1"}, "\\boxed{1e400}"))
        self.assertIn(ifeval_rules.is_json("[" * 100_000 + "]" * 100_000), (True, False))  # never raises

    def test_rows_become_questions(self):
        q = packrows.mmlu_pro({"question_id": 7, "category": "law", "question": "Q?",
                               "options": ["a", "b", "c"], "answer": "B"})
        self.assertEqual((q["id"], q["grader"]["letters"], q["grader"]["value"]), ("q7", "ABC", "B"))
        row = {"Record ID": "recX", "High-level domain": "Physics", "Question": "Q",
               "Correct Answer": "right", "Incorrect Answer 1": "w1", "Incorrect Answer 2": "w2",
               "Incorrect Answer 3": "w3"}
        g = packrows.gpqa(row)
        letter = g["grader"]["value"]
        self.assertIn(f"{letter}) right", g["prompt"])
        self.assertEqual(g, packrows.gpqa(row))  # shuffle is deterministic
        self.assertEqual(packrows.aime({"id": 3, "problem": "P", "answer": "042"})["grader"]["value"], 42)
        self.assertIsNone(packrows.hle({"id": "h", "image": "data:...", "question": "q", "answer": "A",
                                        "answer_type": "multipleChoice", "category": "Math"}))
        lang = {"key": 1, "prompt": "p", "instruction_id_list": ["language:response_language"],
                "kwargs": [{"language": "fr"}]}
        self.assertIsNone(packrows.ifeval(lang))
        ok = {"key": 2, "prompt": "p", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{"x": None}]}
        self.assertEqual(packrows.ifeval(ok)["grader"]["checks"], [["punctuation:no_comma", {}]])

    def test_ifbench_rows_and_grading(self):
        row = {"key": "9", "prompt": "Say hi. Include keyword sky once.", "instruction_id_list": ["count:keywords_multiple"],
               "kwargs": [{"keyword1": "sky", "N": None}]}
        q = packrows.ifbench(row)
        self.assertEqual((q["id"], q["category"]), ("ifbench-9", "count"))
        self.assertEqual(q["grader"]["kwargs"], [{"keyword1": "sky"}])
        verdict = grade.score(q["grader"], "hi sky")
        if ifbench_rules.registry() is None:  # without the official checkers the answer is left unscored
            self.assertIsNone(verdict)
        self.assertFalse(grade.score(q["grader"], "   ") or False)

    def test_huge_exponents_are_refused_fast(self):
        for text in ("Answer: 1e1000000000", "Answer: 1E-999999999", "Answer: " + "9" * 5000):
            self.assertIsNone(answers.integer(text))
            self.assertFalse(answers.same_math(text.split(": ")[1], "10"))
        self.assertEqual(answers.integer("Answer: 1e3"), 1000)


class ClosingAnswerTests(unittest.TestCase):
    """Correct answers that an earlier version rejected."""

    def test_the_closing_line_wins_over_an_earlier_box_and_bold_is_ignored(self):
        spec = {"kind": "int", "value": 252}
        self.assertTrue(grade.score(spec, "so \\boxed{h(a)=10}\n\nAnswer: 252"))
        self.assertTrue(grade.score(spec, "**Answer: 252**"))
        self.assertTrue(grade.score(spec, "Answer: 25\n\nso \\boxed{252}"))
        self.assertFalse(grade.score(spec, "\\boxed{252}\n\nAnswer: 10"))
        self.assertTrue(grade.score({"kind": "choice", "letters": "ABCD", "value": "C"}, "\\boxed{x=1}\n**Answer: C**"))

    def test_bbeh_accepts_the_angle_brackets_of_its_examples(self):
        spec = {"kind": "bbeh", "value": "no, unknown, no"}
        self.assertTrue(grade.score(spec, "The answer is: <no, unknown, no>"))
        self.assertFalse(grade.score(spec, "The answer is: <no, unknown, yes>"))


if __name__ == "__main__":
    unittest.main()
