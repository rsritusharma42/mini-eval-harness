import json
import tempfile
import unittest
from pathlib import Path

from evalharness.backends import FileBackend, ReferenceBackend
from evalharness.cli import build_report, load_problems, main, run
from evalharness.graders import extract_final_answer, grade, parse_number

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "examples" / "sample.jsonl"
RESPONSES = ROOT / "examples" / "sample-responses.jsonl"


class ExtractionTests(unittest.TestCase):
    def test_final_answer_takes_last_marker_and_strips_markup(self):
        text = "Final answer: 3\nWait, recheck.\nFinal answer: **4**."
        self.assertEqual(extract_final_answer(text), "4")

    def test_missing_final_answer(self):
        self.assertIsNone(extract_final_answer("The answer is 4"))

    def test_parse_number_variants(self):
        self.assertEqual(parse_number("3/10"), parse_number("0.3"))
        self.assertEqual(parse_number("1,500 tasks"), 1500)
        self.assertEqual(parse_number("40 km/h"), 40)
        self.assertIsNone(parse_number("none"))


class CheckTests(unittest.TestCase):
    def problem(self, checks, answer="10", final_answer=True, **extra):
        return {"id": "t", "prompt": "p", "answer": answer, "checks": checks, "final_answer": final_answer, **extra}

    def test_numeric_uses_final_answer_line(self):
        p = self.problem([{"type": "numeric"}])
        self.assertTrue(grade(p, "220 - 200 = 20? No.\nFinal answer: 10 rupees").passed)
        self.assertFalse(grade(p, "Final answer: 20").passed)

    def test_numeric_falls_back_to_last_number(self):
        p = self.problem([{"type": "numeric"}])
        self.assertTrue(grade(p, "So the pen costs 10").passed)

    def test_numeric_fraction_tolerance(self):
        p = self.problem([{"type": "numeric"}], answer="1/3")
        self.assertTrue(grade(p, "Final answer: 0.3333").passed)
        self.assertFalse(grade(p, "Final answer: 1/2").passed)

    def test_exact_accepts_alternatives_case_insensitively(self):
        p = self.problem([{"type": "exact"}], answer="suitcase", accept=["the suitcase"])
        self.assertTrue(grade(p, "Final answer: The Suitcase.").passed)
        self.assertFalse(grade(p, "Final answer: trophy").passed)
        self.assertFalse(grade(p, "suitcase").passed)  # no Final answer line

    def test_raw_checks(self):
        p = self.problem([{"type": "line_count", "value": 3}, {"type": "not_regex", "pattern": r"^\s*\d+[.)]", "flags": "m"}],
                         final_answer=False)
        self.assertTrue(grade(p, "Banana\nLemon\nMango").passed)
        self.assertFalse(grade(p, "1. Banana\n2. Lemon\n3. Mango").passed)
        self.assertFalse(grade(p, "Here are three:\nBanana\nLemon\nMango").passed)

    def test_exact_raw_and_word_limit(self):
        self.assertTrue(grade(self.problem([{"type": "exact_raw", "value": "OK"}], final_answer=False), " OK\n").passed)
        self.assertFalse(grade(self.problem([{"type": "exact_raw", "value": "OK"}], final_answer=False), "OK.").passed)
        p = self.problem([{"type": "max_words", "value": 3}, {"type": "contains", "values": ["sun"]}], final_answer=False)
        self.assertTrue(grade(p, "Sunlight feeds plants").passed)
        self.assertFalse(grade(p, "Plants eat sunlight daily").passed)

    def test_unknown_check_type_is_an_error(self):
        with self.assertRaises(ValueError):
            grade(self.problem([{"type": "vibes"}]), "Final answer: 10")


class RunTests(unittest.TestCase):
    def test_reference_backend_scores_100_percent(self):
        results = run(load_problems(SAMPLE), ReferenceBackend())
        self.assertTrue(all(r["passed"] for r in results))

    def test_file_backend_grades_saved_replies(self):
        results = {r["id"]: r for r in run(load_problems(SAMPLE), FileBackend(RESPONSES))}
        self.assertTrue(results["ex-001"]["passed"])
        self.assertTrue(results["ex-002"]["passed"])
        self.assertFalse(results["ex-003"]["passed"])  # wrong answer
        self.assertFalse(results["ex-004"]["passed"])  # extra intro line

    def test_report_lists_failures(self):
        results = run(load_problems(SAMPLE), FileBackend(RESPONSES))
        report = build_report(results, "Sample")
        self.assertIn("2/4 passed", report)
        self.assertIn("### ex-003", report)

    def test_cli_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, rep = Path(tmp, "r.jsonl"), Path(tmp, "r.md")
            main(["run", "--data", str(SAMPLE), "--backend", "reference", "--out", str(out), "--report", str(rep)])
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertIn("4/4 passed", rep.read_text(encoding="utf-8"))

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "dup.jsonl")
            row = json.dumps({"id": "a", "prompt": "p", "answer": "1", "checks": [{"type": "numeric"}]})
            path.write_text(row + "\n" + row + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_problems(str(path))


if __name__ == "__main__":
    unittest.main()
