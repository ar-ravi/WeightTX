from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from weighttx.accounting import BudgetExceededError, ResourceAccountant
from weighttx.datasets import Problem, extract_answer, load, prepare
from weighttx.eval_paired import paired_metrics, run_rollouts
from weighttx.student_mlx import Generation, repeated_span


class Student:
    def generate(self, prompt, seed, max_tokens, temperature, top_p):
        return Generation(f"#### {seed}", [seed], bool(seed % 2), False, False)


class PairedEvaluationTests(unittest.TestCase):
    def test_identical_seeds_zero_patch(self):
        problems = [Problem("first", "Problem one", "#### 1"), Problem("second", "Problem two", "#### 2")]
        ledger = ResourceAccountant(8)
        before = run_rollouts(Student(), problems, [1, 2], 8, ledger)
        after = run_rollouts(Student(), problems, [1, 2], 8, ledger)
        report = paired_metrics(before, after)
        self.assertEqual((report["delta"], report["w_to_r"], report["r_to_w"], report["p_signflip"]), (0, 0, 0, 1))
        self.assertEqual(ledger.spent, 8)
        with self.assertRaises(BudgetExceededError):
            run_rollouts(Student(), problems, [1], 8, ledger)
        self.assertEqual(ledger.spent, 8)
        with self.assertRaises(ValueError):
            paired_metrics(before, after[::-1])

    def test_exact_numeric_answers_and_loop(self):
        self.assertEqual(extract_answer(r"First 10, then \boxed{-1,024.50}."), Fraction(-2049, 2))
        self.assertEqual(extract_answer(r"Answer: \boxed{\frac{3}{8}}."), Fraction(3, 8))
        self.assertEqual(extract_answer("#### -5/4."), Fraction(-5, 4))
        self.assertEqual(extract_answer("there are 1,752."), 1752)
        self.assertIsNone(extract_answer("No numeric answer"))
        self.assertTrue(repeated_span(list(range(16)) * 3))

    def test_split_content_integrity(self):
        source = {name: [Problem(f"{name}/{i}", f"{name} question {i}", "1") for i in range(8)]
                  for name in ("train", "test", "ret")}
        with TemporaryDirectory() as temp:
            out = Path(temp)
            one = prepare(out, seed=4, diag=3, val=4, holdout=2, ret=2, source=source)
            two, visible = load(out, source=source)
            self.assertEqual(one, two)
            self.assertEqual(set(visible), {"diag", "val", "ret"})
            source["train"] = [Problem(row.id, row.question, "changed") for row in source["train"]]
            with self.assertRaises(ValueError):
                load(out, source=source)
