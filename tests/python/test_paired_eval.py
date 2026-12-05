from fractions import Fraction
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from weighttx.accounting import BudgetExceededError, ResourceAccountant
from weighttx.datasets import Problem, extract_answer, load, prepare
from weighttx.eval_paired import code_answer, paired_metrics, run_rollouts
from weighttx.student_mlx import Generation, repeated_span


class Student:
    def generate(self, prompt, seed, max_tokens, temperature, top_p):
        return Generation(f"#### {seed}", [seed], bool(seed % 2), False, False)


@unittest.skipUnless(sys.platform == "darwin", "HumanEval uses macOS sandbox-exec")
class HumanEvalSandboxTests(unittest.TestCase):
    problem = Problem("add-one", "def add_one(x):\n", "",
                      "def check(candidate):\n    assert candidate(1) == 2\n", "add_one")
    completion = "def add_one(x):\n    return x + 1\n"

    def test_loads_python_inside_the_sandbox(self):
        try:
            self.assertTrue(code_answer(self.completion, self.problem, diagnostic=True))
        except RuntimeError as error:
            if str(error) == "sandbox-exec: sandbox_apply: Operation not permitted":
                self.skipTest("this macOS session does not permit sandbox-exec")
            raise

    def test_runtime_mapping_and_child_failure_diagnostics(self):
        failure = subprocess.CompletedProcess([], 1, stderr=b"could not load the Python runtime")
        with patch("weighttx.eval_paired.subprocess.run", return_value=failure) as run:
            self.assertFalse(code_answer(self.completion, self.problem))
            with self.assertRaisesRegex(RuntimeError, "could not load the Python runtime"):
                code_answer(self.completion, self.problem, diagnostic=True)
        arguments = run.call_args.args[0]
        profile = arguments[2]
        self.assertIn("(deny default)", profile)
        python_prefix = Path(sys.base_prefix).resolve()
        framework_python = (python_prefix / "Resources/Python.app/Contents/MacOS/Python").resolve()
        if framework_python.is_relative_to(python_prefix) and framework_python.is_file():
            self.assertEqual(arguments[3], str(framework_python))
        else:
            self.assertEqual(arguments[3], str(Path(sys.executable).resolve()))
        self.assertIn(f"(allow process-exec (literal {json.dumps(arguments[3])}))", profile)
        dyld_profile = Path("/System/Library/Sandbox/Profiles/dyld-support.sb")
        if dyld_profile.is_file():
            self.assertIn(f"(import {json.dumps(str(dyld_profile))})", profile)
        metadata_rule = profile.split("(allow file-read-metadata file-test-existence ", 1)[1]
        self.assertIn(f"(path-ancestors {json.dumps(arguments[3])})", metadata_rule)
        self.assertIn(f"(path-ancestors {json.dumps(sys.base_prefix)})", metadata_rule)
        self.assertIn("(allow file-read* file-test-existence ", profile)
        mapping_rule = profile.split("(allow file-map-executable ", 1)[1]
        self.assertIn(json.dumps(str(Path(sys.base_prefix).resolve())), mapping_rule)
        self.assertNotIn("weighttx-retention-", mapping_rule)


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
