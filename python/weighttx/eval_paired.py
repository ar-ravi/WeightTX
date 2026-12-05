"""Paired inference, per-problem uncertainty, and held-out code execution."""

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap

import numpy as np

from .datasets import extract_answer

MATH_INSTRUCTION = "\nGive your final answer as a number in \\boxed{}."


@dataclass(frozen=True)
class Rollout:
    problem_id: str
    seed: int
    correct: bool
    tokens: int
    closed: bool
    truncated: bool
    loop: bool


def code_answer(text, problem, timeout=3, *, diagnostic=False):
    if sys.platform != "darwin" or not shutil.which("sandbox-exec"):
        raise RuntimeError("HumanEval execution requires macOS sandbox-exec")
    import ast
    import json
    import re

    matches = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    completion = matches[-1].strip("\n") if matches else text.split("</think>")[-1].strip("\n")
    if len(completion) > 64_000:
        return False
    if not re.search(rf"(?m)^def {re.escape(problem.entry_point)}\s*\(", completion):
        completion = problem.question + "\n" + textwrap.indent(textwrap.dedent(completion), "    ")
    try:
        candidate = ast.parse(completion)
    except SyntaxError:
        return False
    for node in ast.walk(candidate):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False
        if isinstance(node, ast.Name) and node.id in {
            "open", "compile", "exec", "eval", "getattr", "setattr", "vars", "globals", "locals", "__import__",
        }:
            return False
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            allowed = {"math", "typing", "collections", "itertools", "functools", "string", "re", "bisect",
                       "heapq", "operator", "statistics", "fractions", "decimal", "random"}
            if any(name not in allowed for name in names) or getattr(node, "level", 0):
                return False
    if not re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", problem.entry_point):
        raise ValueError("Invalid HumanEval entry point")
    with tempfile.TemporaryDirectory(prefix="weighttx-retention-") as temp:
        directory = Path(temp).resolve()
        path = directory / "check.py"
        limits = (
            "import resource\n"
            "resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
            "resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))\n"
            "try:\n resource.setrlimit(resource.RLIMIT_DATA, (268435456, 268435456))\n"
            "except (OSError, ValueError):\n pass\n"
            "del resource\n"
        )
        path.write_text(limits + completion + "\n" + problem.test + f"\ncheck({problem.entry_point})\n")
        python_prefix = Path(sys.base_prefix).resolve()
        interpreter_path = Path(sys.executable).resolve()
        # Framework Python may ship a launcher that spawns the actual interpreter.
        framework_python = (python_prefix / "Resources/Python.app/Contents/MacOS/Python").resolve()
        if framework_python.is_relative_to(python_prefix) and framework_python.is_file():
            interpreter_path = framework_python
        interpreter = str(interpreter_path)
        executable = f"(literal {json.dumps(interpreter)})"
        python_root = json.dumps(str(python_prefix))
        runtime_paths = f'{executable} (subpath {python_root}) (subpath "/usr/lib") (subpath "/System/Library")'
        scratch_path = f"(subpath {json.dumps(str(directory))})"
        # realpath needs metadata for every path component, including symlink aliases.
        metadata_paths = (interpreter, sys.base_prefix, str(python_prefix), temp, str(directory))
        ancestors = " ".join(f"(path-ancestors {json.dumps(name)})" for name in dict.fromkeys(metadata_paths))
        # On recent macOS releases dyld starts from the sealed OS Cryptex.
        dyld_profile = Path("/System/Library/Sandbox/Profiles/dyld-support.sb")
        dyld_rules = f"(import {json.dumps(str(dyld_profile))}) " if dyld_profile.is_file() else ""
        profile = (
            f"(version 1) (deny default) {dyld_rules}(allow process-exec {executable}) (allow sysctl-read) "
            f'(allow file-read* file-test-existence {runtime_paths} (literal "/dev/null") {scratch_path}) '
            f"(allow file-read-metadata file-test-existence {ancestors}) "
            f"(allow file-map-executable {runtime_paths})"
        )
        try:
            result = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", profile, interpreter, "-I", "-S", "-B", str(path)],
                cwd=directory, env={"LANG": "C"},
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            if diagnostic:
                raise RuntimeError(f"HumanEval sandbox timed out after {timeout} seconds") from error
            return False
        if result.stderr.startswith(b"sandbox-exec:"):
            raise RuntimeError(result.stderr.decode(errors="replace").strip())
        if diagnostic and result.returncode:
            detail = result.stderr.decode(errors="replace").strip()[:4000]
            message = f"HumanEval subprocess exited with status {result.returncode}"
            raise RuntimeError(f"{message}\n{detail}" if detail else message)
        return result.returncode == 0


def run_rollouts(student, dataset, seeds, max_tokens, ledger=None, *, temperature=0.0,
                 top_p=0.95, retention=False):
    from contextlib import nullcontext

    if not dataset or not seeds:
        raise ValueError("Evaluation requires problems and seeds")
    if ledger:
        ledger.charge(len(dataset) * len(seeds))
    results = []
    for problem in dataset:
        prompt = problem.question if retention else problem.question + MATH_INSTRUCTION
        for seed in seeds:
            with ledger.time("student_forward_s") if ledger else nullcontext():
                generation = student.generate(prompt, seed, max_tokens, temperature, top_p)
            if retention:
                correct = code_answer(generation.text, problem)
            else:
                target = extract_answer(problem.answer)
                if target is None:
                    raise ValueError(f"Invalid gold answer for {problem.id}")
                correct = extract_answer(generation.text) == target
            results.append(Rollout(problem.id, seed, correct, len(generation.tokens),
                                   generation.closed, generation.hit_max_tokens, generation.loop))
    return results


def paired_metrics(base, candidate, permutation_seed=42, permutations=10_000):
    if not base or len(base) != len(candidate) or permutations < 1:
        raise ValueError("Invalid paired evaluation sizes")
    groups = {}
    flips = dict.fromkeys(("w_to_r", "r_to_w", "r_to_r", "w_to_w"), 0)
    seen = set()
    for before, after in zip(base, candidate, strict=True):
        key = (before.problem_id, before.seed)
        if key != (after.problem_id, after.seed) or key in seen:
            raise ValueError("Rollouts must match by unique problem and seed")
        seen.add(key)
        groups.setdefault(before.problem_id, []).append(int(after.correct) - int(before.correct))
        label = ("r" if before.correct else "w") + "_to_" + ("r" if after.correct else "w")
        flips[label] += 1

    diffs = np.array([np.mean(row) for row in groups.values()], dtype=np.float64)
    gain = float(diffs.mean())
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    rng = np.random.default_rng(permutation_seed)
    extreme = 0
    for start in range(0, permutations, 256):
        signs = 2 * rng.integers(0, 2, size=(min(256, permutations - start), len(diffs)), dtype=np.int8) - 1
        scores = signs @ diffs / len(diffs)
        extreme += int(np.count_nonzero(np.abs(scores) >= abs(gain) - 1e-14))
    metrics = dict(flips, delta=gain, se=se, z=gain / (se + 1e-12),
                   p_signflip=(1 + extreme) / (1 + permutations))
    for label, rows in [("base", base), ("cand", candidate)]:
        for field, key in [("correct", "acc"), ("tokens", "avg_tokens"), ("closed", "closure_rate"),
                           ("truncated", "truncation_rate"), ("loop", "loop_rate")]:
            metrics[f"{key}_{label}"] = sum(getattr(item, field) for item in rows) / len(rows)
    return metrics


def retention_metrics(base, candidate, epsilon=0.02):
    score = paired_metrics(base, candidate)
    return {key: score[key] for key in ("acc_base", "acc_cand", "delta")} | {
        "passed_constraint": score["delta"] >= -epsilon
    }
