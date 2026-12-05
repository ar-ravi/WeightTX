"""Create reproducible disjoint splits and verify their content on load."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import re


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    answer: str
    test: str = ""
    entry_point: str = ""


_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_FRACTION = rf"{_NUMBER}(?:\s*/\s*{_NUMBER})?"


def extract_answer(text):
    marked = list(re.finditer(rf"\\boxed\s*\{{\s*({_FRACTION})\s*\}}|####\s*({_FRACTION})", text))
    latex = list(re.finditer(rf"\\boxed\s*\{{\s*([+-]?)\\frac\{{({_NUMBER})\}}\{{({_NUMBER})\}}\s*\}}", text))
    candidates = [(m.start(), m.group(1) or m.group(2)) for m in marked]
    candidates += [(m.start(), f"{m.group(1)}{m.group(2).lstrip('+')}/{m.group(3)}") for m in latex]
    if not candidates:
        candidates = [(m.start(), m.group()) for m in re.finditer(_FRACTION, text)]
    for _, value in sorted(candidates, reverse=True):
        try:
            terms = [Fraction(term.strip().replace(",", "")) for term in value.split("/")]
            return terms[0] if len(terms) == 1 else terms[0] / terms[1]
        except (ValueError, ZeroDivisionError):
            continue
    return None


def source_splits(revisions=None, needed=("train", "test", "ret")):
    from datasets import load_dataset

    revisions = revisions or {}
    result = {}
    for split in ("train", "test"):
        if split in needed:
            rows = load_dataset("openai/gsm8k", "main", split=split, revision=revisions.get("gsm8k"))
            result[split] = [Problem(f"gsm8k/{split}/{i}", row["question"], row["answer"])
                             for i, row in enumerate(rows)]
    if "ret" in needed:
        rows = load_dataset("openai/openai_humaneval", split="test", revision=revisions.get("humaneval"))
        result["ret"] = [Problem(row["task_id"], row["prompt"], row["canonical_solution"],
                                 row["test"], row["entry_point"]) for row in rows]
    return result


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _identity(problem):
    return _digest(vars(problem))


def _question_key(problem):
    return " ".join(problem.question.split()).casefold()


def prepare(directory, seed=42, diag=16, val=100, holdout=200, ret=64, revisions=None, source=None):
    if min(diag, val, holdout, ret) < 1:
        raise ValueError("All split sizes must be positive")
    rng = random.Random(seed)
    source = source if source is not None else source_splits(revisions)
    pools = {name: rng.sample(items, len(items)) for name, items in source.items()}
    unique = set()

    def take(pool, count):
        result = []
        while pools[pool] and len(result) < count:
            item = pools[pool].pop()
            key = _question_key(item)
            if key not in unique:
                unique.add(key)
                result.append({"id": item.id, "sha256": _identity(item)})
        if len(result) != count:
            raise ValueError(f"Insufficient unique examples from {pool}")
        return result

    splits = {"diag": take("train", diag), "val": take("train", val),
              "holdout": take("test", holdout), "ret": take("ret", ret)}
    manifest = {"schema_version": 1, "seed": seed, "revisions": revisions or {},
                "splits": splits, "sha256": _digest(splits)}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise FileExistsError(f"Split manifest already exists with different contents: {path}")
    else:
        with path.open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
    return manifest


def load(directory, allowed=("diag", "val", "ret"), source=None):
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or _digest(manifest["splits"]) != manifest["sha256"]:
        raise ValueError("Invalid split manifest integrity")
    ids = [item["id"] for split in manifest["splits"].values() for item in split]
    if len(ids) != len(set(ids)):
        raise ValueError("Overlapping manifest IDs")
    pools = {"diag": "train", "val": "train", "ret": "ret", "holdout": "test"}
    needed = {pools[name] for name in allowed}
    source = source if source is not None else source_splits(manifest["revisions"], needed)
    available = {pool: {p.id: p for p in source[pool]} for pool in needed}
    result = {}
    seen = set()
    for split in allowed:
        selected = []
        for spec in manifest["splits"][split]:
            problem = available[pools[split]].get(spec["id"])
            if problem is None or _identity(problem) != spec["sha256"]:
                raise ValueError(f"Dataset changed for {spec['id']}")
            key = _question_key(problem)
            if key in seen:
                raise ValueError("Overlapping questions")
            seen.add(key)
            selected.append(problem)
        result[split] = selected
    return manifest, result
