#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python=.venv/bin/python
config=configs/qwen3_0.6b_gsm8k.yaml
output=${1:-records/v0_baseline.json}

if (( $# > 1 )); then
    printf 'Usage: bash scripts/run_baseline.sh [output.json]\n' >&2
    exit 2
fi

if [[ ! -x "$python" ]]; then
    printf 'WeightTX virtual environment is missing at %s\n' "$python" >&2
    exit 1
fi
if [[ -e "$output" ]]; then
    printf 'A baseline record already exists at %s\n' "$output" >&2
    exit 1
fi

"$python" -u - "$config" <<'PY'
import json
import sys
from pathlib import Path

import yaml

from weighttx.datasets import Problem
from weighttx.eval_paired import code_answer
from weighttx.student_mlx import StudentMLX

config = yaml.safe_load(Path(sys.argv[1]).read_text())
manifest = json.loads((Path(config["splits"]) / "manifest.json").read_text())
if (len(manifest["splits"]["val"]), len(manifest["splits"]["ret"]), len(config["seeds"])) != (100, 64, 1):
    raise SystemExit("Expected 100 validation examples, 64 retention examples, and one seed")

print("Running HumanEval sandbox smoke test...")
problem = Problem(
    "smoke/add-one",
    "def add_one(x):\n",
    "",
    "def check(candidate):\n    assert candidate(1) == 2\n",
    "add_one",
)
if not code_answer("def add_one(x):\n    return x + 1\n", problem, diagnostic=True):
    raise SystemExit("HumanEval sandbox smoke test failed")
print("HumanEval sandbox smoke test passed.")

print(f"Running {config['model']} generation smoke test...")
student = StudentMLX(config["model"], revision=config.get("model_revision"))
generation = student.generate("What is 17 + 25?", seed=config["seeds"][0], max_tokens=32)
if not generation.tokens:
    raise SystemExit("Qwen3 smoke generation produced no tokens")
print(f"Qwen3 smoke test passed ({len(generation.tokens)} tokens).")
PY

printf 'Starting baseline with 100 validation and 64 retention rollouts...\n'
"$python" -u -m weighttx.cli eval-baseline --config "$config" --out "$output"

"$python" - "$config" "$output" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
manifest = json.loads((Path(config["splits"]) / "manifest.json").read_text())
output = Path(sys.argv[2])
record = json.loads(output.read_text())
if record["method"] != "baseline" or record["identity"]["split_sha256"] != manifest["sha256"]:
    raise SystemExit("Baseline record does not match the configured split manifest")
for split in ("val", "ret"):
    expected = Counter((row["id"], seed) for row in manifest["splits"][split] for seed in config["seeds"])
    actual = Counter((row["problem_id"], row["seed"]) for row in record["baseline"][split])
    if actual != expected:
        raise SystemExit(f"Baseline record has missing, duplicate, or mismatched {split} rollouts")
print(f"Verified all 164 baseline rollouts in {output}.")
PY
