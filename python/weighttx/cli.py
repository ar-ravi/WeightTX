"""Reproducible command-line entry points for WeightTX."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

VARIANTS = ("orthgate", "fisher_lda", "ridge", "protected_fishergate")
DEFAULT_CONFIG = "configs/qwen3_0.6b_gsm8k.yaml"


def _options(parser, config=True, budget=False):
    if config:
        parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    if budget:
        parser.add_argument("--max-fpe", type=int)
    return parser


def _read_config(path):
    import yaml

    with open(path) as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or not {"model", "splits", "seeds", "max_fpe"} <= config.keys():
        raise ValueError("Configuration requires model, splits, seeds, and max_fpe")
    return config


def _bench(args):
    from .student_mlx import resolve_checkpoint

    installed = Path(__file__).with_name("bench_cow")
    binary = args.binary or (str(installed) if installed.is_file() else shutil.which("bench_cow"))
    if not binary:
        raise ValueError("Build with -DWEIGHTTX_BENCHMARKS=ON or supply --binary")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    path = Path(args.model)
    checkpoint = path.resolve() if path.exists() else resolve_checkpoint(args.model)
    subprocess.run([binary, str(checkpoint), "--benchmark_out_format=json",
                    f"--benchmark_out={args.out}", f"--benchmark_min_time={args.min_time}"], check=True)


def main():
    parser = argparse.ArgumentParser(prog="weighttx", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    bench = _options(commands.add_parser("bench-cow"), config=False)
    bench.add_argument("--model", required=True)
    bench.add_argument("--binary")
    bench.add_argument("--min-time", default="0.1s")

    prepare = _options(commands.add_parser("prepare-splits"), config=False)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--diag", type=int, default=16)
    prepare.add_argument("--val", type=int, default=100)
    prepare.add_argument("--holdout", type=int, default=200)
    prepare.add_argument("--ret", type=int, default=64)
    prepare.add_argument("--gsm8k-revision")
    prepare.add_argument("--humaneval-revision")

    _options(commands.add_parser("eval-baseline"))
    analytic = _options(commands.add_parser("run-fwsp"), budget=True)
    analytic.add_argument("--variants", default=",".join(VARIANTS))
    frontier = _options(commands.add_parser("run-llm-wsp"), budget=True)
    frontier.add_argument("--provider", choices=("openai", "anthropic"), required=True)
    frontier.add_argument("--model", help="Frontier provider model name")
    _options(commands.add_parser("run-lora"), budget=True)
    holdout = _options(commands.add_parser("eval-holdout"))
    holdout.add_argument("--candidates", nargs="+", type=Path, required=True)
    plot = _options(commands.add_parser("plot"), config=False)
    plot.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.command == "bench-cow":
            _bench(args)
        elif args.command == "prepare-splits":
            from .datasets import prepare as prepare_splits

            revisions = {name: value for name, value in (("gsm8k", args.gsm8k_revision),
                         ("humaneval", args.humaneval_revision)) if value}
            manifest = prepare_splits(args.out, args.seed, args.diag, args.val, args.holdout, args.ret, revisions)
            print(manifest["sha256"])
        elif args.command == "plot":
            from .plotting import plot as create_plots

            create_plots(args.records, args.out)
        else:
            from . import experiment

            config = _read_config(args.config)
            if args.command == "eval-baseline":
                experiment.baseline(config, args.out)
            elif args.command == "run-fwsp":
                variants = tuple(args.variants.split(","))
                if set(variants) - set(VARIANTS) or len(variants) != len(set(variants)):
                    raise ValueError("Supply a unique comma-separated list of supported variants")
                results = []
                for variant in variants:
                    output = args.out if len(variants) == 1 else args.out.with_stem(f"{args.out.stem}_{variant}")
                    results.append(experiment.fwsp(config, output, variant, args.max_fpe))
                if len(results) > 1:
                    experiment.write_json(args.out, {"schema_version": "1.0", "runs": results})
            elif args.command == "run-llm-wsp":
                model = args.model or config.get("frontier_model")
                if not model:
                    raise ValueError("Specify the frontier API model with --model")
                experiment.frontier(config, args.out, args.provider, model, args.max_fpe)
            elif args.command == "run-lora":
                experiment.lora(config, args.out, args.max_fpe)
            elif args.command == "eval-holdout":
                experiment.confirm(config, args.candidates, args.out)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"weighttx: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
