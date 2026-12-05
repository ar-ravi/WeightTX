# WeightTX

Transactional Weight Editing for LLMs.

WeightTX makes targeted checkpoint edits reversible and measurable. A C++20 runtime maps safetensors checkpoints copy-on-write and tracks transactions, named candidates and a SHA-256 audit chain. The Python research harness measures how those edits affect Qwen3 math reasoning and code generation.

## Quick start

Apple Silicon with macOS, Xcode Command Line Tools, and uv.

~~~bash
uv venv --python 3.12
uv pip install -e '.[research,test]'
uv run --no-sync pytest -q
~~~

Run the C++ tests under AddressSanitizer and UndefinedBehaviorSanitizer.

~~~bash
uvx --from cmake cmake -S . -B build/native \
  -DWEIGHTTX_PYTHON=OFF -DWEIGHTTX_TESTS=ON -DWEIGHTTX_SANITIZERS=ON
uvx --from cmake cmake --build build/native
uvx --from cmake ctest --test-dir build/native --output-on-failure
~~~

## What the ablation measures

| Method | Editable weights | How the update is computed |
| --- | --- | --- |
| OrthGate, Fisher LDA, Ridge, Protected FisherGate | The untied Qwen3 reasoning-closure row | Diagnostic hidden states and logit gaps |
| Frontier LLM WSP | The closure row and optional final MLP projections | Forward-only scripts with a bounded tensor and diagnostics API |
| Localized LoRA | The readout and optional final MLP projections | Budgeted supervised adapter steps, fused before inference |

One forward rollout costs 1 FPE per example. Each LoRA training example costs 3 FPE. Candidate selection uses paired seeds, a sign-flip permutation test and a HumanEval retention constraint. Each optimizer has its own budget and shares the same baseline. Records include wall-clock stages and memory peaks.

## Qwen3-0.6B baseline

Both the Qwen3 generation smoke test and the sandboxed HumanEval smoke test passed in macOS Terminal. The baseline used seed 42 and greedy decoding on a 16 GB Apple M5. All 164 rollouts matched the published split manifest. The run took 43 min 37 s and spent 164 FPE.

| Split | Correct | Token cap | Reached cap |
| --- | ---: | ---: | ---: |
| GSM8K validation | 64/100 | 768 | 71/100 |
| HumanEval retention | 0/64 | 512 | 63/64 |

The HumanEval score sits at the floor of the retention metric for these decode settings. Ablations and holdout evaluation are pending. [Baseline record](records/v0_baseline.json) · [Split manifest](records/splits/manifest.json)

## Reproduce an experiment

Run these commands from the repository root. The default config selects Qwen3-0.6B with a 256-FPE optimizer budget and uses the checked-in manifest and baseline. To repeat the smoke tests and baseline on macOS, write the new record to a separate file.

~~~bash
bash scripts/run_baseline.sh records/v0_baseline_repeat.json
~~~

The commands below use the published baseline in records/v0_baseline.json.

~~~bash
weighttx run-fwsp --out records/v1_fwsp.json
weighttx run-lora --max-fpe 256 --out records/v3_lora.json
weighttx run-llm-wsp --provider openai --model "$WEIGHTTX_FRONTIER_MODEL" \
  --max-fpe 256 --out records/v2_llm_wsp.json
weighttx eval-holdout --candidates records/v1_fwsp.json records/v2_llm_wsp.json \
  records/v3_lora.json --out records/final_holdout.json
weighttx plot --records records/ --out docs/figures/
~~~

The frontier command uses OPENAI_API_KEY or ANTHROPIC_API_KEY in the environment. Provider calls send the frontier prompt and the script results to the configured API. Both selection and holdout evaluation require macOS to allow the sandbox-exec profile for HumanEval. The holdout command evaluates validation-selected candidates and records a one-time marker keyed to the model and split.

For the minimal diagnostic preset, set diagnostic_rollouts to 8. For Qwen3-1.7B, use its separate config and generate records/v0_baseline_1.7b.json first.

## Copy-on-write benchmark

~~~bash
uvx --from cmake cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release \
  -DWEIGHTTX_PYTHON=OFF -DWEIGHTTX_BENCHMARKS=ON
uvx --from cmake cmake --build build/bench
weighttx bench-cow --model Qwen/Qwen3-0.6B \
  --binary build/bench/bench_cow --out records/bench_cow.json
~~~

### Qwen3-0.6B benchmark on Apple Silicon

| Workload | Wall time (ms) | Minor faults per iteration | RSS delta (MB) |
| --- | ---: | ---: | ---: |
| Full reload | 6210.69 | 92106 | 23.77 |
| Initial mmap | 2.31 | 3 | 0.00 |
| Row edit and rollback | 1074.88 | 57002 | 913.33 |
| Candidate switch | 223.80 | 36344 | 254.80 |

One run on the 1.50 GB BF16 checkpoint. RSS is sampled before and after each benchmark, so it does not describe peak memory. The initial mapping avoids touching tensor data. A row edit still backs up the full readout tensor. [Raw benchmark record](records/bench_cow.json)

GSM8K and HumanEval ablation results are pending. [Implementation notes](docs/worklog.md) describe verification and known limitations.
