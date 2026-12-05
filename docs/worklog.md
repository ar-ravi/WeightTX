# WeightTX worklog

## Runtime

The native store maps each shard once and preserves the original checkpoint on disk. The first write saves a tensor-sized undo buffer and a base copy. Named candidates retain bytes only for tensors that differ from the base. Switching a candidate copies its changed tensors and any tensors that have to return to base. Python syncs those tensors to MLX.

The audit log records transaction lineage and validates the sequence and SHA-256 chain. Reopening a log truncates a torn final record and closes an interrupted transaction. Exported safetensors and candidate patch archives hold the edited weights. A model bundle exported for inference must set tie_word_embeddings to false in its model configuration.

## Profiling targets

A one-row update currently incurs a full-tensor backup, and committing computes whole-tensor change statistics. The BF16 readout is large on Qwen3, so benchmark row-edit latency and candidate RSS before deciding whether to add page-level undo or persisted sparse deltas. Initial mapping should be benchmarked separately from page faults incurred when the model first reads the checkpoint.

Protected FisherGate can become ill-conditioned if normal reasoning nearly spans the available representation directions. The solver regularizes covariance and records a failed fit when the diagnostic data does not support a direction. OrthGate, Fisher LDA, Ridge, and LoRA provide comparisons under the same validation and retention rules.

## Empirical status

The native benchmark ran on the official Qwen3-0.6B BF16 checkpoint, verified by SHA-256. The one-row edit had the largest retained RSS delta. Each edit currently records a full readout undo buffer, and the first mutation also records a base copy. The measurements in records/bench_cow.json are from a single execution.

Four native verification cases passed with AddressSanitizer and UndefinedBehaviorSanitizer. Nine Python tests passed in the Codex session. Three Metal tests and one native HumanEval sandbox test were skipped in that session. Both smoke tests passed from macOS Terminal on 5 December 2026.

On macOS 26, the HumanEval worker imports Apple's loader rules, allows metadata checks along the Python and scratch paths, and launches the framework interpreter directly. The profile starts from default deny and permits execution of the selected interpreter by exact path.

The completed baseline recorded 64 correct GSM8K answers out of 100 and zero HumanEval passes out of 64. The generation cap was reached on 71 GSM8K and 63 HumanEval rollouts. The raw record identifies commit 4f449ac, which was HEAD when the run started. The HumanEval startup fixes were working-tree edits at the time and are included with the published record. [Baseline record](../records/v0_baseline.json) · [Split manifest](../records/splits/manifest.json)

Model ablations, frontier hypothesis trajectories, and holdout results remain unmeasured.
