# WeightTX worklog

## Runtime

The native store maps each shard once and preserves the original checkpoint on disk. The first write saves a tensor-sized undo buffer and a base copy. Named candidates retain bytes only for tensors that differ from the base. Switching a candidate copies its changed tensors and any tensors that have to return to base. Python syncs those tensors to MLX.

The audit log records transaction lineage and validates the sequence and SHA-256 chain. Reopening a log truncates a torn final record and closes an interrupted transaction. Exported safetensors and candidate patch archives hold the edited weights. A model bundle exported for inference must set tie_word_embeddings to false in its model configuration.

## Profiling targets

A one-row update currently incurs a full-tensor backup, and committing computes whole-tensor change statistics. The BF16 readout is large on Qwen3, so benchmark row-edit latency and candidate RSS before deciding whether to add page-level undo or persisted sparse deltas. Initial mapping should be benchmarked separately from page faults incurred when the model first reads the checkpoint.

Protected FisherGate can become ill-conditioned if normal reasoning nearly spans the available representation directions. The solver regularizes covariance and records a failed fit when the diagnostic data does not support a direction. OrthGate, Fisher LDA, Ridge, and LoRA provide comparisons under the same validation and retention rules.

## Empirical status

Real model ablations, frontier hypothesis trajectories, and confirmatory accuracy and retention are pending. No experimental improvement or failed frontier hypothesis has been measured.
