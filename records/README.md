# Experiment records

The CLI generates run records, split manifests and benchmark JSON in this directory. Commit measured JSON and the manifest together with the code revision that produced them. Accepted candidates reference patch archives under .state. Keep those archives alongside run records for holdout replay.

Each optimizer has its own FPE ledger. The shared baseline and confirmatory holdout have separate ledgers. Resource records capture peak MLX, Python, and OS RSS memory in decimal megabytes and wall-clock time in seconds.
