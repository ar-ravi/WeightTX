"""Orchestrate shared-baseline experiments with auditable, replayable candidates."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

import numpy as np

from .accounting import ResourceAccountant, hardware
from .datasets import extract_answer, load
from .eval_paired import MATH_INSTRUCTION, Rollout, paired_metrics, retention_metrics, run_rollouts
from .student_mlx import StudentMLX


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def git_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def patch_record(stats, ortho_error=None):
    return {"tensors_touched": stats.tensors_touched,
            "params_modified_pct": 100 * stats.num_changed_elements / max(1, stats.total_elements),
            "num_changed_elements": stats.num_changed_elements, "total_elements": stats.total_elements,
            "l2_delta": stats.l2_norm, "linf_delta": stats.linf_norm,
            "max_rel_change": stats.max_rel_change, "sha256_after": stats.sha256_after,
            "orthogonality_err_linf": ortho_error}


def _model_identity(path):
    files = sorted(path.glob("model*.safetensors"))
    if not files:
        raise ValueError("No model weights found")
    hash_value = sha256()
    paths = files + [path / "config.json"]
    paths += sorted(path.glob("*tokenizer*"))
    paths += sorted(path.glob("chat_template*"))
    paths += sorted(path.glob("generation_config.json"))
    paths += sorted(path.glob("model*.index.json"))
    for file in paths:
        if not file.is_file():
            continue
        hash_value.update(f"{file.name}:{file.stat().st_size}:".encode())
        with file.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                hash_value.update(chunk)
    return hash_value.hexdigest()


class Experiment:
    def __init__(self, config, output, max_fpe=None, confirmatory=False):
        self.config = config
        self.output = Path(output)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid.uuid4().hex
        self.ledger = ResourceAccountant(config["max_fpe"] if max_fpe is None else max_fpe)
        allowed = ("holdout", "ret") if confirmatory else ("diag", "val", "ret")
        self.manifest, self.splits = load(config["splits"], allowed=allowed)
        self.student = StudentMLX(config["model"], self.output.with_name(f"{self.run_id}.wal.jsonl"),
                                  revision=config.get("model_revision"))
        self.ledger.reset_device_peak()
        self.student.store.save_candidate("base")
        self.max_tokens = config.get("max_tokens", 512)
        self.ret_tokens = config.get("retention_max_tokens", self.max_tokens)
        self.seeds = tuple(config["seeds"])
        self.temperature = config.get("temperature", 0.0)
        self.top_p = config.get("top_p", 0.95)
        self.epsilon = config.get("retention_epsilon", 0.02)
        if not self.seeds or len(self.seeds) != len(set(self.seeds)):
            raise ValueError("Seeds must be a nonempty unique list")
        self.run_identity = {
            "model_sha256": _model_identity(self.student.path), "split_sha256": self.manifest["sha256"],
            "seeds": list(self.seeds), "temperature": self.temperature, "top_p": self.top_p,
            "max_tokens": self.max_tokens, "retention_max_tokens": self.ret_tokens,
            "retention_epsilon": self.epsilon,
        }
        self.validation_cost = len(self.splits.get("val", ())) * len(self.seeds)
        self.final_cost = self.validation_cost + len(self.splits["ret"]) * len(self.seeds)
        self.baseline = None
        self.baseline_reference = None

    def restore_base(self):
        with self.ledger.time("cow_patch_sync_s"):
            self.student.store.restore_candidate("base")
            self.student.sync()

    def rollout(self, split, ledger=True):
        return run_rollouts(self.student, self.splits[split], self.seeds,
                            self.ret_tokens if split == "ret" else self.max_tokens,
                            self.ledger if ledger else None, temperature=self.temperature,
                            top_p=self.top_p, retention=split == "ret")

    def diagnostic(self, problem, max_tokens=None, capture_layers=()):
        self.ledger.charge(1)
        with self.ledger.time("student_forward_s"):
            trace = self.student.generate(
                problem.question + MATH_INSTRUCTION, self.seeds[0],
                self.max_tokens if max_tokens is None else max_tokens,
                self.temperature, self.top_p, capture_hidden=True, capture_layers=capture_layers,
            )
        target = extract_answer(problem.answer)
        return trace, target is not None and extract_answer(trace.text) == target

    def baseline_from(self, path=None):
        if path is None:
            # Baseline inference is shared setup and is charged in its own run.
            account = self.ledger
            self.ledger = ResourceAccountant(self.final_cost)
            try:
                self.baseline = self.compute_baseline()
                self.baseline_reference = {"budget": {"max_fpe": self.ledger.max_fpe, "fpe_spent": self.ledger.spent},
                                           "resources": self.ledger.report()}
            finally:
                self.ledger = account
        else:
            artifact = json.loads(Path(path).read_text())
            if artifact.get("method") != "baseline" or artifact.get("identity") != self.run_identity:
                raise ValueError("Baseline configuration, checkpoint or split mismatch")
            self.baseline = artifact["baseline"]
            self.baseline_reference = {"run_id": artifact["run_id"], "budget": artifact["budget"]}
        return self.baseline

    def compute_baseline(self):
        val = self.rollout("val")
        ret = self.rollout("ret")
        return {"val": [asdict(item) for item in val], "ret": [asdict(item) for item in ret],
                "val_accuracy": sum(item.correct for item in val) / len(val)}

    def evaluate_val(self):
        return paired_metrics([Rollout(**entry) for entry in self.baseline["val"]], self.rollout("val"))

    def evaluate_retention(self):
        return retention_metrics([Rollout(**entry) for entry in self.baseline["ret"]], self.rollout("ret"), self.epsilon)

    def evaluate(self):
        if self.ledger.remaining < self.final_cost:
            raise ValueError(f"Candidate evaluation needs {self.final_cost} FPE")
        return {"val": self.evaluate_val(), "retention": self.evaluate_retention()}

    def keep(self, metrics):
        return metrics["val"]["delta"] > 0 and metrics["retention"]["passed_constraint"]

    def save_patch(self, stats):
        if not stats.tensors_touched:
            return None
        state_dir = self.output.parent / ".state"
        state_dir.mkdir(parents=True, exist_ok=True)
        path = state_dir / f"{self.run_id}.npz"
        store = self.student.store
        arrays = {}
        for name in stats.tensors_touched:
            view = {"BF16": store.get_tensor_u16_view, "F16": store.get_tensor_f16_view,
                    "F32": store.get_tensor_f32_view}[store.tensor_meta(name).dtype](name)
            arrays[name] = view.reshape(-1).view(np.uint8)
        with path.open("xb") as file:
            np.savez_compressed(file, **arrays)
        return str(path.relative_to(self.output.parent))

    def apply_patch(self, record_path, record):
        if self.run_identity != record.get("identity"):
            raise ValueError(f"Candidate metadata does not match this experiment: {record_path}")
        artifact = record.get("candidate_patch")
        if not artifact or not record.get("accepted"):
            raise ValueError(f"Candidate was never accepted: {record_path}")
        path = (Path(record_path).parent / artifact).resolve()
        directory = (Path(record_path).parent / ".state").resolve()
        if not path.is_relative_to(directory):
            raise ValueError("Patch artifact must be in the paired .state directory")
        store = self.student.store
        self.restore_base()
        allowed = set(store.tensor_names()) - {"model.embed_tokens.weight"}
        with np.load(path, allow_pickle=False) as arrays:
            if sorted(arrays.files) != record["patch"]["tensors_touched"] or not set(arrays.files) <= allowed:
                raise ValueError("Invalid candidate patch metadata")
            store.begin_tx("load-confirmatory-patch")
            try:
                for name in arrays.files:
                    data = arrays[name]
                    if data.dtype != np.uint8 or data.shape != (store.tensor_meta(name).nbytes,):
                        raise ValueError(f"Invalid candidate weight bytes for {name}")
                    store.write_tensor_bytes(name, data)
                stats = store.commit()
                if stats.sha256_after != record["patch"]["sha256_after"]:
                    raise ValueError("Candidate bytes fail the declared patch hash")
            except BaseException:
                if store.in_transaction():
                    store.rollback()
                self.restore_base()
                raise
        self.student.sync()

    def record(self, method, metrics, stats=None, accepted=False, ortho_error=None, **extra):
        store = self.student.store
        stats = stats if stats is not None else store.candidate_stats()
        return {
            "schema_version": "1.0", "run_id": self.run_id, "git_commit": git_revision(),
            "hardware": hardware(),
            "model": {"name": self.config["model"], "dtype": store.tensor_meta("lm_head.weight").dtype,
                      "lm_head_untied": True},
            "method": method, "config": self.config, "identity": self.run_identity,
            "budget": {"max_fpe": self.ledger.max_fpe, "fpe_spent": self.ledger.spent},
            "resources": self.ledger.report(), "patch": patch_record(stats, ortho_error),
            "candidate_patch": self.save_patch(stats) if accepted else None,
            "metrics": metrics, "accepted": accepted, "shared_baseline": self.baseline_reference, **extra,
        }


def baseline(config, output):
    exp = Experiment(config, output)
    rows = exp.compute_baseline()
    val = [Rollout(**entry) for entry in rows["val"]]
    ret = [Rollout(**entry) for entry in rows["ret"]]
    data = exp.record("baseline", {"val": paired_metrics(val, val), "retention": retention_metrics(ret, ret, exp.epsilon)},
                      baseline=rows)
    write_json(output, data)


def fwsp(config, output, variant, max_fpe=None):
    from .opt_fwsp import collect_phases, fit_isolated

    exp = Experiment(config, output, max_fpe)
    exp.baseline_from(config.get("baseline"))
    store = exp.student.store
    diagnostic_limit = config.get("diagnostic_rollouts", len(exp.splits["diag"]))
    if not 1 <= diagnostic_limit <= len(exp.splits["diag"]):
        raise ValueError("Diagnostic rollout limit falls outside the diagnostic split")
    if exp.ledger.remaining < exp.final_cost + diagnostic_limit:
        raise ValueError("Budget does not cover diagnostics plus evaluation")
    traces = [exp.diagnostic(item)[0] for item in exp.splits["diag"][:diagnostic_limit]]
    metrics, proposed, accepted = None, None, False
    orthogonality = None
    failure = None
    try:
        phases, gaps = collect_phases(traces, exp.student.close_token, exp.student.open_token)
        del traces
        with exp.ledger.time("linalg_solve_s"):
            direction, gain, orthogonality = fit_isolated(
                phases, gaps, variant, config.get("protected_rank"), config.get("protected_variance", 0.95),
                config.get("post_beta", 0.72), config.get("gain_multiplier", 1.05),
            )
        with exp.ledger.time("cow_patch_sync_s"):
            store.begin_tx(variant)
            store.row_add_scaled("lm_head.weight", exp.student.close_token, direction.tolist(), gain)
            exp.student.sync()
        metrics = exp.evaluate()
        accepted = exp.keep(metrics)
        if accepted:
            proposed = store.commit()
        else:
            proposed = store.pending_stats()
            exp.student.rollback()
    except (ValueError, ArithmeticError, TimeoutError) as exc:
        failure = str(exc)
    finally:
        if store.in_transaction():
            exp.student.rollback()
    result = exp.record(variant, metrics, proposed, accepted=accepted,
                        ortho_error=orthogonality, failure=failure)
    write_json(output, result)
    return result


def lora(config, output, max_fpe=None):
    from .opt_lora_budget import train

    exp = Experiment(config, output, max_fpe)
    exp.baseline_from(config.get("baseline"))
    store = exp.student.store
    stats, accepted = None, False
    try:
        losses = train(exp.student, exp.splits["diag"], exp.ledger, exp.final_cost,
                       seed=exp.seeds[0], **config.get("lora", {}))
        metrics = exp.evaluate()
        accepted = exp.keep(metrics)
        if accepted:
            stats = store.commit()
        else:
            stats = store.pending_stats()
            exp.student.rollback()
    finally:
        if store.in_transaction():
            exp.student.rollback()
    write_json(output, exp.record("localized_lora", metrics, stats, accepted=accepted, losses=losses))


def frontier(config, output, provider, model, max_fpe=None):
    from .opt_llm_wsp import search

    exp = Experiment(config, output, max_fpe)
    exp.baseline_from(config.get("baseline"))
    if exp.ledger.remaining < exp.final_cost:
        raise ValueError("Budget does not cover final evaluation")
    trajectory_path = Path(output).with_name(f"llm_wsp_{exp.run_id}.json")

    def persist(trajectory):
        write_json(trajectory_path, {"run_id": exp.run_id, "provider": provider, "model": model,
                                     "trajectory": trajectory})

    trajectory, submitted, cached_validation = search(
        exp, provider, model, on_turn=persist, **config.get("frontier", {}))
    stats = exp.student.store.candidate_stats()
    metrics = None
    failure = None
    if submitted and stats.num_changed_elements:
        required = exp.final_cost - (exp.validation_cost if cached_validation else 0)
        if exp.ledger.remaining < required:
            failure = "Selected candidate had insufficient FPE left for validation and retention"
        else:
            val = cached_validation if cached_validation is not None else exp.evaluate_val()
            metrics = {"val": val, "retention": exp.evaluate_retention()}
    accepted = bool(metrics and exp.keep(metrics))
    if not accepted:
        exp.restore_base()
    write_json(output, exp.record("llm_wsp", metrics, stats, accepted=accepted, submitted=submitted,
                                  frontier_trajectory=trajectory_path.name, code_calls=len(trajectory), failure=failure))


def confirm(config, paths, output):
    available = []
    for path in paths:
        data = json.loads(Path(path).read_text())
        for entry in data.get("runs", [data]):
            if entry.get("accepted") and entry.get("candidate_patch"):
                available.append((path, entry))
    if not available:
        raise ValueError("No validation-selected candidate patches to evaluate")
    exp = Experiment(config, output, confirmatory=True)
    for path, record in available:
        exp.apply_patch(path, record)
    exp.restore_base()
    lock_dir = Path(config["splits"]) / ".holdout"
    lock_dir.mkdir(exist_ok=True)
    identity = f"{exp.run_identity['model_sha256']}-{exp.manifest['sha256']}"
    lock = lock_dir / identity
    try:
        with lock.open("x") as stream:
            stream.write(exp.run_id + "\n")
    except FileExistsError as exc:
        raise ValueError("Confirmatory holdout was already opened for this model and split") from exc
    holdout_rows = len(exp.splits["holdout"]) * len(exp.seeds)
    exp.ledger = ResourceAccountant(holdout_rows * (1 + len(available)))
    original = exp.rollout("holdout")
    results = []
    for path, record in available:
        exp.apply_patch(path, record)
        metrics = paired_metrics(original, exp.rollout("holdout"))
        results.append({"run_id": record["run_id"], "method": record["method"], "holdout": metrics})
    write_json(output, exp.record("holdout", {"holdout": results}))
