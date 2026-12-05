"""Multi-turn frontier proposals with an isolated, budgeted patch API."""

from dataclasses import asdict, dataclass
import json
import os
import time
import uuid

import numpy as np

from .sandbox import execute


@dataclass
class Turn:
    hypothesis: str
    python_code: str
    decision: str

    @classmethod
    def parse(cls, text):
        data = json.loads(text)
        if set(data) != {"hypothesis", "python_code", "decision"}:
            raise ValueError("Expected hypothesis, python_code, and decision")
        if any(not isinstance(value, str) for value in data.values()):
            raise ValueError("Turn fields must all be strings")
        if data["decision"] not in {"keep", "rollback", "save_candidate", "submit", "withdraw"}:
            raise ValueError("Unknown WSP decision")
        return cls(**data)


def provider_call(provider, model, system, conversation):
    import httpx

    if provider == "anthropic":
        key = os.environ["ANTHROPIC_API_KEY"]
        endpoint = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        payload = {"model": model, "max_tokens": 2000, "system": system, "messages": conversation}
    elif provider == "openai":
        key = os.environ["OPENAI_API_KEY"]
        endpoint = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {key}"}
        payload = {"model": model, "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": system}, *conversation]}
    else:
        raise ValueError("Unsupported frontier provider")

    start = time.perf_counter()
    response = httpx.post(endpoint, headers=headers, json=payload, timeout=90)
    response.raise_for_status()
    data = response.json()
    content = ("".join(part["text"] for part in data["content"] if part["type"] == "text")
               if provider == "anthropic" else data["choices"][0]["message"]["content"])
    return content, data.get("usage", {}), time.perf_counter() - start


def search(experiment, provider, model, max_code_calls, final_layers=0, timeout=30,
           input_cost=None, output_cost=None, call_provider=provider_call, on_turn=None):
    student, ledger = experiment.student, experiment.ledger
    store = student.store
    close_id = student.close_token
    total_layers = len(student.model.model.layers)
    if not 0 <= final_layers <= total_layers or max_code_calls < 1:
        raise ValueError("Invalid frontier search limits")
    targets = {"lm_head.weight", *(f"model.layers.{i}.mlp.down_proj.weight"
                                   for i in range(total_layers - final_layers, total_layers))}
    candidates = set()
    current_validation = None
    valid_cache = {}
    trajectory = []

    def require_target(name):
        if name not in targets:
            raise ValueError("Tensor is outside the localized edit scope")

    def slice_tensor(name, rows, cols):
        require_target(name)
        meta = store.tensor_meta(name)
        if not (0 < len(rows) * len(cols) <= 4096):
            raise ValueError("Tensor slice exceeds limit")
        if any(not isinstance(x, int) or not 0 <= x < meta.shape[0] for x in rows):
            raise ValueError("Invalid row")
        if any(not isinstance(x, int) or not 0 <= x < meta.shape[1] for x in cols):
            raise ValueError("Invalid column")
        if meta.dtype == "BF16":
            bits = store.get_tensor_u16_view(name)[np.ix_(rows, cols)]
            values = (bits.astype(np.uint32) << 16).view(np.float32)
        else:
            reader = store.get_tensor_f16_view if meta.dtype == "F16" else store.get_tensor_f32_view
            values = reader(name)[np.ix_(rows, cols)]
        return values.tolist()

    def tensor_stats(name):
        require_target(name)
        meta = store.tensor_meta(name)
        sample = slice_tensor(name, list(range(min(4, meta.shape[0]))), list(range(min(64, meta.shape[1]))))
        array = np.array(sample, dtype=np.float64)
        return {"dtype": meta.dtype, "shape": meta.shape, "sample_mean": float(array.mean()),
                "sample_std": float(array.std())}

    def diag(indices, max_tokens, capture_layers=None):
        capture_layers = capture_layers or []
        if not 1 <= len(indices) <= 8 or len(capture_layers) > 2 or not 1 <= max_tokens <= experiment.max_tokens:
            raise ValueError("Diagnostic request exceeds per-call bounds")
        if any(not isinstance(i, int) or not 0 <= i < len(experiment.splits["diag"]) for i in indices):
            raise ValueError("Invalid diagnostic index")
        reserve = experiment.final_cost - (experiment.validation_cost if valid_cache else 0)
        if ledger.remaining - len(indices) < reserve:
            raise ValueError("Insufficient FPE after reserving final validation and retention")
        with ledger.time("cow_patch_sync_s"):
            student.sync()
        results = []
        for index in indices:
            generation, correct = experiment.diagnostic(experiment.splits["diag"][index], max_tokens, capture_layers)
            if generation.hidden:
                hidden = np.asarray(generation.hidden)
                tail = hidden[-max(1, len(hidden) // 4):].mean(axis=0).tolist()
            else:
                tail = []
            layers = {}
            for layer, rows in generation.layers.items():
                if rows:
                    layers[str(layer)] = {kind: np.mean([row[kind] for row in rows[-8:]], axis=0).tolist()
                                          for kind in ("residual", "mlp")}
            results.append({"text": generation.text[-6000:], "correct": correct, "tokens": len(generation.tokens),
                            "closed": generation.closed, "tail_mean": tail,
                            "tail_logit_gaps": generation.logit_gaps[-32:], "layers": layers})
        return results

    def begin():
        store.begin_tx(uuid.uuid4().hex)

    def commit():
        with ledger.time("cow_patch_sync_s"):
            student.sync()
            stats = store.commit()
        return {"sha256_after": stats.sha256_after, "changed": stats.num_changed_elements}

    def rollback():
        with ledger.time("cow_patch_sync_s"):
            student.rollback()

    def apply_row(name, row, vector, scale):
        require_target(name)
        if name == "lm_head.weight" and row != close_id:
            raise ValueError("Only the reasoning-closure row may be edited")
        store.row_add_scaled(name, row, vector, scale)

    def apply_rank1(name, u, v, alpha):
        require_target(name)
        if name == "lm_head.weight":
            raise ValueError("Use apply_row_add on the readout")
        store.rank1_update(name, u, v, alpha)

    def apply_submatrix(name, rows, cols, delta):
        require_target(name)
        if name == "lm_head.weight" and rows != [close_id]:
            raise ValueError("Only the reasoning-closure row may be edited")
        store.apply_submatrix_patch(name, rows, cols, delta)

    script_candidates = {}
    attempt = 0

    def save(name):
        if not isinstance(name, str) or not 0 < len(name) <= 64 or name in candidates or name in script_candidates or len(candidates) + len(script_candidates) >= 4:
            raise ValueError("Invalid, duplicate or excessive candidate name")
        internal_name = f"agent-{attempt}-{len(script_candidates)}"
        store.save_candidate(internal_name)
        script_candidates[name] = internal_name

    def restore(name):
        if name not in candidates and name not in script_candidates:
            raise ValueError("Unknown candidate")
        internal = script_candidates[name] if name in script_candidates else candidate_names[name]
        with ledger.time("cow_patch_sync_s"):
            store.restore_candidate(internal)
            student.sync()

    def evaluate(name=None):
        nonlocal current_validation
        if name is not None:
            restore(name)
        if store.in_transaction():
            raise ValueError("Commit the proposal before requesting validation")
        digest = store.candidate_stats().sha256_after
        if digest not in valid_cache:
            if ledger.remaining < experiment.final_cost:
                raise ValueError("Insufficient FPE after reserving final validation and retention")
            valid_cache[digest] = experiment.evaluate_val()
        current_validation = valid_cache[digest]
        return current_validation

    api = {"read_tensor_stats": tensor_stats, "read_tensor_slice": slice_tensor, "run_diag_generate": diag,
           "begin_tx": begin, "commit": commit, "rollback": rollback, "apply_row_add": apply_row,
           "apply_rank1": apply_rank1, "apply_submatrix_patch": apply_submatrix, "save_candidate": save,
           "restore_candidate": restore, "evaluate_val": evaluate}
    system = (
        "Propose forward-only Qwen3 checkpoint edits to improve math correctness. "
        f"Editable matrices: {sorted(targets)}. Only row {close_id} of lm_head.weight can change. "
        f"The diagnostic set has {len(experiment.splits['diag'])} examples. "
        f"Base validation accuracy is {experiment.baseline['val_accuracy']:.4f}. "
        "Return one JSON object with string keys hypothesis, python_code, decision. "
        "Decisions: keep, rollback, save_candidate, submit, withdraw. "
        "Python supports loops, arithmetic, lists, indexing, print, and simple math. Imports and gradients are disabled. "
        "RPCs: read_tensor_stats(name); read_tensor_slice(name,rows,cols); "
        "run_diag_generate(indices,max_tokens,capture_layers=[]); "
        "begin_tx(); apply_row_add(name,row,vector,scale); apply_rank1(name,u,v,alpha); "
        "apply_submatrix_patch(name,rows,cols,flat_delta); commit(); rollback(); "
        "save_candidate(name); restore_candidate(name); evaluate_val(name=None). "
        "Commit transactions inside each successful script."
    )
    messages = [{"role": "user", "content": f"Propose a first hypothesis and script. FPE available: {ledger.remaining}."}]
    candidate_names = {}
    submitted = False
    for attempt in range(max_code_calls):
        before = f"frontier-step-{attempt}"
        store.save_candidate(before)
        current_validation = None
        script_candidates.clear()
        with ledger.time("frontier_api_s"):
            content, usage, latency = call_provider(provider, model, system, messages)
        try:
            turn = Turn.parse(content)
        except (ValueError, TypeError) as exc:
            result = {"stdout": "", "stderr": str(exc), "succeeded": False}
            turn_data = None
        else:
            with ledger.time("sandbox_exec_s"):
                result = asdict(execute(turn.python_code, api, timeout=timeout))
            turn_data = asdict(turn)
            if store.in_transaction():
                rollback()
                result["succeeded"] = False
                result["stderr"] += "\nUncommitted edits rolled back."
            if not result["succeeded"] or turn.decision in {"rollback", "withdraw"}:
                with ledger.time("cow_patch_sync_s"):
                    store.restore_candidate(before)
                    student.sync()
            else:
                snapshots = dict(script_candidates)
                new_names = snapshots.keys() - candidates
                if turn.decision == "save_candidate" and len(candidates) + len(new_names) < 4:
                    key = f"turn-{attempt}"
                    internal = f"agent-kept-{attempt}"
                    store.save_candidate(internal)
                    snapshots[key] = internal
                candidates.update(snapshots)
                candidate_names.update(snapshots)
                submitted = turn.decision == "submit"
        store.drop_candidate(before)
        for name, internal in script_candidates.items():
            if candidate_names.get(name) != internal:
                store.drop_candidate(internal)
        prompt_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
        generated_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
        token_cost = (prompt_tokens * input_cost + generated_tokens * output_cost) / 1e6 if (
            input_cost is not None and output_cost is not None
        ) else None
        trajectory.append({"system": system, "prompt": list(messages), "raw_response": content,
                           "turn": turn_data, "result": result, "fpe_spent": ledger.spent,
                           "fpe_remaining": ledger.remaining, "val_metrics": current_validation,
                           "sha256_after": store.candidate_stats().sha256_after, "api_latency_s": latency,
                           "usage": usage, "estimated_token_cost_usd": token_cost})
        if on_turn:
            on_turn(trajectory)
        if submitted or (turn_data and turn_data["decision"] == "withdraw"):
            break
        messages.extend([{"role": "assistant", "content": content},
                         {"role": "user", "content": json.dumps({**result, "fpe_remaining": ledger.remaining,
                                                                  "val_metrics": current_validation})}])
    validation = valid_cache.get(store.candidate_stats().sha256_after)
    return trajectory, submitted, validation
