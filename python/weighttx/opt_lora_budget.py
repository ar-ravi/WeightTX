"""Train localized adapters and fuse once into the transactional store."""

from contextlib import contextmanager
import math

from .bridge import store_array


def make_adapter(linear, rank=8, alpha=16):
    import mlx.core as mx
    import mlx.nn as nn

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = linear
            output, width = linear.weight.shape
            if rank < 1 or alpha <= 0:
                raise ValueError("Invalid LoRA rank or alpha")
            self.a = mx.random.uniform(-1 / math.sqrt(width), 1 / math.sqrt(width), (rank, width))
            self.b = mx.zeros((output, rank), dtype=mx.float32)
            self.scale = alpha / rank
            self.base.freeze()

        def __call__(self, x):
            delta = ((x.astype(mx.float32) @ self.a.T) @ self.b.T) * self.scale
            return self.base(x) + delta.astype(x.dtype)

        def fused(self):
            weight = self.base.weight
            return (weight.astype(mx.float32) + self.scale * (self.b @ self.a)).astype(weight.dtype)

    return Adapter()


def adapter_step(model, optimizer, loss_and_grad, batch, accountant, *, check_first=False):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    accountant.charge(len(batch), backward=True)
    if check_first:
        before = {name: value for name, value in tree_flatten(model.trainable_parameters())}
    with accountant.time("lora_backward_s"):
        loss, grads = loss_and_grad(model, batch)
        if check_first:
            grad_norm = sum(float(mx.sum(mx.square(value.astype(mx.float32))).item())
                            for _, value in tree_flatten(grads))
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise ArithmeticError("First LoRA gradient is zero or non-finite")
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state, loss)
        if check_first:
            changed = any(mx.any(value != before[name]).item()
                          for name, value in tree_flatten(model.trainable_parameters()))
            if not changed:
                raise ArithmeticError("First LoRA step left adapter weights unchanged")
    return float(loss.item())


@contextmanager
def _installed(student, final_layers, rank, alpha):
    model = student.model
    targets = [("lm_head.weight", model, "lm_head", model.lm_head)]
    layers = model.model.layers
    if not 0 <= final_layers <= len(layers):
        raise ValueError("Invalid number of localized MLP layers")
    for i in range(len(layers) - final_layers, len(layers)):
        mlp = layers[i].mlp
        targets.append((f"model.layers.{i}.mlp.down_proj.weight", mlp, "down_proj", mlp.down_proj))
    try:
        adapters = {}
        for name, owner, slot, original in targets:
            adapter = make_adapter(original, rank, alpha)
            setattr(owner, slot, adapter)
            adapters[name] = adapter
        yield adapters
    finally:
        for _, owner, slot, original in targets:
            setattr(owner, slot, original)


def train(student, problems, accountant, reserve_fpe, *, seed=42, rank=8, alpha=16,
          final_layers=0, lr=1e-3, batch_size=1, max_steps=64, max_target_tokens=384,
          max_train_tokens=1024):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np

    from .eval_paired import MATH_INSTRUCTION
    if not problems or batch_size < 1 or max_steps < 1:
        raise ValueError("Invalid LoRA training configuration")
    mx.random.seed(seed)
    losses = []
    mx.eval(student.model.parameters())

    def loss_fn(model, batch):
        losses = []
        for problem in batch:
            prompt = student.prompt_ids(problem.question + MATH_INSTRUCTION)
            target = student.tokenizer.encode(problem.answer, add_special_tokens=False)
            target = target[:max_target_tokens]
            total = len(prompt) + len(target)
            if not prompt or not target or total > max_train_tokens:
                raise ValueError(f"LoRA example exceeds the configured context: {problem.id}")
            seq = mx.array([prompt + target[:-1]])
            states = model.model(seq)[:, len(prompt) - 1:, :]
            logits = model.lm_head(states)[0].astype(mx.float32)
            losses.append(nn.losses.cross_entropy(logits, mx.array(target), reduction="mean"))
        return mx.stack(losses).mean()

    with _installed(student, final_layers, rank, alpha) as adapters:
        loss_and_grad = nn.value_and_grad(student.model, loss_fn)
        optimizer = optim.Adam(learning_rate=float(lr))
        for step in range(max_steps):
            if accountant.remaining - reserve_fpe < 3 * batch_size:
                break
            batch = [problems[(step * batch_size + i) % len(problems)] for i in range(batch_size)]
            optimizer.learning_rate = float(lr)
            losses.append(adapter_step(student.model, optimizer, loss_and_grad, batch, accountant, check_first=step == 0))
            if step == 0:
                updated = any(mx.any(adapter.fused() != adapter.base.weight).item() for adapter in adapters.values())
                if not updated:
                    raise ArithmeticError("First LoRA step left all fused checkpoint weights unchanged")
        if not losses:
            raise ValueError("Budget does not cover one LoRA step and candidate evaluation")
        with accountant.time("cow_patch_sync_s"):
            store = student.store
            store.begin_tx("lora-fuse")
            try:
                for name, adapter in adapters.items():
                    fused = adapter.fused()
                    if store.tensor_meta(name).dtype == "BF16":
                        fused = fused.view(mx.uint16)
                    raw = np.array(fused).tobytes()
                    store.write_tensor_bytes(name, raw)
            except BaseException:
                store.rollback()
                raise

    with accountant.time("cow_patch_sync_s"):
        student.sync()
    return losses
