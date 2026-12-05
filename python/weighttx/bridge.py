"""Bit-preserving checkpoint I/O and incremental MLX updates."""

import time


def store_array(store, name):
    import mlx.core as mx

    dtype = store.tensor_meta(name).dtype
    if dtype == "BF16":
        return mx.array(store.get_tensor_u16_view(name)).view(mx.bfloat16)
    if dtype == "F16":
        return mx.array(store.get_tensor_f16_view(name))
    if dtype == "F32":
        return mx.array(store.get_tensor_f32_view(name))
    raise TypeError(f"Unsupported model weight dtype {dtype} for {name}")


def sync_dirty_weights(store, model, extra=()):
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    start = time.perf_counter()
    names = sorted(set(store.dirty_tensors()).union(extra))
    if names:
        updates = [(name, store_array(store, name)) for name in names]
        model.update(tree_unflatten(updates))
        mx.eval(*(array for _, array in updates))
        store.clear_dirty()
    return 1000 * (time.perf_counter() - start)


def untie_readout(store, model, config):
    import mlx.nn as nn

    name = "lm_head.weight"
    if config.get("tie_word_embeddings") or name not in store.tensor_names():
        store.clone_tensor("model.embed_tokens.weight", name, replace=True)
    if config.get("tie_word_embeddings") or not hasattr(model, "lm_head"):
        vocab_size, hidden_size = store.tensor_meta(name).shape
        model.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        model.lm_head.weight = store_array(store, name)
    model.args.tie_word_embeddings = False
