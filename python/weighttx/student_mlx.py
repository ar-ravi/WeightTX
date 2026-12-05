"""Qwen3 with deterministic decoding and explicit activation capture."""

from dataclasses import dataclass, field
from pathlib import Path
import json

from .bridge import store_array, sync_dirty_weights, untie_readout


@dataclass
class Generation:
    text: str
    tokens: list[int]
    closed: bool
    hit_max_tokens: bool
    loop: bool
    hidden: list = field(default_factory=list)
    logit_gaps: list[float] = field(default_factory=list)
    layers: dict = field(default_factory=dict)


def repeated_span(tokens, width=16, repeats=3):
    if len(tokens) < width * repeats:
        return False
    return tokens[-width * repeats:] == tokens[-width:] * repeats


def resolve_checkpoint(model, revision=None):
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, revision=revision, allow_patterns=[
        "config.json", "model*.safetensors", "model*.safetensors.index.json",
        "tokenizer*", "vocab.json", "merges.txt", "generation_config.json", "chat_template*",
    ]))


class StudentMLX:
    def __init__(self, model, wal_path="", revision=None):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models.qwen3 import Model, ModelArgs
        from mlx_lm.utils import load_tokenizer
        from ._weighttx import CowStore

        self.path = resolve_checkpoint(model, revision)
        self.config = json.loads((self.path / "config.json").read_text())
        if self.config.get("model_type") != "qwen3" or self.config.get("quantization"):
            raise ValueError("Use an unquantized Qwen3 checkpoint")
        self.store = CowStore(self.path, wal_path)
        self.model = Model(ModelArgs.from_dict(self.config))
        untie_readout(self.store, self.model, self.config)
        names = {name for name, _ in tree_flatten(self.model.parameters())}
        missing = names - set(self.store.tensor_names())
        if missing:
            raise ValueError(f"Checkpoint is missing model weights: {sorted(missing)}")
        self.model.load_weights([(name, store_array(self.store, name)) for name in sorted(names)])
        mx.eval(self.model.parameters())
        self.store.clear_dirty()
        self.model.eval()
        self.model.freeze()
        self.tokenizer = load_tokenizer(self.path, eos_token_ids=self.config.get("eos_token_id"))
        if hasattr(self.tokenizer, "reset"):
            self.tokenizer.reset()
        close = self.tokenizer.encode("</think>", add_special_tokens=False)
        opening = self.tokenizer.encode("<think>", add_special_tokens=False)
        if len(close) != 1 or len(opening) != 1:
            raise ValueError("Qwen3 reasoning markers must each encode to one token")
        self.close_token, self.open_token = close[0], opening[0]

    def sync(self, extra=()):
        return sync_dirty_weights(self.store, self.model, extra)

    def rollback(self):
        self.sync(self.store.rollback())

    def prompt_ids(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=True, return_dict=False,
        )

    def forward(self, ids, cache, capture_layers=()):
        if not capture_layers:
            return self.model.model(ids, cache=cache), {}

        from mlx_lm.models.base import create_attention_mask
        transformer = self.model.model
        h = transformer.embed_tokens(ids)
        mask = create_attention_mask(h, cache[0])
        captures = {}
        for index, (layer, layer_cache) in enumerate(zip(transformer.layers, cache, strict=True)):
            if index not in capture_layers:
                h = layer(h, mask, layer_cache)
                continue
            attention = layer.self_attn(layer.input_layernorm(h), mask, layer_cache)
            residual = h + attention
            mlp = layer.mlp(layer.post_attention_layernorm(residual))
            h = residual + mlp
            captures[index] = (h[:, -1, :], mlp[:, -1, :])
        return transformer.norm(h), captures

    def generate(self, prompt, seed, max_tokens, temperature=0.0, top_p=0.95,
                 capture_hidden=False, capture_layers=()):
        import mlx.core as mx
        import numpy as np
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if any(not isinstance(i, int) or not 0 <= i < len(self.model.model.layers) for i in capture_layers):
            raise ValueError("Invalid activation layer")
        mx.random.seed(seed)
        tokens, states, gaps = [], [], []
        captures = {layer: [] for layer in capture_layers}
        sampler = make_sampler(temp=temperature, top_p=top_p)
        cache = make_prompt_cache(self.model)
        input_ids = mx.array([self.prompt_ids(prompt)])
        eos = set(self.tokenizer.eos_token_ids)
        ended = loop = False
        for _ in range(max_tokens):
            h, layer_states = self.forward(input_ids, cache, capture_layers)
            h = h[:, -1, :]
            logits = self.model.lm_head(h)
            token = sampler(logits).item()
            if token in eos:
                ended = True
                break
            tokens.append(token)
            if capture_hidden:
                states.append(np.array(h[0].astype(mx.float32)))
                scores = logits[0].astype(mx.float32)
                main = mx.max(mx.concatenate((scores[:self.close_token], scores[self.close_token + 1:])))
                gaps.append((main - scores[self.close_token]).item())
            for index, (residual, mlp) in layer_states.items():
                captures[index].append({
                    "residual": np.array(residual[0].astype(mx.float32)),
                    "mlp": np.array(mlp[0].astype(mx.float32)),
                })
            loop = repeated_span(tokens)
            if loop:
                break
            input_ids = mx.array([[token]])
        return Generation(self.tokenizer.decode(tokens), tokens, self.close_token in tokens,
                          not ended and len(tokens) == max_tokens, loop, states, gaps, captures)
