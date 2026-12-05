from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from support import make_checkpoint, optional


class UntyingTests(unittest.TestCase):
    def test_readout_independent_from_embedding(self):
        from weighttx.bridge import sync_dirty_weights, untie_readout

        native = optional("weighttx._weighttx")
        mx = optional("mlx.core")
        nn = optional("mlx.nn")

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.args = SimpleNamespace(tie_word_embeddings=True)

        with TemporaryDirectory() as temp, mx.stream(mx.cpu):
            path = Path(temp) / "model.safetensors"
            bits = np.full((4, 3), 0x3F80, dtype=np.uint16)
            make_checkpoint(path, {"model.embed_tokens.weight": ("BF16", bits)})
            store = native.CowStore(path)
            model = TinyModel()
            untie_readout(store, model, {"tie_word_embeddings": True})
            self.assertFalse(model.args.tie_word_embeddings)
            h = mx.array([[2, 3, -1]], dtype=mx.bfloat16)
            before = np.array(model.lm_head(h).astype(mx.float32))
            store.begin_tx("row")
            store.row_add_scaled("lm_head.weight", 2, [1.0, -1.0, 2.0], 0.5)
            sync_dirty_weights(store, model)
            actual = np.array(model.lm_head(h).astype(mx.float32)) - before
            np.testing.assert_array_equal(actual, [[0, 0, -1.5, 0]])
            self.assertTrue(np.array_equal(store.get_tensor_u16_view("model.embed_tokens.weight"), bits))
            sync_dirty_weights(store, model, store.rollback())
            np.testing.assert_array_equal(np.array(model.lm_head(h).astype(mx.float32)), before)
