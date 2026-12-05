import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from support import make_checkpoint, optional


class BF16BridgeTests(unittest.TestCase):
    def test_native_view_export_and_owner(self):
        native = optional("weighttx._weighttx")
        with TemporaryDirectory() as temp:
            original = Path(temp) / "model.safetensors"
            output = Path(temp) / "out.safetensors"
            bits = np.random.default_rng(2).integers(0, 65536, size=(127, 19), dtype=np.uint16)
            bits.flat[:6] = [0x8000, 0, 1, 0x8001, 0x7FC0, 0xFF80]
            make_checkpoint(original, {"weight": ("BF16", bits)})
            store = native.CowStore(original)
            view = store.get_tensor_u16_view("weight")
            self.assertEqual(view.dtype, np.uint16)
            self.assertFalse(view.flags.writeable)
            store.export_safetensors(output)
            self.assertTrue(np.array_equal(native.CowStore(output).get_tensor_u16_view("weight"), bits))
            del store
            gc.collect()
            self.assertTrue(np.array_equal(view, bits))

    def test_round_trip_all_bf16_patterns(self):
        from weighttx.bridge import store_array

        native = optional("weighttx._weighttx")
        mx = optional("mlx.core")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            bits = np.arange(65536, dtype=np.uint16).reshape(256, 256)
            np.random.default_rng(9).shuffle(bits, axis=0)
            make_checkpoint(path, {"weight": ("BF16", bits)})
            with mx.stream(mx.cpu):
                converted = store_array(native.CowStore(path), "weight")
                self.assertEqual(converted.dtype, mx.bfloat16)
                self.assertTrue(np.array_equal(np.array(converted.view(mx.uint16)), bits))
