import unittest

from support import optional
from weighttx.accounting import ResourceAccountant
from weighttx.opt_lora_budget import adapter_step, make_adapter


class LoraTests(unittest.TestCase):
    def test_first_step_changes_bf16_weight_and_charges_three_fpe(self):
        mx = optional("mlx.core")
        nn = optional("mlx.nn")
        optim = optional("mlx.optimizers")
        with mx.stream(mx.cpu):
            mx.random.seed(12)
            linear = nn.Linear(6, 4, bias=False)
            linear.weight = mx.full((4, 6), 0.5, dtype=mx.bfloat16)
            model = make_adapter(linear, 2, 4)
            inputs = mx.full((2, 6), 1.0, dtype=mx.bfloat16)

            def loss(adapter, batch):
                value = adapter(batch[0]).astype(mx.float32)
                return ((value - 1) ** 2).mean()

            diff = nn.value_and_grad(model, loss)
            opt = optim.Adam(learning_rate=0.1)
            ledger = ResourceAccountant(3)
            adapter_step(model, opt, diff, [inputs], ledger, check_first=True)
            self.assertEqual(ledger.spent, 3)
            self.assertEqual(model.fused().dtype, mx.bfloat16)
            self.assertTrue(mx.any(model.fused() != linear.weight).item())
