import unittest

from weighttx.sandbox import execute


class SandboxTests(unittest.TestCase):
    def test_forbidden_operations(self):
        for source in ["import mlx.optimizers", "mx.grad(x)", "__import__('subprocess')",
                       "print.__globals__", "open('/tmp/test')", "eval('1')"]:
            with self.subTest(source=source):
                self.assertFalse(execute(source, {}).succeeded)

    def test_rpc_and_watchdog(self):
        result = execute("print(read(2) + 1)", {"read": lambda x: x * 2})
        self.assertTrue(result.succeeded, result.stderr)
        self.assertEqual(result.stdout, "5\n")
        killed = execute("while True:\n    pass", {}, timeout=0.4)
        self.assertFalse(killed.succeeded)
        self.assertIn("timed out", killed.stderr)

    def test_memory_limit(self):
        result = execute("x = 'a' * 200_000_000\nprint(len(x))", {}, timeout=1.5, memory_bytes=64 * 1024 * 1024)
        self.assertFalse(result.succeeded, result.stdout)
