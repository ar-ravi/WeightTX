import unittest

import numpy as np

from weighttx.opt_fwsp import protected_fishergate


class FisherGateTests(unittest.TestCase):
    def test_ill_conditioned_covariance_and_constraint(self):
        rng = np.random.default_rng(19)
        rotation, _ = np.linalg.qr(rng.normal(size=(32, 32)))
        matrix = (rotation * np.geomspace(1e-6, 100.0, 32)) @ rotation.T
        keep, _ = np.linalg.qr(rng.normal(size=(32, 7)))
        delta = rng.normal(size=32)
        vector = protected_fishergate(matrix, delta, keep)
        orthgate = delta - keep @ (keep.T @ delta)

        def ratio(direction):
            return (direction @ delta) ** 2 / (direction @ matrix @ direction)

        self.assertLess(np.max(np.abs(keep.T @ vector)), 1e-7)
        self.assertAlmostEqual(np.linalg.norm(vector), 1.0, places=12)
        self.assertGreater(ratio(vector), ratio(orthgate))
