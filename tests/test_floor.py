import math
import unittest

import numpy as np

from lm_training_audit import floor


class TruncatedNormal(unittest.TestCase):
    def test_untruncated(self):
        self.assertEqual(floor.truncated_moments(None), (1.0, 0.0))

    def test_three_sigma(self):
        # Numerical integration of the density truncated at +-3.
        x = np.linspace(-3, 3, 600001)
        p = np.exp(-(x**2) / 2)
        p /= np.trapezoid(p, x)
        m2, m4 = np.trapezoid(x**2 * p, x), np.trapezoid(x**4 * p, x)
        std, kurt = floor.truncated_moments(3)
        self.assertAlmostEqual(std, math.sqrt(m2), places=9)
        self.assertAlmostEqual(kurt, m4 / m2**2 - 3, places=8)

    def test_initial_norm(self):
        self.assertAlmostEqual(floor.initial_norm(0.02, 1024), 0.64)


class Screen(unittest.TestCase):
    rng = np.random.default_rng(0)

    def test_gaussian_rows_are_readable(self):
        g = floor.screen("g", 0.3 * self.rng.normal(0, 0.02, (64, 2048)))
        self.assertEqual(g.verdict, "readable")
        self.assertAlmostEqual(g.spread_over_chi, 1, delta=0.4)
        self.assertAlmostEqual(g.excess_kurtosis, 0, delta=4 * g.kurtosis_stderr)

    def test_equal_norms_are_overwritten(self):
        w = self.rng.normal(0, 1, (32, 1024))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        self.assertEqual(floor.screen("g", w).verdict, "overwritten")

    def test_zero_rows_are_overwritten(self):
        self.assertEqual(floor.screen("g", np.zeros((16, 1024))).verdict, "overwritten")

    def test_spread_norms_are_trained(self):
        w = self.rng.normal(0, 1, (64, 1024)) * self.rng.lognormal(0, 0.5, (64, 1))
        self.assertEqual(floor.screen("g", w).verdict, "trained")

    def test_too_few_rows(self):
        self.assertEqual(floor.screen("g", self.rng.normal(0, 1, (7, 1024))).verdict, "too few rows")


class Read(unittest.TestCase):
    rng = np.random.default_rng(1)

    def test_from_init(self):
        w = self.rng.normal(0, 0.02, (256, 4096)) * math.exp(-2.5)
        r = floor.read_from_init(w, floor.initial_norm(0.02, 4096))
        self.assertAlmostEqual(r.rho_hat, 2.5, delta=4 * r.stderr)
        self.assertEqual(floor.compare(r, 2.5)["verdict"], "match")

    def test_from_reference(self):
        w0 = self.rng.normal(0, 0.02, (64, 1024))
        r = floor.read_from_reference(w0 * math.exp(-0.7), w0)
        self.assertAlmostEqual(r.rho_hat, 0.7, places=12)

    def test_departure_gives_sigma_factor(self):
        w = self.rng.normal(0, 0.02, (256, 4096)) * math.exp(-1.0)
        r = floor.read_from_init(w, floor.initial_norm(0.02, 4096))
        c = floor.compare(r, 1.5)
        self.assertEqual(c["verdict"], "departs")
        self.assertAlmostEqual(c["sigma_factor"], math.exp(0.5), delta=0.01)

    def test_aligned(self):
        w0 = self.rng.normal(0, 1, (10, 512))
        w = w0.copy()
        w[3] = self.rng.normal(0, 1, 512)
        self.assertEqual(floor.aligned(0.5 * w, w0, 1e-6).tolist(), [i != 3 for i in range(10)])


class Relate(unittest.TestCase):
    rng = np.random.default_rng(2)

    def test_same_draw(self):
        w0 = self.rng.normal(0, 0.02, (32, 2048))
        r = floor.relate(w0 * math.exp(-0.3), w0 * math.exp(-0.5))
        self.assertEqual(r["draw"], "same")
        self.assertAlmostEqual(r["decay_a_to_b"], 0.2, places=10)
        self.assertEqual(r["descent"], "b can descend from a, not the reverse")

    def test_independent_draws(self):
        r = floor.relate(self.rng.normal(0, 1, (32, 2048)), self.rng.normal(0, 1, (32, 2048)))
        self.assertEqual(r["draw"], "independent")
        self.assertNotIn("descent", r)


if __name__ == "__main__":
    unittest.main()
