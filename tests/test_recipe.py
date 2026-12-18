import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lm_training_audit import recipe


def load(text: str, files: dict[str, str] | None = None) -> recipe.Recipe:
    d = Path(tempfile.mkdtemp())
    for name, content in (files or {}).items():
        (d / name).write_text(content)
    (d / "r.toml").write_text(text)
    return recipe.load(d / "r.toml")


class Schedules(unittest.TestCase):
    def test_constant(self):
        r = load("weight_decay = 0.1\n[[phase]]\nsteps = 1000\nstart = 1e-3\n").rho()
        self.assertEqual(r["steps"], 1000)
        self.assertAlmostEqual(r["rho"], 0.1)
        self.assertAlmostEqual(r["rho_exact"], -1000 * math.log1p(-1e-4))

    def test_cosine_to_zero(self):
        # sum_{i<n} (1 + cos(pi i / n)) / 2 = (n + 1) / 2
        r = load('weight_decay = 1\n[[phase]]\nshape = "cosine"\nsteps = 500\nstart = 1e-3\nend = 0\n').rho()
        self.assertAlmostEqual(r["sum_lr"], 1e-3 * 501 / 2)

    def test_warmup_then_linear_decay(self):
        text = (
            "weight_decay = 0.1\n"
            '[[phase]]\nshape = "linear"\nsteps = 100\nstart = 0\nend = 1e-3\n'
            '[[phase]]\nshape = "linear"\nsteps = 900\nstart = 1e-3\nend = 0\n'
        )
        r = load(text).rho()
        self.assertEqual(r["steps"], 1000)
        self.assertAlmostEqual(r["sum_lr"], 1e-3 * (99 / 2 + 901 / 2))

    def test_sqrt_cooldown(self):
        p = recipe.Phase("sqrt", 4, 1.0, 0.0)
        np.testing.assert_allclose(p.rates(), 1 - np.sqrt([0, 0.25, 0.5, 0.75]))

    def test_cut_cosine_then_cooldown(self):
        text = (
            "weight_decay = 1\n"
            '[[phase]]\nshape = "cosine"\nsteps = 50\nlength = 100\nstart = 1\nend = 0\n'
            '[[phase]]\nshape = "linear"\nsteps = 10\nend = 0\n'
        )
        r = load(text)
        np.testing.assert_allclose(r.rates()[:50], (1 + np.cos(np.pi * np.arange(50) / 100)) / 2)
        self.assertAlmostEqual(r.phases[1].start, 0.5)
        self.assertAlmostEqual(r.rates()[50], 0.5)

    def test_tokens(self):
        text = "weight_decay = 0.1\nbatch_tokens = 4096\n[[phase]]\ntokens = 4096000\nstart = 1e-3\n"
        self.assertEqual(load(text).rho()["steps"], 1000)
        text = "weight_decay = 0.1\n[[phase]]\ntokens = 4096000\nbatch_tokens = 8192\nstart = 1e-3\n"
        self.assertEqual(load(text).rho()["steps"], 500)

    def test_lr_file(self):
        r = load('weight_decay = 0.5\nlr_file = "lr.txt"\n', {"lr.txt": "0.001\n0.002\n0.003\n"}).rho()
        self.assertEqual(r["steps"], 3)
        self.assertAlmostEqual(r["rho"], 0.003)

    def test_errors(self):
        with self.assertRaises(ValueError):
            load("weight_decay = 0.1\n")
        with self.assertRaises(ValueError):
            load("weight_decay = 0.1\n[[phase]]\ntokens = 10\nstart = 1e-3\n")
        with self.assertRaises(ValueError):
            load('weight_decay = 0.1\n[[phase]]\nshape = "step"\nsteps = 10\nstart = 1e-3\n').rho()


class Init(unittest.TestCase):
    def test_sigma_forms(self):
        r = load(
            'weight_decay = 0.1\n[init]\nsigma = "1/sqrt(width)"\ntruncation = 3\n[[phase]]\nsteps = 1\nstart = 1e-3\n'
        )
        self.assertAlmostEqual(r.init_sigma(4096), 1 / 64)
        self.assertEqual(r.truncation, 3)
        r = load("weight_decay = 0.1\n[init]\nsigma = 0.006\n[[phase]]\nsteps = 1\nstart = 1e-3\n")
        self.assertEqual(r.init_sigma(4096), 0.006)


if __name__ == "__main__":
    unittest.main()
