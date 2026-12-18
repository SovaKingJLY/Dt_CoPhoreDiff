"""Dependency-light checks for fixed gamma conditioning."""
import ast
from pathlib import Path
import unittest
import numpy as np
import yaml

from models.time_schedule import gamma_clock

ROOT = Path(__file__).resolve().parents[1]


class ScheduleTests(unittest.TestCase):
    def test_sync_and_endpoints(self):
        np.testing.assert_array_equal(gamma_clock(1000, 1), np.arange(1000))
        for g in [0.5, 1.25, 1.5, 2, 3]:
            clock = gamma_clock(1000, g)
            self.assertEqual((clock[0], clock[-1]), (0, 999))
            self.assertTrue(np.all(np.diff(clock) > 0))

    def test_no_rounding(self):
        clock = gamma_clock(1000, 1.5)
        self.assertAlmostEqual(clock[500], 999 * (500/999)**1.5)
        self.assertTrue(0 < clock[1] < 1)

    def test_invalid(self):
        for g in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                gamma_clock(1000, g)
        with self.assertRaises(ValueError):
            gamma_clock(1, 1.5)

    def test_only_time_mode_differs(self):
        def load(name):
            return yaml.safe_load((ROOT / "configs/train" / name).read_text(encoding="utf8"))
        cfg = load("phore_dt_gamma.yml")
        self.assertEqual(cfg["model"]["phore"].pop("time_mode"), "fixed_gamma")
        self.assertEqual(cfg, load("phore.yml"))

    def test_clock_matches_actual_noise_schedule(self):
        # Execute only the NumPy functions, without importing the torch backend.
        path = ROOT / "models/diffusion.py"
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ("advance_schedule", "sigmoid")]
        ns = {"np": np}
        exec(compile(tree, str(path), "exec"), ns)
        for g in [1., 1.25, 1.5, 2., 3.]:
            betas = ns["advance_schedule"](1000, .9999, .0001, 3, gamma=g)
            s = ns["sigmoid"]
            x = gamma_clock(1000, g) / 999
            expected = .0001 + .9998 * (s(3 - 6*x) - s(-3)) / (s(3) - s(-3))
            np.testing.assert_allclose(np.cumprod(1-betas), expected, atol=1e-12, rtol=0)
