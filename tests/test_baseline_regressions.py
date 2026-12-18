"""Dependency-light regression checks for baseline control flow.

Execute the actual function bodies with small NumPy test doubles so these
checks also run in the preprocessing environment without PyTorch/PyG.
They do not replace integration tests with the full training environment.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, namespace, class_name=None):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    scope = tree.body
    if class_name:
        scope = next(n for n in scope if isinstance(n, ast.ClassDef)
                     and n.name == class_name).body
    node = next(n for n in scope if isinstance(n, ast.FunctionDef)
                and n.name == name)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(ROOT / path), "exec"), namespace)
    return namespace[name]


class ConditionalModel:
    def __init__(self):
        self.labels = []

    def __call__(self, *args):
        labels = args[-1]
        self.labels.append(labels.copy())
        position = np.full((2, 3), 1 + labels.sum())
        return {"pred_ligand_pos": position,
                "pred_ligand_node": np.ones((2, 4)),
                "pred_ligand_halfedge": np.ones((1, 5))}

    def _predict_eps_from_x0(self, xt, t, pred_x0, batch):
        return xt - pred_x0

    def _predict_x0_from_eps(self, xt, t, eps, batch):
        return xt - eps


class BaselineRegressions(unittest.TestCase):
    def test_guidance_uses_zero_labels_and_changes_positions(self):
        function = load_function(
            "models/model.py", "classifier_free",
            {"torch": SimpleNamespace(zeros_like=np.zeros_like)}, "DiffGui")
        labels = np.array([[1, 2, 3, 4, 5]], dtype=np.float32)
        original = labels.copy()
        for strength in (0.0, 1.0, 3.0):
            with self.subTest(strength=strength):
                model = ConditionalModel()
                positions, _, _ = function(
                    model, None, None, None, None, np.zeros((2, 3)),
                    np.zeros(2, dtype=int), None, None, None,
                    strength, np.array([1]), labels)
                np.testing.assert_array_equal(model.labels[0], original)
                np.testing.assert_array_equal(model.labels[1], np.zeros_like(labels))
                self.assertEqual(model.labels[1].dtype, labels.dtype)
                np.testing.assert_array_equal(labels, original)
                # Conditional reconstruction is 16; unconditional is 1.
                np.testing.assert_allclose(positions, 16 + 15 * strength)

    def test_training_restores_mode_before_optimizer_work(self):
        class StopIterationTest(Exception):
            pass

        for script in ("scripts/train.py", "scripts/train_bond.py"):
            with self.subTest(script=script):
                model = SimpleNamespace(training=False)
                model.train = lambda: setattr(model, "training", True)

                def zero_grad(**kwargs):
                    self.assertTrue(model.training)
                    raise StopIterationTest()

                function = load_function(script, "train", {})
                with self.assertRaises(StopIterationTest):
                    function(None, None, model, None,
                             SimpleNamespace(zero_grad=zero_grad),
                             None, None, None, 1)


if __name__ == "__main__":
    unittest.main()
