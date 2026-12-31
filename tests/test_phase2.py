"""The metric code inside the phase 2 notebook, checked against cases done by hand."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phase2_colab import notebook_code  # noqa: E402

nb = notebook_code.load(notebook_code.METRICS)


class MetricsTest(unittest.TestCase):
    def test_macro_f1_weights_classes_equally(self):
        truth, predicted = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1])
        score, per_class = nb["macro_f1"](truth, predicted, n_classes=2)
        np.testing.assert_allclose(per_class, [0.8, 2 / 3])
        self.assertAlmostEqual(score, (0.8 + 2 / 3) / 2)

    def test_a_class_that_is_never_seen_scores_zero(self):
        score, _ = nb["macro_f1"](np.array([0, 0]), np.array([0, 0]), n_classes=2)
        self.assertEqual(score, 0.5)

    def test_calibration_error(self):
        # Four answers at 80 % confidence, two of them right: the gap is 0.3.
        probabilities = np.array([[0.8, 0.2]] * 4)
        error, bins = nb["expected_calibration_error"](probabilities, np.array([0, 0, 1, 1]))
        self.assertAlmostEqual(error, 0.3)
        self.assertEqual(sum(b["n"] for b in bins), 4)

    def test_temperature_recovers_a_known_overconfidence(self):
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(20_000, 6))
        labels = np.array([rng.choice(6, p=p) for p in nb["softmax_np"](logits)])
        self.assertAlmostEqual(nb["fit_temperature"](3 * logits, labels), 3.0, delta=0.15)

    def test_temperature_moves_calibration_but_not_the_answers(self):
        rng = np.random.default_rng(1)
        logits, labels = rng.normal(size=(500, 6)) * 5, rng.integers(0, 6, 500)
        plain = nb["evaluate_from_logits"](logits, labels)
        scaled = nb["evaluate_from_logits"](logits, labels, temperature=4.0)
        self.assertEqual(plain["macro_f1"], scaled["macro_f1"])
        self.assertLess(scaled["ece"], plain["ece"])


if __name__ == "__main__":
    unittest.main()
