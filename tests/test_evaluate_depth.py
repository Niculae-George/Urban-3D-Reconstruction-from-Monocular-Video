import unittest

import numpy as np

from scripts.evaluate_depth import evaluate_depth


class EvaluateDepthTests(unittest.TestCase):
    def test_metrics_use_nonzero_uint16_reference_mask_and_tum_scale(self):
        predicted = np.array([[1.0, 99.0], [3.0, 4.0]])
        reference = np.array([[5000, 0], [10000, 20000]], dtype=np.uint16)
        abs_rel, rmse, count = evaluate_depth(predicted, reference)
        self.assertEqual(count, 3)
        self.assertAlmostEqual(abs_rel, (0.0 + 0.5 + 0.0) / 3)
        self.assertAlmostEqual(rmse, np.sqrt((0.0 + 1.0 + 0.0) / 3))

    def test_rejects_shape_type_and_empty_reference(self):
        ref = np.ones((1, 2), dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "same shape"):
            evaluate_depth(np.ones((2, 1)), ref)
        with self.assertRaisesRegex(ValueError, "uint16"):
            evaluate_depth(np.ones((1, 2)), ref.astype(np.uint8))
        with self.assertRaisesRegex(ValueError, "no valid pixels"):
            evaluate_depth(np.ones((1, 2)), np.zeros((1, 2), dtype=np.uint16))

    def test_predictions_must_be_floating_finite_and_positive_on_valid_pixels(self):
        ref = np.array([[5000, 0]], dtype=np.uint16)
        for prediction in (np.array([[1, 1]]), np.array([[np.nan, 1]]), np.array([[0.0, 1]]), np.array([[-1.0, 1]])):
            with self.subTest(prediction=prediction):
                with self.assertRaises(ValueError):
                    evaluate_depth(prediction, ref)

    def test_invalid_predictions_outside_reference_mask_are_ignored(self):
        abs_rel, rmse, count = evaluate_depth(
            np.array([[1.0, np.nan]], dtype=np.float32),
            np.array([[5000, 0]], dtype=np.uint16),
        )
        self.assertEqual((abs_rel, rmse, count), (0.0, 0.0, 1))


if __name__ == "__main__":
    unittest.main()
