import unittest

from scripts.estimate_depth import CHECKPOINT, METRIC_INDOOR_CHECKPOINT, checkpoint_for_model


class EstimateDepthTests(unittest.TestCase):
    def test_selects_relative_default_and_metric_indoor_checkpoint(self):
        self.assertEqual(checkpoint_for_model("relative"), CHECKPOINT)
        self.assertEqual(checkpoint_for_model("metric-indoor"), METRIC_INDOOR_CHECKPOINT)


if __name__ == "__main__":
    unittest.main()
