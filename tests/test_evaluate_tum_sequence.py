import unittest

from scripts.evaluate_tum_sequence import frame_average, match_timestamps


class TumSequenceEvaluationTests(unittest.TestCase):
    def test_matches_closest_edges_once_and_reports_unpaired_indices(self):
        rgb = [(1.020, "r2"), (1.000, "r1"), (2.0, "r3")]
        depth = [(1.019, "d2"), (1.001, "d1"), (3.0, "d3")]
        pairs, used_rgb, used_depth = match_timestamps(rgb, depth)
        self.assertEqual([(p[1], p[3]) for p in pairs], [("r1", "d1"), ("r2", "d2")])
        self.assertEqual(used_rgb, {0, 1})
        self.assertEqual(used_depth, {0, 1})

    def test_equal_distance_tie_is_deterministic_and_threshold_is_inclusive(self):
        pairs, used_rgb, used_depth = match_timestamps([(1.0, "rgb")], [(0.98, "early"), (1.02, "late")])
        self.assertEqual(pairs[0][3], "early")
        self.assertEqual((used_rgb, used_depth), ({0}, {0}))

    def test_frame_average_is_unweighted_and_rejects_empty_input(self):
        aggregate = frame_average([
            {"valid_pixels": 100, "abs_rel": 1.0, "rmse_m": 2.0},
            {"valid_pixels": 1, "abs_rel": 3.0, "rmse_m": 4.0},
        ])
        self.assertEqual(aggregate["valid_pixels_total"], 101)
        self.assertEqual(aggregate["abs_rel_frame_average"], 2.0)
        self.assertEqual(aggregate["rmse_m_frame_average"], 3.0)
        with self.assertRaisesRegex(ValueError, "empty"):
            frame_average([])


if __name__ == "__main__":
    unittest.main()
