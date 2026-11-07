from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts.depth_to_pointcloud import load_depth, reproject_depth, write_ply


class DepthToPointCloudTests(unittest.TestCase):
    def test_known_pinhole_points_and_invalid_depths(self):
        depth = np.array([[2.0, 0.0, np.nan], [np.inf, -1.0, 4.0]])
        points = reproject_depth(depth, fx=2, fy=2, cx=1, cy=0)
        np.testing.assert_allclose(points, [[-1, 0, 2], [2, 2, 4]])

    def test_tum_png_uses_5000_units_per_meter(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "depth.png"
            Image.fromarray(np.array([[5000, 0]], dtype=np.uint16)).save(path)
            np.testing.assert_array_equal(load_depth(path, "tum-png", None), [[1.0, 0.0]])

    def test_ply_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cloud.ply"
            write_ply(path, np.array([[1.0, 2.0, 3.0]]))
            contents = path.read_text()
            with self.assertRaises(FileExistsError):
                write_ply(path, np.empty((0, 3)))
            self.assertEqual(path.read_text(), contents)


if __name__ == "__main__":
    unittest.main()
