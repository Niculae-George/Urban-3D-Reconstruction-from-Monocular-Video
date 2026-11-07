import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.io import savemat

from scripts.prepare_nyu import build_manifest


class PrepareNyuTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.dataset = self.root / "nyu_depth_v2_labeled.mat"
        self.splits = self.root / "splits.mat"
        self._write_fixture()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_fixture(self):
        scenes = ["train_a"] * 2 + ["train_b"] * 2 + ["train_c"] * 2 + ["test_a"] * 2
        with h5py.File(self.dataset, "w") as file:
            file.create_dataset("rawDepths", shape=(len(scenes), 3, 2), dtype=np.float32)
            file.create_dataset("images", shape=(len(scenes), 3, 3, 2), dtype=np.uint8)
            references = file.create_dataset("scenes", shape=(1, len(scenes)), dtype=h5py.ref_dtype)
            for index, name in enumerate(scenes):
                chars = file.create_dataset(f"scene_{index}", data=np.frombuffer(name.encode(), dtype=np.uint8).astype(np.uint16))
                references[0, index] = chars.ref
        savemat(self.splits, {"trainNdxs": np.arange(1, 7)[:, None], "testNdxs": np.arange(7, 9)[:, None]})

    def test_scene_split_is_deterministic_disjoint_and_preserves_official_test(self):
        first = build_manifest(self.dataset, self.splits, seed=17)
        second = build_manifest(self.dataset, self.splits, seed=17)
        self.assertEqual(first, second)
        assignments = first["scene_assignments"]
        self.assertEqual(assignments["test_a"], "test")
        self.assertEqual(set(assignments) & {"test_a"}, {"test_a"})
        self.assertEqual(sum(assignments[name] == "validation" for name in ("train_a", "train_b", "train_c")), 1)
        self.assertEqual(sum(assignments[name] == "train" for name in ("train_a", "train_b", "train_c")), 2)
        self.assertEqual(first["counts"]["by_split"], {"train": 4, "validation": 2, "test": 2})
        self.assertTrue(all(sample["target_field"] == "rawDepths" for sample in first["samples"]))
        self.assertEqual([sample["index"] for sample in first["samples"]], list(range(1, 9)))

    def test_rejects_incomplete_or_overlapping_official_splits(self):
        savemat(self.splits, {"trainNdxs": np.arange(1, 7)[:, None], "testNdxs": np.array([[6], [8]])})
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_manifest(self.dataset, self.splits)

        savemat(self.splits, {"trainNdxs": np.arange(1, 6)[:, None], "testNdxs": np.array([[7], [8]])})
        with self.assertRaisesRegex(ValueError, "cover every"):
            build_manifest(self.dataset, self.splits)

    def test_rejects_misaligned_rgb_and_depth(self):
        with h5py.File(self.dataset, "a") as file:
            del file["images"]
            file.create_dataset("images", shape=(8, 3, 2, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "matching uint8 RGB"):
            build_manifest(self.dataset, self.splits)


if __name__ == "__main__":
    unittest.main()
