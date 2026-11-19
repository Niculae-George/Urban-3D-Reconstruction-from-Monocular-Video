"""Check deduplication, transforms and rejected-window handling."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fuse_da3 import fuse
from align_da3 import align_run, prediction_hash


class FuseTests(unittest.TestCase):
    def test_deduplicates_and_skips_rejected_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [{'output': f'w{i}', 'images': images} for i, images in enumerate(
                [['a', 'b'], ['b', 'c'], ['d']])]
            (root / 'run.json').write_text(json.dumps({'pairs': entries}))
            for entry in entries[:2]:
                path = root / entry['output'] / 'exports/mini_npz/results.npz'
                path.parent.mkdir(parents=True)
                path.write_bytes(b'raw prediction')
            identity = np.eye(4)
            shifted = identity.copy()
            shifted[0, 3] = 10
            report = {'windows': [
                {'index': 0, 'images': entries[0]['images'], 'status': 'accepted', 'transform_to_first': identity.tolist(),
                 'prediction_sha256': prediction_hash(root / 'w0/exports/mini_npz/results.npz')},
                {'index': 1, 'images': entries[1]['images'], 'status': 'accepted', 'transform_to_first': shifted.tolist(),
                 'prediction_sha256': prediction_hash(root / 'w1/exports/mini_npz/results.npz')},
                {'index': 2, 'images': entries[2]['images'], 'status': 'rejected', 'reason': 'bad overlap'}]}
            window = {'depth': np.ones((2, 1, 1)), 'conf': np.ones((2, 1, 1)),
                      'intrinsics': np.tile(np.eye(3), (2, 1, 1)),
                      'extrinsics': np.tile(np.column_stack((np.eye(3), np.zeros(3))), (2, 1, 1)),
                      'image': np.full((2, 1, 1, 3), 127, dtype=np.uint8)}
            with patch('fuse_da3.load_window', return_value=window) as loader:
                result = fuse(root, report, root / 'out')
            self.assertEqual(loader.call_count, 2)
            self.assertEqual([x['image'] for x in result['frames']], ['a', 'b', 'c'])
            self.assertEqual(result['skipped_windows'][0]['reason'], 'bad overlap')
            with np.load(root / 'out/frame_0002.npz') as frame:
                np.testing.assert_allclose(frame['xyz'], [[10, 0, 1]])
                np.testing.assert_allclose(frame['camera_center'], [10, 0, 0])
                np.testing.assert_array_equal(frame['pixel_index'], [0])

    def test_changed_prediction_with_same_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = {'output': 'w0', 'images': ['same-image']}
            (root / 'run.json').write_text(json.dumps({'pairs': [entry]}))
            path = root / 'w0/exports/mini_npz/results.npz'
            path.parent.mkdir(parents=True)
            arrays = {'depth': np.ones((1, 16, 16)), 'conf': np.ones((1, 16, 16)),
                      'intrinsics': np.tile(np.eye(3), (1, 1, 1)),
                      'extrinsics': np.tile(np.column_stack((np.eye(3), np.zeros(3))), (1, 1, 1)),
                      'image': np.zeros((1, 16, 16, 3), dtype=np.uint8)}
            np.savez(path, **arrays)
            report = align_run(root)
            self.assertEqual(report['windows'][0]['status'], 'accepted')
            arrays['depth'] *= 2
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, 'prediction hash mismatch'):
                fuse(root, report, root / 'out')


if __name__ == '__main__':
    unittest.main()
