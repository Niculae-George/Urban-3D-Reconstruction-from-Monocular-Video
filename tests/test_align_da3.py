import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.align_da3 import align_pair, align_run, fit_similarity


class AlignDa3Tests(unittest.TestCase):
    def test_similarity_direction_and_composition(self):
        rng = np.random.default_rng(2)
        source = rng.normal(size=(200, 3))
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        target = 2.5 * source @ rotation.T + [3., -2., 1.]
        transform = fit_similarity(source, target, np.ones(len(source)))
        np.testing.assert_allclose(source @ transform[:3, :3].T + transform[:3, 3], target, atol=1e-10)
        np.testing.assert_allclose(np.linalg.inv(transform) @ transform, np.eye(4), atol=1e-10)
        np.testing.assert_allclose((transform @ transform)[:3, 3],
                                   transform[:3, :3] @ transform[:3, 3] + transform[:3, 3])
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            fit_similarity(np.ones((100, 3)), np.ones((100, 3)), np.ones(100))

    def test_held_out_frame_rejects_inconsistent_predictions(self):
        depth = np.ones((2, 16, 16))
        ext = np.tile(np.column_stack((np.eye(3), np.zeros(3))), (2, 1, 1))
        first = {'depth': depth, 'conf': np.ones_like(depth),
                 'intrinsics': np.tile(np.eye(3), (2, 1, 1)), 'extrinsics': ext,
                 'image': np.zeros((2, 16, 16, 3), dtype=np.uint8)}
        second = {key: value.copy() for key, value in first.items()}
        second['depth'][1, :, 8:] *= 3
        _, diagnostics, accepted = align_pair(first, second, [(0, 0, 'a'), (1, 1, 'b')])
        self.assertFalse(accepted)
        _, _, relaxed = align_pair(first, second, [(0, 0, 'a'), (1, 1, 'b')], 10, 10)
        self.assertTrue(relaxed)
        self.assertAlmostEqual(diagnostics[0]['median_normalized_error'], 0)
        second['depth'][:] = np.nan
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            align_pair(first, second, [(0, 0, 'a'), (1, 1, 'b')])

    def test_invalid_window_frames_and_malformed_arrays_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entries = [{'images': ['a', 'b', 'c'], 'output': 'w0'},
                       {'images': ['b', 'c', 'd'], 'output': 'w1'}]
            (root / 'run.json').write_text(json.dumps({'windows': entries}))
            paths = [root / f'w{i}/exports/mini_npz' for i in range(2)]
            for path in paths:
                path.mkdir(parents=True)
            arrays = {'depth': np.ones((3, 16, 16)), 'conf': np.ones((3, 16, 16)),
                      'intrinsics': np.tile(np.eye(3), (3, 1, 1)),
                      'extrinsics': np.tile(np.column_stack((np.eye(3), np.zeros(3))), (3, 1, 1)),
                      'image': np.zeros((3, 16, 16, 3), dtype=np.uint8)}
            np.savez(paths[1] / 'results.npz', **arrays)
            np.savez(paths[0] / 'results.npz', **arrays)
            (root / 'run.json').write_text(json.dumps({'windows': entries[:1]}))
            single = align_run(root)
            self.assertEqual(single['status'], 'single_window')
            self.assertEqual(single['windows'][0]['status'], 'accepted')
            entries[0]['images'] = ['a', 'a', 'c']
            (root / 'run.json').write_text(json.dumps({'windows': entries}))
            self.assertIn('duplicate images', align_run(root)['windows'][0]['reason'])
            entries[0]['images'] = ['a', 'b', 'c']
            (root / 'run.json').write_text(json.dumps({'windows': entries}))
            invalid = {key: value.copy() for key, value in arrays.items()}
            invalid['depth'][0] = np.nan
            np.savez(paths[0] / 'results.npz', **invalid)
            self.assertIn('insufficient support', align_run(root)['windows'][0]['reason'])
            np.savez(paths[0] / 'results.npz', **arrays)
            invalid['depth'][:] = 1
            invalid['depth'][2] = np.nan
            np.savez(paths[1] / 'results.npz', **invalid)
            self.assertIn('frame 2', align_run(root)['windows'][1]['reason'])
            invalid['depth'] = np.array(1.0)
            np.savez(paths[0] / 'results.npz', **invalid)
            self.assertIn('shapes', align_run(root)['windows'][0]['reason'])

    def test_rejection_stops_composition(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entries = [{'images': ['a', 'b'], 'output': f'w{i}'} for i in range(3)]
            (root / 'run.json').write_text(json.dumps({'windows': entries}))
            for i in (0, 2):
                path = root / f'w{i}/exports/mini_npz'
                path.mkdir(parents=True)
                np.savez(path / 'results.npz', depth=np.ones((2, 16, 16)),
                         conf=np.ones((2, 16, 16)), intrinsics=np.tile(np.eye(3), (2, 1, 1)),
                         extrinsics=np.tile(np.column_stack((np.eye(3), np.zeros(3))), (2, 1, 1)),
                         image=np.zeros((2, 16, 16, 3), dtype=np.uint8))
            report = align_run(root)
            self.assertEqual([item['status'] for item in report['windows']],
                             ['accepted', 'rejected', 'rejected'])
            self.assertNotIn('transform_to_first', report['windows'][2])
            self.assertIn('previous window rejected', report['windows'][2]['reason'])


if __name__ == '__main__':
    unittest.main()
