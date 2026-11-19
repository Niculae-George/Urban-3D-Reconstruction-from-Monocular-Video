"""Check the historical fusion export against the desktop viewer contract."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_da3_voxels import export


class ExportVoxelsTests(unittest.TestCase):
    def test_deduplicates_and_keeps_partial_coverage(self):
        fixture = Path(__file__).parent / 'fixtures/da3-viewer.json'
        expected = json.loads(fixture.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            fusion = Path(tmp)
            images = [camera['source_id'] for camera in expected['trajectory']]
            windows = [{'images': images}, {'images': [images[1], 'frames/0002.png']}]
            (fusion / 'run.json').write_text(json.dumps({'pairs': windows}))
            records = []
            for i, camera in enumerate(expected['trajectory']):
                camera.pop('timestamp_seconds')
                data = f'frame_{i:04d}.npz'
                np.savez(fusion / data, camera_center=camera['center'],
                         xyz=[[-0.01, 0, 1], [0.01, 0, 1], [float('nan'), 0, 1]])
                records.append({'image': camera['source_id'], 'data': data})
            (fusion / 'summary.json').write_text(json.dumps({
                'frames': records, 'skipped_windows': [{'index': 1, 'status': 'rejected'}],
            }))
            output = fusion / 'viewer.json'
            export(fusion, output, 'example', 0.25)
            self.assertEqual(json.loads(output.read_text()), expected)

            frames_json = fusion / 'frames.json'
            frames_json.write_text(json.dumps({'duration_seconds': 0.64, 'frames': [
                {'image': image, 'source_index': i * 8, 'timestamp_seconds': i * 0.25}
                for i, image in enumerate([*images, 'frames/0002.png'])
            ]}))
            output = fusion / 'viewer-video.json'
            export(fusion, output, 'example', 0.25, frames_json)
            result = json.loads(output.read_text())
            self.assertEqual([camera['source_index'] for camera in result['trajectory']], [0, 8])
            self.assertEqual([camera['timestamp_seconds'] for camera in result['trajectory']], [0, 0.25])
            self.assertEqual(result['coverage']['last_accepted_timestamp_seconds'], 0.25)
            self.assertEqual(result['coverage']['source_end_timestamp_seconds'], 0.64)

    def test_invalid_cell_size(self):
        for size in (0, -1, float('nan'), float('inf')):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'finite and positive'):
                export(None, None, 'example', size)


if __name__ == '__main__':
    unittest.main()
