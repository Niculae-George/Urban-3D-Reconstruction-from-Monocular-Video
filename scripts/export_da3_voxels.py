"""Export occupied cells and camera centers from a saved DA3 fusion."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def export(fusion_dir, output, run_id, cell_size, frames_json=None):
    if not math.isfinite(cell_size) or cell_size <= 0:
        raise ValueError('cell size must be finite and positive')

    summary = json.loads((fusion_dir / 'summary.json').read_text())
    manifest = json.loads((fusion_dir / 'run.json').read_text())
    windows = manifest.get('windows', manifest.get('pairs', []))
    source_images = {image for window in windows for image in window['images']}
    accepted_windows = len(windows) - len(summary['skipped_windows'])
    if accepted_windows <= 0:
        raise ValueError('fusion has no accepted windows')
    if frames_json is not None:
        source = json.loads(frames_json.read_text())
        video_frames = {frame['image']: frame for frame in source['frames']}
        if source_images != video_frames.keys() or len(video_frames) != len(source['frames']):
            raise ValueError('video frame manifest does not match reconstruction images')

    cells, trajectory, seen = set(), [], set()
    for frame in summary['frames']:
        image, data = frame['image'], frame['data']
        if image not in source_images or image in seen:
            raise ValueError(f'invalid or repeated source image: {image}')
        if Path(data).name != data:
            raise ValueError(f'invalid fused frame filename: {data}')
        seen.add(image)
        with np.load(fusion_dir / data) as arrays:
            xyz, center = arrays['xyz'], arrays['camera_center']
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f'invalid point array in {data}')
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError(f'invalid camera center in {data}')
        with np.errstate(over='ignore'):
            indices = np.floor(xyz[np.isfinite(xyz).all(axis=1)] / cell_size)
        if ((indices < -(2**63)) | (indices >= 2**63)).any():
            raise ValueError('voxel index exceeds signed 64-bit range; increase cell size')
        cells.update(map(tuple, np.unique(indices.astype(np.int64), axis=0).tolist()))
        camera = {'source_id': image, 'center': center.tolist()}
        if frames_json is not None:
            camera.update(source_index=video_frames[image]['source_index'],
                          timestamp_seconds=video_frames[image]['timestamp_seconds'])
        trajectory.append(camera)

    if not cells or not trajectory:
        raise ValueError('fusion has no usable voxel map and trajectory')
    result = {
        'version': 1,
        'run_id': run_id,
        'units': 'relative',
        'axes': 'RDF',
        'origin': [0, 0, 0],
        'cell_size': cell_size,
        'cells': sorted(cells),
        'trajectory': trajectory,
        'coverage': {
            'accepted_windows': accepted_windows,
            'total_windows': len(windows),
            'accepted_frames': len(trajectory),
            'total_frames': len(source_images),
        },
    }
    if frames_json is not None:
        result['coverage'].update(last_accepted_timestamp_seconds=trajectory[-1]['timestamp_seconds'],
                                  source_end_timestamp_seconds=source['duration_seconds'])
    with output.open('x') as file:
        json.dump(result, file, separators=(',', ':'), allow_nan=False)
        file.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fusion_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-id', help='Run identity (defaults to the fusion directory name)')
    parser.add_argument('--cell-size', type=float, required=True, help='Edge length in relative units')
    parser.add_argument('--frames-json', type=Path, help='Source timestamps from video preparation')
    args = parser.parse_args()
    try:
        export(args.fusion_dir, args.output, args.run_id or args.fusion_dir.name, args.cell_size, args.frames_json)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
