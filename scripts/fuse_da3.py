"""Fuse accepted DA3 windows into a relative-scale RGB point cloud."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

from align_da3 import load_window, points, prediction_hash


def _resolve_masks_dir(run_dir: Path, thresholds: dict, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    if not thresholds.get('dynamic_mask'):
        return None
    for cand in (run_dir.parent / 'masks', run_dir / 'masks', Path(thresholds.get('masks_dir', ''))):
        if cand and (cand / 'masks.json').is_file():
            return cand
    raise FileNotFoundError('dynamic_mask enabled in alignment.json but masks/masks.json not found')


def fuse(run_dir, report, output, masks_dir=None, max_preview_points=None):
    start = time.perf_counter()
    manifest = json.loads((run_dir / 'run.json').read_text())
    entries = manifest.get('windows', manifest.get('pairs', []))
    items = report['windows']
    if not entries or len(items) != len(entries):
        raise ValueError('alignment report and manifest window counts differ')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'alignment.json').write_text(json.dumps(report, indent=2) + '\n')
    thresholds = report.get('thresholds', {})
    max_depth_factor = thresholds.get('maximum_depth_median_factor')
    mask_sky = bool(thresholds.get('sky_mask'))
    resolved_masks_dir = _resolve_masks_dir(run_dir, thresholds, masks_dir)
    records, skipped, clouds, colors, cameras = [], [], [], [], []
    seen = set()
    accepted_win_count = max(1, sum(1 for item in items if item.get('status') == 'accepted'))
    per_frame_budget = (
        max(500, int(max_preview_points) // max(1, accepted_win_count * 5))
        if max_preview_points is not None and int(max_preview_points) > 0
        else None
    )
    for index, (entry, item) in enumerate(zip(entries, items)):
        if item['index'] != index or item['images'] != entry['images']:
            raise ValueError('alignment report does not match window manifest')
        if item['status'] != 'accepted' or 'transform_to_first' not in item:
            skipped.append({'index': index, 'status': item['status'],
                            'reason': item.get('reason', 'missing accepted transform')})
            continue
        transform = np.asarray(item['transform_to_first'], dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])):
            raise ValueError(f'invalid transform for window {index}')
        linear = transform[:3, :3]
        scale = np.cbrt(np.linalg.det(linear))
        if scale <= 0 or not np.allclose((linear / scale).T @ (linear / scale), np.eye(3), atol=1e-3):
            raise ValueError(f'invalid similarity for window {index}')
        source = run_dir / Path(entry['output']).name / 'exports/mini_npz/results.npz'
        digest = prediction_hash(source)
        if digest != item.get('prediction_sha256'):
            raise ValueError(f'prediction hash mismatch for window {index}')
        if resolved_masks_dir is not None or max_depth_factor is not None or mask_sky:
            window = load_window(
                run_dir, entry,
                max_depth_factor=max_depth_factor,
                mask_sky=mask_sky,
                masks_dir=resolved_masks_dir,
                mask_kind='fusion_exclude',
            )
        else:
            window = load_window(run_dir, entry)
        for frame, image in enumerate(entry['images']):
            if image in seen:
                continue
            seen.add(image)
            world, valid, _ = points(window, frame)
            xyz = world[valid] @ linear.T + transform[:3, 3]
            rgb = window['image'][frame][valid]
            pixels = np.flatnonzero(valid)
            ext = window['extrinsics'][frame]
            camera = linear @ (-ext[:, :3].T @ ext[:, 3]) + transform[:3, 3]
            filename = f'frame_{len(records):04d}.npz'
            np.savez_compressed(output / filename, xyz=xyz, rgb=rgb, pixel_index=pixels,
                                image_shape=valid.shape, camera_center=camera)
            records.append({'image': image, 'window': index, 'frame': frame, 'points': len(xyz),
                            'prediction': str(source.resolve()), 'prediction_sha256': digest,
                            'data': filename, 'camera_center': camera.tolist()})
            if per_frame_budget is not None and len(xyz) > per_frame_budget:
                step = max(1, len(xyz) // per_frame_budget)
                clouds.append(xyz[::step][:per_frame_budget])
                colors.append(rgb[::step][:per_frame_budget])
            else:
                clouds.append(xyz)
                colors.append(rgb)
            cameras.append(camera)
    if not records:
        raise ValueError('no accepted transformed frames to fuse')
    fusion_seconds = time.perf_counter() - start
    export_start = time.perf_counter()
    non_empty_clouds = [c for c in clouds if len(c) > 0]
    non_empty_colors = [c for c in colors if len(c) > 0]
    if not non_empty_clouds:
        raise ValueError('no valid points left after masking')
    xyz = np.concatenate(non_empty_clouds)
    rgb = np.concatenate(non_empty_colors)
    cloud = trimesh.points.PointCloud(xyz, colors=rgb)
    cloud.export(output / 'cloud.ply')
    scene = trimesh.Scene()
    scene.add_geometry(cloud, node_name='cloud')
    camera_points = trimesh.points.PointCloud(np.asarray(cameras), colors=np.tile([255, 0, 0, 255], (len(cameras), 1)))
    scene.add_geometry(camera_points, node_name='cameras')
    scene.export(output / 'scene.glb')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == 'darwin' else peak * 1024
    validity = 'finite positive depth and confidence'
    if resolved_masks_dir is not None or max_depth_factor is not None or mask_sky:
        extras = []
        if resolved_masks_dir is not None:
            extras.append('exclude dynamic people and moving vehicles')
        if max_depth_factor is not None:
            extras.append(f'depth <= {max_depth_factor} * frame median')
        if mask_sky:
            extras.append('exclude top-connected sky')
        validity = f"{validity}; {', '.join(extras)}"
    result = {'input_run': str(run_dir.resolve()), 'frame_rule': 'first accepted occurrence of each image',
              'validity': validity, 'coordinates': 'first window; relative scale',
              'interpretation': 'RGB-derived predictions; no metric scale or independent accuracy',
              'frames': records, 'skipped_windows': skipped,
              'timing_seconds': {'alignment': report.get('elapsed_seconds'), 'fusion_and_frame_export': fusion_seconds,
                                 'cloud_export': time.perf_counter() - export_start},
              'peak_process_rss_bytes': peak_bytes}
    (output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--masks-dir', type=Path, default=None)
    parser.add_argument('--max-preview-points', type=int, default=None)
    args = parser.parse_args()
    fuse(args.run_dir, json.loads(args.report.read_text()), args.output_dir,
         masks_dir=args.masks_dir, max_preview_points=args.max_preview_points)


if __name__ == '__main__':
    main()
