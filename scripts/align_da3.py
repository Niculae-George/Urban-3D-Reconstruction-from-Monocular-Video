"""Align consecutive DA3 windows using only shared RGB-derived predictions."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def prediction_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


# Diagnostic thresholds are provisional and must be evaluated on the recorded sequence.
MIN_POINTS = 100
MIN_COVERAGE = 0.1
MAX_MEDIAN_ERROR = 0.1
MAX_P90_ERROR = 0.3


def points(window, index):
    depth = window['depth'][index]
    conf = window['conf'][index]
    k = window['intrinsics'][index]
    ext = window['extrinsics'][index]
    if (depth.ndim != 2 or conf.shape != depth.shape or k.shape != (3, 3)
            or ext.shape != (3, 4) or not np.isfinite(k).all()
            or not np.isfinite(ext).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose(ext[:, :3] @ ext[:, :3].T, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(ext[:, :3]), 1, atol=1e-3)):
        raise ValueError('invalid depth, intrinsics, or world-to-camera extrinsics')
    y, x = np.indices(depth.shape)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    camera = (pixels @ np.linalg.inv(k).T) * depth[..., None]
    world = (camera - ext[:, 3]) @ ext[:, :3]
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(conf) & (conf > 0)
    return world, valid, conf


def fit_similarity(source, target, weights):
    weights = weights / weights.sum()
    a = np.sum(source * weights[:, None], axis=0)
    b = np.sum(target * weights[:, None], axis=0)
    x, y = source - a, target - b
    covariance = (y * weights[:, None]).T @ x
    u, singular, vt = np.linalg.svd(covariance)
    if singular[0] <= 1e-12 or singular[1] <= singular[0] * 1e-6:
        raise ValueError('degenerate point geometry')
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = (u * sign) @ vt
    variance = np.sum(weights * np.sum(x * x, axis=1))
    scale = np.sum(singular * sign) / variance
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid scale')
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = b - scale * rotation @ a
    return transform


def correspondences(first, ia, second, ib):
    a, va, ca = points(first, ia)
    b, vb, cb = points(second, ib)
    if a.shape != b.shape:
        raise ValueError('shared image dimensions differ')
    if 'image' in first and 'image' in second and not np.array_equal(first['image'][ia], second['image'][ib]):
        raise ValueError('processed shared images differ')
    valid = va & vb
    count = int(valid.sum())
    if count < MIN_POINTS or count / valid.size < MIN_COVERAGE:
        raise ValueError(f'insufficient shared support: {count}/{valid.size}')
    weights = np.minimum(ca[valid], cb[valid]).astype(np.float64)
    weights /= np.median(weights)
    weights = np.minimum(weights, 10)
    return b[valid].astype(np.float64), a[valid].astype(np.float64), weights, int(valid.size)


def residuals(source, target, transform):
    errors = np.linalg.norm(source @ transform[:3, :3].T + transform[:3, 3] - target, axis=1)
    # Normalize by scene spread, so diagnostics do not claim metric scale.
    spread = np.median(np.linalg.norm(target - np.median(target, axis=0), axis=1))
    if not np.isfinite(spread) or spread <= 1e-12:
        raise ValueError('degenerate target spread')
    return errors / spread


def align_pair(first, second, shared, max_median_error=MAX_MEDIAN_ERROR, max_p90_error=MAX_P90_ERROR):
    if len(shared) < 2:
        raise ValueError('at least two shared frames are required for independent checking')
    source, target, weights, _ = correspondences(first, shared[0][0], second, shared[0][1])
    transform = fit_similarity(source, target, weights)
    for _ in range(5):
        error = residuals(source, target, transform)
        cutoff = max(float(np.median(error)) * 2.5, 1e-6)
        robust = np.minimum(1, cutoff / np.maximum(error, 1e-12))
        transform = fit_similarity(source, target, weights * robust)
    diagnostics = []
    for ia, ib, image in shared:
        src, dst, _, pixels = correspondences(first, ia, second, ib)
        before = residuals(src, dst, np.eye(4))
        error = residuals(src, dst, transform)
        ea, eb = first['extrinsics'][ia], second['extrinsics'][ib]
        ca, cb = -ea[:, :3].T @ ea[:, 3], -eb[:, :3].T @ eb[:, 3]
        scale = np.cbrt(np.linalg.det(transform[:3, :3]))
        rotation = transform[:3, :3] / scale
        angle = np.arccos(np.clip((np.trace(ea[:, :3] @ rotation @ eb[:, :3].T) - 1) / 2, -1, 1))
        diagnostics.append({'image': image, 'support': len(src), 'pixels': pixels,
                            'camera_center_distance': float(np.linalg.norm(transform[:3, :3] @ cb + transform[:3, 3] - ca)),
                            'camera_rotation_error_degrees': float(np.degrees(angle)),
                            'median_normalized_error_before': float(np.median(before)),
                            'p90_normalized_error_before': float(np.percentile(before, 90)),
                            'median_normalized_error': float(np.median(error)),
                            'p90_normalized_error': float(np.percentile(error, 90))})
    accepted = all(d['median_normalized_error'] <= max_median_error
                   and d['p90_normalized_error'] <= max_p90_error for d in diagnostics)
    return transform, diagnostics, accepted


def load_window(run_dir, entry):
    path = run_dir / Path(entry['output']).name / 'exports/mini_npz/results.npz'
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key] for key in ('depth', 'conf', 'intrinsics', 'extrinsics', 'image')}
    images = entry['images']
    if not isinstance(images, list) or not images or not all(isinstance(image, str) and image for image in images):
        raise ValueError('window images must be a nonempty list of paths')
    if len(set(images)) != len(images):
        raise ValueError('duplicate images in window manifest')
    n = len(images)
    depth = result['depth']
    if (depth.ndim != 3 or depth.shape[0] != n or result['conf'].shape != depth.shape
            or result['intrinsics'].shape != (n, 3, 3)
            or result['extrinsics'].shape != (n, 3, 4)
            or result['image'].shape != (*depth.shape, 3)):
        raise ValueError('window array shapes do not match manifest')
    for i in range(n):
        _, valid, _ = points(result, i)
        count = int(valid.sum())
        if count < MIN_POINTS or count / valid.size < MIN_COVERAGE:
            raise ValueError(f'insufficient support in frame {i}: {count}/{valid.size}')
    return result


def align_run(run_dir, max_median_error=MAX_MEDIAN_ERROR, max_p90_error=MAX_P90_ERROR):
    start = time.perf_counter()
    manifest = json.loads((run_dir / 'run.json').read_text())
    entries = manifest.get('windows', manifest.get('pairs', []))
    report = {'conventions': {'depth': 'camera axial Z, relative scale',
                              'extrinsics': 'world-to-camera [R|t]',
                              'transform': 'window coordinates to first window coordinates',
                              'evidence': 'same-pixel RGB-derived predictions; held-out frame is internal consistency, not accuracy'},
              'thresholds': {'minimum_points': MIN_POINTS, 'minimum_coverage': MIN_COVERAGE,
                             'maximum_median_normalized_error': max_median_error,
                             'maximum_p90_normalized_error': max_p90_error}, 'windows': []}
    previous = None
    common = np.eye(4)
    for i, entry in enumerate(entries):
        item = {'index': i, 'images': entry['images'], 'status': 'rejected'}
        try:
            source = run_dir / Path(entry['output']).name / 'exports/mini_npz/results.npz'
            item['prediction_sha256'] = prediction_hash(source)
            window = load_window(run_dir, entry)
            if i == 0:
                item.update(status='accepted', transform_to_first=common.tolist(), scale_to_first=1.0)
            elif previous is None:
                item['reason'] = 'previous window rejected; no unchecked transform propagation'
            else:
                shared = [(j, entry['images'].index(image), image)
                          for j, image in enumerate(entries[i - 1]['images']) if image in entry['images']]
                relative, diagnostics, accepted = align_pair(previous, window, shared, max_median_error, max_p90_error)
                item['overlap'] = diagnostics
                item['relative_transform'] = relative.tolist()
                if not accepted:
                    item['reason'] = 'overlap residual threshold exceeded'
                else:
                    common = common @ relative
                    item.update(status='accepted', transform_to_first=common.tolist(),
                                scale_to_first=float(np.cbrt(np.linalg.det(common[:3, :3]))))
        except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
            item['reason'] = str(error)
        previous = window if item['status'] == 'accepted' else None
        report['windows'].append(item)
    report['status'] = 'ok' if entries and all(x['status'] == 'accepted' for x in report['windows']) else 'failed'
    if len(entries) == 1 and report['status'] == 'ok':
        report['status'] = 'single_window'
    report['elapsed_seconds'] = time.perf_counter() - start
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New JSON report path')
    parser.add_argument('--max-median-error', type=float, default=MAX_MEDIAN_ERROR)
    parser.add_argument('--max-p90-error', type=float, default=MAX_P90_ERROR)
    args = parser.parse_args()
    if not (np.isfinite(args.max_median_error) and args.max_median_error > 0
            and np.isfinite(args.max_p90_error) and args.max_p90_error > 0):
        parser.error('Error thresholds must be finite and positive')
    report = align_run(args.run_dir, args.max_median_error, args.max_p90_error)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    return 0 if report['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
