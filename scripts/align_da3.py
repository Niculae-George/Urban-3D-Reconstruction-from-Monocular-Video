"""Align consecutive DA3 windows using only shared RGB-derived predictions."""

import argparse
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

try:
    from mask_da3 import load_frame_mask
except ImportError:
    from scripts.mask_da3 import load_frame_mask


def prediction_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


# Diagnostic thresholds are provisional and must be evaluated on the recorded sequence.
MIN_POINTS = 100
MIN_COVERAGE = 0.1
MAX_MEDIAN_ERROR = 0.1
MAX_P90_ERROR = 0.3
SKY_TOP_FRACTION = 0.45
SKY_LUMINANCE_MIN = 180.0
SKY_CHROMA_MAX = 45.0
SKY_MIN_DEPTH_FACTOR = 1.35
DEPTH_JUMP_REL_TOL = 0.15
MIN_RELATIVE_SCALE = 0.35
MAX_RELATIVE_SCALE = 2.85
MAX_ROTATION_ERROR_DEG = 8.0
MIN_INLIER_RATIO = 0.75
INLIER_NORMALIZED_TOL = 0.25
RANSAC_TRIALS = 120
RANSAC_MAX_SAMPLES = 4000


def _top_border_flood_fill(candidates: np.ndarray) -> np.ndarray:
    """Return 8-connected components of candidate sky pixels touching the top border."""
    rows, cols = candidates.shape
    prev = np.zeros_like(candidates)
    curr = prev.copy()
    curr[:min(3, rows), :] = candidates[:min(3, rows), :]
    while not np.array_equal(curr, prev):
        prev = curr
        grown = curr.copy()
        if rows > 1:
            grown[1:] |= curr[:-1]
            grown[:-1] |= curr[1:]
        if cols > 1:
            grown[:, 1:] |= curr[:, :-1]
            grown[:, :-1] |= curr[:, 1:]
            if rows > 1:
                grown[1:, 1:] |= curr[:-1, :-1]
                grown[1:, :-1] |= curr[:-1, 1:]
                grown[:-1, 1:] |= curr[1:, :-1]
                grown[:-1, :-1] |= curr[1:, 1:]
        curr = grown & candidates
    return curr


def sky_and_far_mask(depth, image=None, max_depth_factor=None, mask_sky=False):
    """Identify extreme far-tail depth and top-connected bright/blue sky pixels."""
    depth_arr = np.asarray(depth)
    if depth_arr.ndim != 2:
        raise ValueError('depth must be a 2D array')
    if max_depth_factor is not None and (not np.isfinite(max_depth_factor) or float(max_depth_factor) <= 1.0):
        raise ValueError('max_depth_factor must be finite and greater than 1.0')
    base_valid = np.isfinite(depth_arr) & (depth_arr > 0)
    sky_mask = np.zeros(depth_arr.shape, dtype=bool)
    far_mask = np.zeros(depth_arr.shape, dtype=bool)
    if not base_valid.any():
        return sky_mask, far_mask
    median_depth = float(np.median(depth_arr[base_valid]))
    if max_depth_factor is not None:
        far_mask = base_valid & (depth_arr > float(max_depth_factor) * median_depth)
    if mask_sky and image is not None:
        rgb = np.asarray(image)
        if rgb.shape != (*depth_arr.shape, 3):
            raise ValueError('image dimensions do not match depth dimensions')
        top_h = max(1, int(depth_arr.shape[0] * SKY_TOP_FRACTION))
        top_rgb = rgb[:top_h].astype(np.float32)
        r, g, b = top_rgb[..., 0], top_rgb[..., 1], top_rgb[..., 2]
        lum = (r + g + b) / 3.0
        chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        cand = (
            base_valid[:top_h]
            & (depth_arr[:top_h] > SKY_MIN_DEPTH_FACTOR * median_depth)
            & (lum > SKY_LUMINANCE_MIN)
            & ((chroma < SKY_CHROMA_MAX) | ((b > r + 12.0) & (b > g + 4.0)))
        )
        sky_mask[:top_h, :] = _top_border_flood_fill(cand)
    return sky_mask, far_mask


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


def smooth_depth_mask(depth: np.ndarray, rel_tol: float = DEPTH_JUMP_REL_TOL) -> np.ndarray:
    """Return pixels with positive depth that have no abrupt jump to 4-connected neighbors."""
    d = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(d) & (d > 0.0)
    smooth = valid.copy()
    if d.shape[0] < 2 or d.shape[1] < 2:
        return smooth
    for axis, s0, s1 in (
        (0, slice(None, -1), slice(1, None)),
        (1, slice(None, -1), slice(1, None)),
    ):
        a = d[s0, :] if axis == 0 else d[:, s0]
        b = d[s1, :] if axis == 0 else d[:, s1]
        va = valid[s0, :] if axis == 0 else valid[:, s0]
        vb = valid[s1, :] if axis == 0 else valid[:, s1]
        both = va & vb
        rel_diff = np.zeros_like(a)
        rel_diff[both] = np.abs(a[both] - b[both]) / np.maximum(np.minimum(a[both], b[both]), 1e-6)
        ok = ~both | (rel_diff <= rel_tol)
        if axis == 0:
            smooth[s0, :] &= ok
            smooth[s1, :] &= ok
        else:
            smooth[:, s0] &= ok
            smooth[:, s1] &= ok
    return smooth


def fit_similarity_ransac(
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    inlier_threshold: float = MAX_MEDIAN_ERROR,
) -> np.ndarray:
    """Estimate Sim(3) via deterministic 4-point RANSAC followed by inlier IRLS refinement."""
    if len(source) < 16:
        return fit_similarity(source, target, weights)

    rng = np.random.default_rng(0)
    if len(source) > RANSAC_MAX_SAMPLES:
        idx = rng.choice(len(source), size=RANSAC_MAX_SAMPLES, replace=False)
        sub_src, sub_dst, sub_w = source[idx], target[idx], weights[idx]
    else:
        sub_src, sub_dst, sub_w = source, target, weights

    spread = float(np.median(np.linalg.norm(sub_dst - np.median(sub_dst, axis=0), axis=1)))
    if not np.isfinite(spread) or spread <= 1e-12:
        raise ValueError('degenerate target spread')

    best_score = -1.0
    best_transform = None
    n_sub = len(sub_src)
    for _ in range(RANSAC_TRIALS):
        sample = rng.choice(n_sub, size=4, replace=False)
        try:
            candidate = fit_similarity(sub_src[sample], sub_dst[sample], sub_w[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue
        scale = float(np.cbrt(np.linalg.det(candidate[:3, :3])))
        if not (MIN_RELATIVE_SCALE <= scale <= MAX_RELATIVE_SCALE):
            continue
        err = np.linalg.norm(sub_src @ candidate[:3, :3].T + candidate[:3, 3] - sub_dst, axis=1) / spread
        score = float(sub_w[err <= inlier_threshold].sum())
        if score > best_score:
            best_score = score
            best_transform = candidate

    if best_transform is None:
        transform = fit_similarity(source, target, weights)
    else:
        full_err = residuals(source, target, best_transform)
        inliers = full_err <= max(inlier_threshold * 1.5, 1e-6)
        if int(inliers.sum()) >= 16:
            transform = fit_similarity(source[inliers], target[inliers], weights[inliers])
        else:
            transform = best_transform

    for _ in range(3):
        error = residuals(source, target, transform)
        cutoff = max(float(np.median(error)) * 2.5, 1e-6)
        robust_w = np.minimum(1.0, cutoff / np.maximum(error, 1e-12))
        transform = fit_similarity(source, target, weights * robust_w)
    return transform


def correspondences(first, ia, second, ib, exclude_discontinuities=False):
    a, va, ca = points(first, ia)
    b, vb, cb = points(second, ib)
    if a.shape != b.shape:
        raise ValueError('shared image dimensions differ')
    if 'image' in first and 'image' in second and not np.array_equal(first['image'][ia], second['image'][ib]):
        raise ValueError('processed shared images differ')
    valid = va & vb
    if exclude_discontinuities:
        smooth = valid & smooth_depth_mask(first['depth'][ia]) & smooth_depth_mask(second['depth'][ib])
        if int(smooth.sum()) >= MIN_POINTS:
            valid = smooth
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


def align_pair(first, second, shared, max_median_error=MAX_MEDIAN_ERROR, max_p90_error=MAX_P90_ERROR, robust=False):
    if len(shared) < 2:
        raise ValueError('at least two shared frames are required for independent checking')
    if robust:
        fit_srcs, fit_dsts, fit_ws = [], [], []
        for ia, ib, _ in shared[:-1]:
            try:
                src, dst, w, _ = correspondences(first, ia, second, ib, exclude_discontinuities=True)
            except ValueError:
                continue
            fit_srcs.append(src)
            fit_dsts.append(dst)
            fit_ws.append(w)
        if not fit_srcs:
            raise ValueError('insufficient shared support across fitting frames')
        transform = fit_similarity_ransac(
            np.concatenate(fit_srcs),
            np.concatenate(fit_dsts),
            np.concatenate(fit_ws),
            inlier_threshold=max_median_error,
        )
    else:
        source, target, weights, _ = correspondences(first, shared[0][0], second, shared[0][1])
        transform = fit_similarity(source, target, weights)
        for _ in range(5):
            error = residuals(source, target, transform)
            cutoff = max(float(np.median(error)) * 2.5, 1e-6)
            robust_w = np.minimum(1, cutoff / np.maximum(error, 1e-12))
            transform = fit_similarity(source, target, weights * robust_w)

    rel_scale = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    diagnostics = []
    for ia, ib, image in shared:
        src, dst, _, pixels = correspondences(first, ia, second, ib)
        before = residuals(src, dst, np.eye(4))
        error = residuals(src, dst, transform)
        ea, eb = first['extrinsics'][ia], second['extrinsics'][ib]
        ca, cb = -ea[:, :3].T @ ea[:, 3], -eb[:, :3].T @ eb[:, 3]
        rotation = transform[:3, :3] / rel_scale
        angle = np.arccos(np.clip((np.trace(ea[:, :3] @ rotation @ eb[:, :3].T) - 1) / 2, -1, 1))
        entry = {
            'image': image, 'support': len(src), 'pixels': pixels,
            'camera_center_distance': float(np.linalg.norm(transform[:3, :3] @ cb + transform[:3, 3] - ca)),
            'camera_rotation_error_degrees': float(np.degrees(angle)),
            'median_normalized_error_before': float(np.median(before)),
            'p90_normalized_error_before': float(np.percentile(before, 90)),
            'median_normalized_error': float(np.median(error)),
            'p90_normalized_error': float(np.percentile(error, 90)),
        }
        if robust:
            entry['p80_normalized_error'] = float(np.percentile(error, 80))
            entry['inlier_ratio'] = float(np.mean(error <= INLIER_NORMALIZED_TOL))
        diagnostics.append(entry)

    if not robust:
        accepted = all(
            d['median_normalized_error'] <= max_median_error
            and d['p90_normalized_error'] <= max_p90_error
            for d in diagnostics
        )
    else:
        mean_median = float(np.mean([d['median_normalized_error'] for d in diagnostics]))
        accepted = (
            (MIN_RELATIVE_SCALE <= rel_scale <= MAX_RELATIVE_SCALE)
            and (mean_median <= max_median_error)
            and all(
                d['camera_rotation_error_degrees'] <= MAX_ROTATION_ERROR_DEG
                and (
                    (d['median_normalized_error'] <= max_median_error and d['p90_normalized_error'] <= max_p90_error)
                    or (
                        d['inlier_ratio'] >= MIN_INLIER_RATIO
                        and d['median_normalized_error'] <= 1.2 * max_median_error
                        and d['p80_normalized_error'] <= max_p90_error
                        and d['p90_normalized_error'] <= 1.5 * max_p90_error
                    )
                )
                for d in diagnostics
            )
        )
    return transform, diagnostics, accepted


def load_window(run_dir, entry, max_depth_factor=None, mask_sky=False, masks_dir=None, mask_kind='align_exclude'):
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
    far_masked = 0
    sky_masked = 0
    dynamic_masked = 0
    if masks_dir is not None or max_depth_factor is not None or mask_sky:
        filtered_depth = depth.astype(np.float32, copy=True)
        for i in range(n):
            raw_valid = np.isfinite(filtered_depth[i]) & (filtered_depth[i] > 0) & np.isfinite(result['conf'][i]) & (result['conf'][i] > 0)
            if masks_dir is not None:
                raw_count = int(raw_valid.sum())
                if raw_count < MIN_POINTS or raw_count / raw_valid.size < MIN_COVERAGE:
                    raise ValueError(f'insufficient support in frame {i}: {raw_count}/{raw_valid.size}')
                dyn_mask = load_frame_mask(Path(masks_dir), images[i], mask_kind, filtered_depth[i].shape)
                dynamic_masked += int((dyn_mask & raw_valid).sum())
                filtered_depth[i][dyn_mask] = 0.0
            if max_depth_factor is not None or mask_sky:
                sky_mask, far_mask = sky_and_far_mask(
                    filtered_depth[i],
                    result['image'][i],
                    max_depth_factor=max_depth_factor,
                    mask_sky=mask_sky,
                )
                sky_masked += int(sky_mask.sum())
                far_masked += int(far_mask.sum())
                filtered_depth[i][sky_mask | far_mask] = 0.0
        result['depth'] = filtered_depth
    result['masked_far_pixels'] = far_masked
    result['masked_sky_pixels'] = sky_masked
    result['masked_dynamic_pixels'] = dynamic_masked
    if masks_dir is None:
        for i in range(n):
            _, valid, _ = points(result, i)
            count = int(valid.sum())
            if count < MIN_POINTS or count / valid.size < MIN_COVERAGE:
                raise ValueError(f'insufficient support in frame {i}: {count}/{valid.size}')
    return result


def align_run(run_dir, max_median_error=MAX_MEDIAN_ERROR, max_p90_error=MAX_P90_ERROR,
              max_depth_factor=None, mask_sky=False, robust=False, masks_dir=None,
              optimize_graph=False):
    start = time.perf_counter()
    manifest = json.loads((run_dir / 'run.json').read_text())
    entries = manifest.get('windows', manifest.get('pairs', []))
    thresholds = {'minimum_points': MIN_POINTS, 'minimum_coverage': MIN_COVERAGE,
                  'maximum_median_normalized_error': max_median_error,
                  'maximum_p90_normalized_error': max_p90_error}
    if max_depth_factor is not None:
        thresholds['maximum_depth_median_factor'] = float(max_depth_factor)
    if mask_sky:
        thresholds['sky_mask'] = 'top_connected_bright_low_chroma_far'
    if robust:
        thresholds['alignment_mode'] = 'robust'
    if optimize_graph:
        thresholds['pose_graph_optimization'] = True
    if masks_dir is not None:
        thresholds['dynamic_mask'] = True
        thresholds['masks_dir'] = str(Path(masks_dir).resolve())
    report = {'conventions': {'depth': 'camera axial Z, relative scale',
                              'extrinsics': 'world-to-camera [R|t]',
                              'transform': 'window coordinates to first window coordinates',
                              'evidence': 'same-pixel RGB-derived predictions; held-out frame is internal consistency, not accuracy'},
              'thresholds': thresholds, 'windows': []}

    if not robust:
        previous = None
        common = np.eye(4)
        for i, entry in enumerate(entries):
            item = {'index': i, 'images': entry['images'], 'status': 'rejected'}
            try:
                source = run_dir / Path(entry['output']).name / 'exports/mini_npz/results.npz'
                item['prediction_sha256'] = prediction_hash(source)
                window = load_window(run_dir, entry, max_depth_factor=max_depth_factor, mask_sky=mask_sky, masks_dir=masks_dir)
                if max_depth_factor is not None or mask_sky:
                    item['masked_far_pixels'] = int(window.get('masked_far_pixels', 0))
                    item['masked_sky_pixels'] = int(window.get('masked_sky_pixels', 0))
                if masks_dir is not None:
                    item['masked_dynamic_pixels'] = int(window.get('masked_dynamic_pixels', 0))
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
    else:
        class _WindowCache:
            def __init__(self, maxsize: int = 8):
                self._cache: OrderedDict[int, dict] = OrderedDict()
                self._maxsize = maxsize

            def get(self, idx: int) -> dict | None:
                if idx in self._cache:
                    self._cache.move_to_end(idx)
                    return self._cache[idx]
                if valid_flags[idx] is False:
                    return None
                win = load_window(
                    run_dir,
                    entries[idx],
                    max_depth_factor=max_depth_factor,
                    mask_sky=mask_sky,
                    masks_dir=masks_dir,
                )
                self._cache[idx] = win
                if len(self._cache) > self._maxsize:
                    self._cache.popitem(last=False)
                return win

        if optimize_graph:
            try:
                from pose_graph_da3 import (
                    compute_window_descriptor,
                    estimate_feature_sim3,
                    estimate_window_ground_height,
                    find_loop_candidates,
                    optimize_sim3_pose_graph,
                )
            except ImportError:
                from scripts.pose_graph_da3 import (
                    compute_window_descriptor,
                    estimate_feature_sim3,
                    estimate_window_ground_height,
                    find_loop_candidates,
                    optimize_sim3_pose_graph,
                )

        valid_flags: list[bool] = []
        base_items: list[dict] = []
        cache = _WindowCache(maxsize=8)
        for i, entry in enumerate(entries):
            item = {'index': i, 'images': entry['images'], 'status': 'rejected'}
            ok = False
            try:
                source = run_dir / Path(entry['output']).name / 'exports/mini_npz/results.npz'
                item['prediction_sha256'] = prediction_hash(source)
                win = load_window(run_dir, entry, max_depth_factor=max_depth_factor, mask_sky=mask_sky, masks_dir=masks_dir)
                if max_depth_factor is not None or mask_sky:
                    item['masked_far_pixels'] = int(win.get('masked_far_pixels', 0))
                    item['masked_sky_pixels'] = int(win.get('masked_sky_pixels', 0))
                if masks_dir is not None:
                    item['masked_dynamic_pixels'] = int(win.get('masked_dynamic_pixels', 0))
                cache._cache[i] = win
                if len(cache._cache) > cache._maxsize:
                    cache._cache.popitem(last=False)
                ok = True
            except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
                item['reason'] = str(error)
            valid_flags.append(ok)
            base_items.append(item)

        segments: list[dict] = []
        cur: dict | None = None
        rejected_info: dict[int, dict] = {}
        i = 0
        while i < len(entries):
            if not valid_flags[i]:
                if cur is not None:
                    segments.append(cur)
                    cur = None
                i += 1
                continue
            if cur is None:
                cur = {
                    'root': i,
                    'windows': [i],
                    'transforms_to_root': {i: np.eye(4)},
                    'overlaps': {},
                    'rel_transforms': {},
                    'bridged_from': {},
                    'feature_bridged_from': {},
                    'feature_bridges': {},
                    'unique_images': set(entries[i]['images']),
                }
                i += 1
                continue

            prev_idx = cur['windows'][-1]
            shared = [
                (j, entries[i]['images'].index(image), image)
                for j, image in enumerate(entries[prev_idx]['images'])
                if image in entries[i]['images']
            ]
            accepted = False
            info: dict = {}
            try:
                if len(shared) < 2:
                    raise ValueError('at least two shared frames are required for independent checking')
                relative, diagnostics, accepted = align_pair(
                    cache.get(prev_idx), cache.get(i), shared,
                    max_median_error, max_p90_error, robust=True,
                )
                info['overlap'] = diagnostics
                info['relative_transform'] = relative.tolist()
                if not accepted:
                    info['reason'] = 'overlap residual threshold exceeded'
            except (ValueError, np.linalg.LinAlgError) as error:
                info['reason'] = str(error)

            if accepted:
                cur['windows'].append(i)
                cur['transforms_to_root'][i] = cur['transforms_to_root'][prev_idx] @ relative
                cur['overlaps'][i] = info['overlap']
                cur['rel_transforms'][i] = relative
                if prev_idx < i - 1:
                    cur['bridged_from'][i] = prev_idx
                cur['unique_images'].update(entries[i]['images'])
                i += 1
                continue

            rejected_info[i] = info
            bridged = False
            if i + 1 < len(entries) and valid_flags[i + 1]:
                shared_bridge = [
                    (j, entries[i + 1]['images'].index(image), image)
                    for j, image in enumerate(entries[prev_idx]['images'])
                    if image in entries[i + 1]['images']
                ]
                if len(shared_bridge) >= 2:
                    try:
                        rel_b, diag_b, ok_b = align_pair(
                            cache.get(prev_idx), cache.get(i + 1), shared_bridge,
                            max_median_error, max_p90_error, robust=True,
                        )
                        if ok_b:
                            rejected_info[i]['reason'] = 'bridged over single failed window'
                            cur['windows'].append(i + 1)
                            cur['transforms_to_root'][i + 1] = cur['transforms_to_root'][prev_idx] @ rel_b
                            cur['overlaps'][i + 1] = diag_b
                            cur['rel_transforms'][i + 1] = rel_b
                            cur['bridged_from'][i + 1] = prev_idx
                            cur['unique_images'].update(entries[i + 1]['images'])
                            bridged = True
                            i += 2
                    except (ValueError, np.linalg.LinAlgError):
                        pass
                if not bridged and optimize_graph:
                    fb = estimate_feature_sim3(
                        cache.get(prev_idx),
                        cache.get(i + 1),
                        frame_pairs=[(-1, 0), (-2, 0), (-1, 1)],
                        min_inliers=25,
                    )
                    if fb is not None:
                        rel_fb, diag_fb = fb
                        rejected_info[i]['reason'] = 'feature-bridged over single failed window'
                        cur['windows'].append(i + 1)
                        cur['transforms_to_root'][i + 1] = cur['transforms_to_root'][prev_idx] @ rel_fb
                        cur['rel_transforms'][i + 1] = rel_fb
                        cur['feature_bridged_from'][i + 1] = prev_idx
                        cur['feature_bridges'][i + 1] = diag_fb
                        cur['unique_images'].update(entries[i + 1]['images'])
                        bridged = True
                        i += 2
            if not bridged:
                segments.append(cur)
                cur = {
                    'root': i,
                    'windows': [i],
                    'transforms_to_root': {i: np.eye(4)},
                    'overlaps': {},
                    'rel_transforms': {},
                    'bridged_from': {},
                    'feature_bridged_from': {},
                    'feature_bridges': {},
                    'unique_images': set(entries[i]['images']),
                }
                i += 1

        if cur is not None:
            segments.append(cur)

        best = max(segments, key=lambda s: (len(s['unique_images']), len(s['windows']), -s['root'])) if segments else None
        if best is not None and optimize_graph and len(best['windows']) >= 2:
            seg_wins = best['windows']
            pg_edges: list[dict] = []
            for k in range(1, len(seg_wins)):
                dst_w = seg_wins[k]
                src_w = seg_wins[k - 1]
                kind = 'feature_bridge' if dst_w in best['feature_bridged_from'] else 'sequential'
                weight = 0.85 if kind == 'feature_bridge' else 1.0
                pg_edges.append({
                    'src': src_w,
                    'dst': dst_w,
                    'transform': best['rel_transforms'][dst_w],
                    'weight': weight,
                    'kind': kind,
                })
            for k in range(len(seg_wins) - 2):
                wa, wb = seg_wins[k], seg_wins[k + 2]
                s2 = estimate_feature_sim3(
                    cache.get(wa),
                    cache.get(wb),
                    frame_pairs=[(-1, 0), (-2, 1)],
                    min_inliers=25,
                )
                if s2 is not None:
                    pg_edges.append({
                        'src': wa,
                        'dst': wb,
                        'transform': s2[0],
                        'weight': 0.6,
                        'kind': 'skip2',
                    })
            descriptors = {w_id: compute_window_descriptor(cache.get(w_id)) for w_id in seg_wins}
            for wa, wb, _ in find_loop_candidates(descriptors, min_window_gap=5, min_cosine=0.82, max_per_window=3):
                lc = estimate_feature_sim3(
                    cache.get(wa),
                    cache.get(wb),
                    frame_pairs=[(2, 2), (4, 4), (5, 3)],
                    min_inliers=40,
                    require_two_frame_reproj=True,
                )
                if lc is not None:
                    pg_edges.append({
                        'src': wa,
                        'dst': wb,
                        'transform': lc[0],
                        'weight': 1.2,
                        'kind': 'loop',
                    })
            ground_heights = {}
            for w_id in seg_wins:
                gh = estimate_window_ground_height(cache.get(w_id))
                if gh is not None:
                    ground_heights[w_id] = gh
            opt_transforms, pg_stats = optimize_sim3_pose_graph(
                node_ids=seg_wins,
                root_id=best['root'],
                init_transforms=best['transforms_to_root'],
                edges=pg_edges,
                ground_heights=ground_heights,
            )
            best['transforms_to_root'] = opt_transforms
            report['pose_graph'] = pg_stats

        accepted_set = set(best['windows']) if best is not None else set()
        for i, item in enumerate(base_items):
            if i in accepted_set:
                t_root = best['transforms_to_root'][i]
                item.update(
                    status='accepted',
                    transform_to_first=t_root.tolist(),
                    scale_to_first=float(np.cbrt(np.linalg.det(t_root[:3, :3]))),
                )
                if i in best['overlaps']:
                    item['overlap'] = best['overlaps'][i]
                if i in best['rel_transforms']:
                    item['relative_transform'] = best['rel_transforms'][i].tolist()
                if i in best['bridged_from']:
                    item['bridged_from'] = best['bridged_from'][i]
                if i in best['feature_bridged_from']:
                    item['feature_bridged_from'] = best['feature_bridged_from'][i]
                    item['feature_bridge'] = best['feature_bridges'][i]
            else:
                if i in rejected_info:
                    item.update(rejected_info[i])
                elif 'reason' not in item:
                    item['reason'] = 'outside selected longest connected segment'
            report['windows'].append(item)

        if best is not None:
            report['selected_segment'] = {
                'root_window': best['root'],
                'accepted_windows': best['windows'],
                'bridged_windows': {str(k): v for k, v in best['bridged_from'].items()},
                'feature_bridged_windows': {str(k): v for k, v in best['feature_bridged_from'].items()},
                'candidate_segments': len(segments),
            }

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
    parser.add_argument('--max-depth-factor', type=float, default=None,
                        help='Optional per-frame relative cutoff as a multiple of median positive depth')
    parser.add_argument('--mask-sky', action='store_true',
                        help='Exclude top-connected bright low-chroma far sky regions')
    parser.add_argument('--robust', action='store_true',
                        help='Use multi-frame RANSAC alignment with bridge and longest-segment recovery')
    parser.add_argument('--masks-dir', type=Path, default=None,
                        help='Optional masks directory produced by mask_da3.py')
    parser.add_argument('--optimize-graph', action='store_true',
                        help='Run global Sim(3) pose-graph optimization with SIFT bridging and loop closure')
    args = parser.parse_args()
    if not (np.isfinite(args.max_median_error) and args.max_median_error > 0
            and np.isfinite(args.max_p90_error) and args.max_p90_error > 0):
        parser.error('Error thresholds must be finite and positive')
    if args.max_depth_factor is not None and (not np.isfinite(args.max_depth_factor) or args.max_depth_factor <= 1.0):
        parser.error('--max-depth-factor must be finite and greater than 1.0')
    report = align_run(
        args.run_dir,
        args.max_median_error,
        args.max_p90_error,
        max_depth_factor=args.max_depth_factor,
        mask_sky=args.mask_sky,
        robust=args.robust,
        masks_dir=args.masks_dir,
        optimize_graph=args.optimize_graph,
    )
    with args.output.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    return 0 if report['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
