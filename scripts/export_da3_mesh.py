"""Export a standalone gray triangle mesh GLB from accepted DA3 predictions."""

import argparse
import hashlib
import io
import json
import math
import os
import resource
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from scripts.align_da3 import sky_and_far_mask, smooth_depth_mask
    from scripts.mask_da3 import load_frame_mask
except ImportError:
    from align_da3 import sky_and_far_mask, smooth_depth_mask
    from mask_da3 import load_frame_mask

DISPLAY_BASIS_RDF_TO_YUP = np.diag([1.0, -1.0, -1.0])
DISPLAY_TRANSFORM_4X4 = np.diag([1.0, -1.0, -1.0, 1.0])
FROZEN_VOXEL_SIZE_OVER_D = 0.02 / 0.3791218250989914
FROZEN_SDF_TRUNC_VOXELS = 3.0
MIN_AUTO_VOXEL_SIZE = 0.005
MAX_AUTO_VOXEL_SIZE = 0.08


@dataclass(frozen=True)
class AcceptedFrameRecord:
    """Validated metadata for one unique accepted frame."""

    image: str
    window: int
    frame: int
    archive_path: Path
    prediction_sha256: str
    transform_to_first: np.ndarray
    scale_to_first: float
    source_index: int | None = None
    timestamp_seconds: float | None = None


@dataclass(frozen=True)
class AcceptedFrameData:
    """Per-frame processed arrays and mask counts ready for M2/M3."""

    record: AcceptedFrameRecord
    depth: np.ndarray
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    valid_pixels: int
    dropped_pixels: int
    conf: np.ndarray | None = None


@dataclass(frozen=True)
class GlobalCameraFrame:
    """Rigid camera pose and window similarity decomposition in global first-window units."""

    scale: float
    window_rotation: np.ndarray
    window_translation: np.ndarray
    window_camera_center: np.ndarray
    global_camera_center: np.ndarray
    global_rotation: np.ndarray
    global_translation: np.ndarray
    extrinsic: np.ndarray


@dataclass(frozen=True)
class TSDFIntegrationResult:
    """Sparse TSDF volume and integration statistics from M3."""

    volume: object
    voxel_length: float
    sdf_trunc: float
    depth_sampling_stride: int
    depth_scale: float
    min_scaled_depth: float
    max_scaled_depth: float
    depth_trunc: float
    integrated_frames: tuple[dict, ...]
    elapsed_seconds: float
    peak_process_rss_bytes: int
    open3d_version: str


@dataclass(frozen=True)
class ExtractedSurface:
    """Cleaned triangle surface in reconstruction RDF coordinates."""

    vertices_rdf: np.ndarray
    faces: np.ndarray
    normals_rdf: np.ndarray
    raw_vertex_count: int
    raw_triangle_count: int
    removed_floater_triangles: int = 0
    removed_floater_clusters: int = 0


@dataclass(frozen=True)
class PlanarRegularizationResult:
    """Bounded local RANSAC planar patch regularization output and diagnostics (U3)."""

    surface: ExtractedSurface
    candidate_patches: int
    accepted_patches: int
    moved_vertices: int
    protected_boundary_vertices: int
    protected_junction_vertices: int
    max_vertex_displacement: float
    median_planar_residual_before_voxels: float
    median_planar_residual_after_voxels: float
    patches: tuple[dict, ...]
    ground_plane_rdf: dict | None = None


@dataclass(frozen=True)
class AcceptedRunPlan:
    """Validated manifest summary and unique accepted frame plan for a run."""

    run_dir: Path
    input_dir: Path
    fusion_dir: Path
    run_id: str
    records: tuple[AcceptedFrameRecord, ...]
    skipped_windows: tuple[dict, ...]
    accepted_windows: int
    total_windows: int
    accepted_frames: int
    total_frames: int
    partial: bool
    last_accepted_timestamp_seconds: float | None = None
    source_end_timestamp_seconds: float | None = None
    max_depth_median_factor: float | None = None
    mask_sky: bool = False
    masks_dir: Path | None = None


def prediction_hash(path: Path) -> str:
    """Return the SHA-256 hex digest of a prediction archive."""
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def validate_parameters(voxel_size: float, sdf_trunc: float, output_dir: Path | None) -> None:
    """Validate voxel size, truncation band, and non-existing/empty output directory."""
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('voxel_size must be finite and positive')
    if not math.isfinite(sdf_trunc) or sdf_trunc <= 0:
        raise ValueError('sdf_trunc must be finite and positive')
    if sdf_trunc < 2.0 * voxel_size:
        raise ValueError('sdf_trunc must span multiple voxels (>= 2 * voxel_size)')
    if output_dir is not None and output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f'output path exists and is not a directory: {output_dir}')
        if (output_dir / 'map.glb').exists() or (output_dir / 'mesh-report.json').exists():
            raise FileExistsError(f'output directory already contains exported artifacts: {output_dir}')
        unexpected = [p.name for p in output_dir.iterdir() if p.name != 'evidence']
        if unexpected:
            raise FileExistsError(f'output directory already exists and is not empty: {output_dir}')


def _validate_similarity_transform(raw_transform: object, window_index: int) -> tuple[np.ndarray, float]:
    transform = np.asarray(raw_transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f'invalid transform_to_first shape or non-finite values for window {window_index}')
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f'invalid homogeneous row in transform_to_first for window {window_index}')
    linear = transform[:3, :3]
    det = float(np.linalg.det(linear))
    if not math.isfinite(det) or det <= 0.0:
        raise ValueError(f'non-positive similarity determinant for window {window_index}')
    scale = float(np.cbrt(det))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f'invalid similarity scale for window {window_index}')
    rotation = linear / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3):
        raise ValueError(f'invalid similarity rotation for window {window_index}')
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3):
        raise ValueError(f'reflected similarity rotation for window {window_index}')
    return transform, scale


def _resolve_run_paths(run_dir: Path) -> tuple[Path, Path, Path, Path, Path | None]:
    if (run_dir / 'input' / 'run.json').is_file():
        input_dir = run_dir / 'input'
    elif (run_dir / 'run.json').is_file():
        input_dir = run_dir
    else:
        raise FileNotFoundError(f'missing run.json under {run_dir} or {run_dir / "input"}')
    alignment_path = run_dir / 'alignment.json'
    fusion_dir = run_dir / 'fusion'
    summary_path = fusion_dir / 'summary.json'
    if not alignment_path.is_file():
        raise FileNotFoundError(f'missing alignment.json: {alignment_path}')
    if not summary_path.is_file():
        raise FileNotFoundError(f'missing fusion/summary.json: {summary_path}')
    frames_json = run_dir / 'frames.json'
    return input_dir, alignment_path, fusion_dir, summary_path, (frames_json if frames_json.is_file() else None)


def _resolve_window_archive(input_dir: Path, entry: dict, window_index: int) -> Path:
    output_ref = entry.get('output')
    if not isinstance(output_ref, str) or not output_ref:
        raise ValueError(f'missing output reference for window {window_index}')
    window_name = Path(output_ref).name
    if not window_name or window_name in ('.', '..'):
        raise ValueError(f'ambiguous window output path for window {window_index}: {output_ref}')
    archive = input_dir / window_name / 'exports' / 'mini_npz' / 'results.npz'
    if not archive.is_file():
        raise FileNotFoundError(f'missing prediction archive for accepted window {window_index}: {archive}')
    return archive


def read_accepted_frames(run_dir: Path, run_id: str | None = None) -> AcceptedRunPlan:
    """Validate manifests and build the contiguous unique accepted-frame plan."""
    run_dir = Path(run_dir)
    input_dir, alignment_path, fusion_dir, summary_path, frames_json_path = _resolve_run_paths(run_dir)

    manifest = json.loads((input_dir / 'run.json').read_text())
    alignment = json.loads(alignment_path.read_text())
    summary = json.loads(summary_path.read_text())

    fusion_run_json = fusion_dir / 'run.json'
    if fusion_run_json.is_file() and json.loads(fusion_run_json.read_text()) != manifest:
        raise ValueError('fusion/run.json disagrees with input/run.json')
    fusion_align_json = fusion_dir / 'alignment.json'
    if fusion_align_json.is_file() and json.loads(fusion_align_json.read_text()) != alignment:
        raise ValueError('fusion/alignment.json disagrees with alignment.json')

    entries = manifest.get('windows', manifest.get('pairs', []))
    align_windows = alignment.get('windows', [])
    if not entries:
        raise ValueError('manifest has no windows')
    if len(entries) != len(align_windows):
        raise ValueError('alignment report and manifest window counts differ')

    seen_images: set[str] = set()
    all_source_images: list[str] = []
    all_source_set: set[str] = set()
    expected_records: list[AcceptedFrameRecord] = []
    skipped_windows: list[dict] = []
    accepted_windows = 0
    prefix_ended = False
    window_hashes: dict[int, str] = {}
    selected_segment = alignment.get('selected_segment')
    if selected_segment is not None:
        if not isinstance(selected_segment, dict):
            raise ValueError('selected_segment must be an object')
        expected_accepted = selected_segment.get('accepted_windows')
        if (not isinstance(expected_accepted, list) or not expected_accepted
                or not all(isinstance(idx, int) for idx in expected_accepted)
                or any(expected_accepted[k] >= expected_accepted[k + 1] for k in range(len(expected_accepted) - 1))):
            raise ValueError('selected_segment.accepted_windows must be a strictly increasing nonempty list')
        if expected_accepted[0] != selected_segment.get('root_window'):
            raise ValueError('selected_segment.root_window disagrees with first accepted window')
        actual_accepted = [w.get('index') for w in align_windows if w.get('status') == 'accepted']
        if actual_accepted != expected_accepted:
            raise ValueError('selected_segment.accepted_windows disagrees with accepted windows in alignment.json')
        for k in range(1, len(expected_accepted)):
            prev_w, curr_w = expected_accepted[k - 1], expected_accepted[k]
            is_feature_bridged = (
                align_windows[curr_w].get('feature_bridged_from') == prev_w
                and isinstance(align_windows[curr_w].get('feature_bridge'), dict)
            )
            if not is_feature_bridged:
                shared_imgs = set(entries[prev_w]['images']) & set(entries[curr_w]['images'])
                if len(shared_imgs) < 2:
                    raise ValueError(f'selected_segment windows {prev_w} and {curr_w} share fewer than 2 images')
                if curr_w > prev_w + 1 and align_windows[curr_w].get('bridged_from') != prev_w:
                    raise ValueError(f'accepted window {curr_w} missing bridged_from={prev_w} after gap')
        accepted_segment_set = set(expected_accepted)
    else:
        accepted_segment_set = None

    for index, (entry, align_item) in enumerate(zip(entries, align_windows)):
        images = entry.get('images')
        if not isinstance(images, list) or not images or not all(isinstance(img, str) and img for img in images):
            raise ValueError(f'window {index} images must be a nonempty list of strings')
        if len(set(images)) != len(images):
            raise ValueError(f'duplicate images in window {index} manifest')
        if align_item.get('index') != index or align_item.get('images') != images:
            raise ValueError(f'alignment window {index} disagrees with run.json')

        for img in images:
            if img not in all_source_set:
                all_source_set.add(img)
                all_source_images.append(img)

        status = align_item.get('status')
        if status == 'accepted':
            if accepted_segment_set is None and prefix_ended:
                raise ValueError(f'non-contiguous accepted window prefix at window {index}')
            if 'transform_to_first' not in align_item:
                raise ValueError(f'accepted window {index} is missing transform_to_first')
            transform, scale = _validate_similarity_transform(align_item['transform_to_first'], index)
            if selected_segment is not None and index == selected_segment.get('root_window'):
                if not np.allclose(transform, np.eye(4), atol=1e-6):
                    raise ValueError(f'root window {index} transform_to_first must be identity')
            if 'scale_to_first' in align_item and not np.isclose(align_item['scale_to_first'], scale, rtol=1e-4, atol=1e-6):
                raise ValueError(f'scale_to_first disagrees with transform determinant for window {index}')
            archive = _resolve_window_archive(input_dir, entry, index)
            expected_sha = align_item.get('prediction_sha256')
            if not isinstance(expected_sha, str) or not expected_sha:
                raise ValueError(f'accepted window {index} is missing prediction_sha256')
            actual_sha = prediction_hash(archive)
            if actual_sha != expected_sha:
                raise ValueError(f'prediction hash mismatch for window {index}: {archive}')
            window_hashes[index] = actual_sha
            accepted_windows += 1

            for frame_idx, image_id in enumerate(images):
                if image_id in seen_images:
                    continue
                seen_images.add(image_id)
                expected_records.append(AcceptedFrameRecord(
                    image=image_id,
                    window=index,
                    frame=frame_idx,
                    archive_path=archive,
                    prediction_sha256=actual_sha,
                    transform_to_first=transform,
                    scale_to_first=scale,
                ))
        else:
            prefix_ended = True
            skipped_windows.append({
                'index': index,
                'status': status,
                'reason': align_item.get('reason', 'missing accepted transform'),
            })

    if not expected_records:
        raise ValueError('zero accepted frames in contiguous prefix')

    summary_skipped = summary.get('skipped_windows', [])
    if summary_skipped != skipped_windows:
        raise ValueError('fusion/summary.json skipped_windows disagrees with alignment.json')

    summary_frames = summary.get('frames')
    if not isinstance(summary_frames, list) or len(summary_frames) != len(expected_records):
        raise ValueError('fusion/summary.json frame count disagrees with expected accepted unique frames')

    for expected, actual in zip(expected_records, summary_frames):
        if (actual.get('image') != expected.image
                or actual.get('window') != expected.window
                or actual.get('frame') != expected.frame
                or actual.get('prediction_sha256') != expected.prediction_sha256):
            raise ValueError(f"fusion/summary.json frame mismatch for image {expected.image}")
        prediction_ref = actual.get('prediction')
        if prediction_ref is not None:
            pred_path = Path(prediction_ref)
            expected_window_name = expected.archive_path.parents[2].name
            if len(pred_path.parents) < 3 or pred_path.parents[2].name != expected_window_name:
                raise ValueError(f"ambiguous or mismatched prediction path in summary.json for {expected.image}")

    last_accepted_ts = None
    source_end_ts = None
    if frames_json_path is not None:
        frames_data = json.loads(frames_json_path.read_text())
        raw_frames = frames_data.get('frames', [])
        video_frames = {frame['image']: frame for frame in raw_frames}
        if len(video_frames) != len(raw_frames) or set(video_frames.keys()) != all_source_set:
            raise ValueError('frames.json does not match reconstruction source images')
        updated_records = []
        for rec in expected_records:
            meta = video_frames[rec.image]
            updated_records.append(AcceptedFrameRecord(
                image=rec.image,
                window=rec.window,
                frame=rec.frame,
                archive_path=rec.archive_path,
                prediction_sha256=rec.prediction_sha256,
                transform_to_first=rec.transform_to_first,
                scale_to_first=rec.scale_to_first,
                source_index=int(meta['source_index']),
                timestamp_seconds=float(meta['timestamp_seconds']),
            ))
        expected_records = updated_records
        last_accepted_ts = expected_records[-1].timestamp_seconds
        source_end_ts = float(frames_data['duration_seconds'])

    resolved_run_id = run_id or run_dir.name
    total_windows = len(entries)
    total_frames = len(all_source_images)
    accepted_frames = len(expected_records)
    partial = accepted_windows < total_windows or accepted_frames < total_frames
    thresholds = alignment.get('thresholds', {})
    raw_factor = thresholds.get('maximum_depth_median_factor')
    max_depth_median_factor = float(raw_factor) if raw_factor is not None else None
    mask_sky = bool(thresholds.get('sky_mask'))
    masks_dir: Path | None = None
    if thresholds.get('dynamic_mask'):
        for cand in (run_dir / 'masks', Path(thresholds.get('masks_dir', ''))):
            if cand and (cand / 'masks.json').is_file():
                masks_dir = cand
                break
        if masks_dir is None:
            raise FileNotFoundError('dynamic_mask enabled in alignment.json but masks/masks.json not found')

    return AcceptedRunPlan(
        run_dir=run_dir,
        input_dir=input_dir,
        fusion_dir=fusion_dir,
        run_id=resolved_run_id,
        records=tuple(expected_records),
        skipped_windows=tuple(skipped_windows),
        accepted_windows=accepted_windows,
        total_windows=total_windows,
        accepted_frames=accepted_frames,
        total_frames=total_frames,
        partial=partial,
        last_accepted_timestamp_seconds=last_accepted_ts,
        source_end_timestamp_seconds=source_end_ts,
        max_depth_median_factor=max_depth_median_factor,
        mask_sky=mask_sky,
        masks_dir=masks_dir,
    )


def _validate_frame_calibration_and_extrinsics(
    k: np.ndarray,
    ext: np.ndarray,
    image_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    k64 = np.asarray(k, dtype=np.float64)
    ext64 = np.asarray(ext, dtype=np.float64)
    if k64.shape != (3, 3) or not np.isfinite(k64).all():
        raise ValueError(f'invalid or non-finite intrinsics for {image_id}')
    if k64[0, 0] <= 0 or k64[1, 1] <= 0:
        raise ValueError(f'non-positive focal lengths for {image_id}')
    if abs(k64[0, 1]) > 1e-6 or abs(k64[1, 0]) > 1e-6:
        raise ValueError(f'non-zero intrinsic skew unsupported for {image_id}')
    if not np.allclose(k64[2], [0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f'invalid intrinsic bottom row for {image_id}')

    if ext64.shape != (3, 4) or not np.isfinite(ext64).all():
        raise ValueError(f'invalid or non-finite extrinsics for {image_id}')
    rot = ext64[:, :3]
    if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-3):
        raise ValueError(f'invalid extrinsic rotation for {image_id}')
    return k64, ext64


def iter_accepted_frames(plan: AcceptedRunPlan):
    """Yield AcceptedFrameData one window at a time, validating arrays and depth masks."""
    window_groups: dict[int, list[AcceptedFrameRecord]] = {}
    window_order: list[int] = []
    for record in plan.records:
        if record.window not in window_groups:
            window_groups[record.window] = []
            window_order.append(record.window)
        window_groups[record.window].append(record)

    manifest = json.loads((plan.input_dir / 'run.json').read_text())
    entries = manifest.get('windows', manifest.get('pairs', []))

    for window_idx in window_order:
        group = window_groups[window_idx]
        archive_path = group[0].archive_path
        expected_n = len(entries[window_idx]['images'])
        with np.load(archive_path, allow_pickle=False) as data:
            for key in ('depth', 'conf', 'intrinsics', 'extrinsics', 'image'):
                if key not in data:
                    raise ValueError(f'missing key {key!r} in {archive_path}')
            depth_all = data['depth']
            conf_all = data['conf']
            intrinsics_all = data['intrinsics']
            extrinsics_all = data['extrinsics']
            image_all = data['image']

            if depth_all.ndim != 3 or depth_all.shape[0] != expected_n:
                raise ValueError(f'unexpected depth shape {depth_all.shape} in {archive_path}')
            height, width = depth_all.shape[1], depth_all.shape[2]
            if height <= 0 or width <= 0:
                raise ValueError(f'empty depth dimensions in {archive_path}')
            if (conf_all.shape != depth_all.shape
                    or intrinsics_all.shape != (expected_n, 3, 3)
                    or extrinsics_all.shape != (expected_n, 3, 4)
                    or image_all.shape != (expected_n, height, width, 3)):
                raise ValueError(f'window array shapes do not match manifest in {archive_path}')

            for record in group:
                f_idx = record.frame
                k64, ext64 = _validate_frame_calibration_and_extrinsics(
                    intrinsics_all[f_idx], extrinsics_all[f_idx], record.image
                )
                raw_depth = depth_all[f_idx]
                raw_conf = conf_all[f_idx]
                raw_valid = np.isfinite(raw_depth) & (raw_depth > 0) & np.isfinite(raw_conf) & (raw_conf > 0)
                if not raw_valid.any():
                    raise ValueError(f'accepted frame has no usable depth: {record.image}')
                work_depth = np.where(raw_valid, raw_depth, 0.0).astype(np.float32, copy=True)
                if plan.masks_dir is not None:
                    dyn_m = load_frame_mask(plan.masks_dir, record.image, 'fusion_exclude', raw_depth.shape)
                    work_depth[dyn_m] = 0.0
                if plan.max_depth_median_factor is not None or plan.mask_sky:
                    sky_m, far_m = sky_and_far_mask(
                        work_depth,
                        image_all[f_idx],
                        max_depth_factor=plan.max_depth_median_factor,
                        mask_sky=plan.mask_sky,
                    )
                    work_depth[sky_m | far_m] = 0.0
                valid = (work_depth > 0.0) & np.isfinite(raw_conf) & (raw_conf > 0.0)
                valid_count = int(valid.sum())
                total_count = int(valid.size)
                if valid_count == 0 and plan.masks_dir is None:
                    raise ValueError(f'accepted frame has no usable depth: {record.image}')
                masked_depth = np.where(valid, work_depth, 0.0).astype(np.float32, copy=True)
                yield AcceptedFrameData(
                    record=record,
                    depth=masked_depth,
                    intrinsics=k64,
                    extrinsics=ext64,
                    valid_pixels=valid_count,
                    dropped_pixels=total_count - valid_count,
                    conf=raw_conf.astype(np.float32, copy=False),
                )


def convert_sim3_camera(
    extrinsics: np.ndarray,
    transform_to_first: np.ndarray,
    recorded_scale: float | None = None,
) -> GlobalCameraFrame:
    """Convert raw world-to-camera extrinsics and Sim(3) window transform into a rigid global camera."""
    ext64 = np.asarray(extrinsics, dtype=np.float64)
    if ext64.shape != (3, 4) or not np.isfinite(ext64).all():
        raise ValueError('invalid or non-finite extrinsics')
    rot = ext64[:, :3]
    trans = ext64[:, 3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-3):
        raise ValueError('invalid or reflected camera extrinsic rotation')

    sim, scale = _validate_similarity_transform(transform_to_first, window_index=-1)
    if recorded_scale is not None and not np.isclose(recorded_scale, scale, rtol=1e-4, atol=1e-6):
        raise ValueError(f'recorded scale {recorded_scale} disagrees with transform determinant scale {scale}')

    q = sim[:3, :3] / scale
    b = sim[:3, 3]
    c_win = -rot.T @ trans
    c_glob = scale * (q @ c_win) + b
    r_glob = rot @ q.T
    if not np.allclose(r_glob.T @ r_glob, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(r_glob), 1.0, atol=1e-3):
        raise ValueError('composed global rotation is not a proper rotation')
    t_glob = -r_glob @ c_glob
    if not np.allclose(t_glob, scale * trans - r_glob @ b, atol=1e-6):
        raise ValueError('global translation consistency check failed')

    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = r_glob
    extrinsic[:3, 3] = t_glob

    return GlobalCameraFrame(
        scale=scale,
        window_rotation=q,
        window_translation=b,
        window_camera_center=c_win,
        global_camera_center=c_glob,
        global_rotation=r_glob,
        global_translation=t_glob,
        extrinsic=extrinsic,
    )


def scale_axial_depth(depth: np.ndarray, scale: float) -> np.ndarray:
    """Scale axial camera depth into global first-window units as contiguous float32."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError('scale must be finite and positive')
    depth_arr = np.asarray(depth, dtype=np.float64)
    scaled = np.where(depth_arr > 0.0, depth_arr * scale, 0.0)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def backproject_global_pixels(
    u: np.ndarray | float,
    v: np.ndarray | float,
    scaled_depth: np.ndarray | float,
    intrinsics: np.ndarray,
    camera: GlobalCameraFrame,
) -> np.ndarray:
    """Backproject integer pixel coordinates (u, v) and scaled depth to global XYZ coordinates."""
    k64 = np.asarray(intrinsics, dtype=np.float64)
    k_inv = np.linalg.inv(k64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    z_arr = np.asarray(scaled_depth, dtype=np.float64)
    scalar = u_arr.ndim == 0 and v_arr.ndim == 0 and z_arr.ndim == 0
    u_flat = np.atleast_1d(u_arr)
    v_flat = np.atleast_1d(v_arr)
    z_flat = np.atleast_1d(z_arr)
    pixels = np.stack((u_flat, v_flat, np.ones_like(u_flat)), axis=-1)
    cam_pts = (pixels @ k_inv.T) * z_flat[..., None]
    world_pts = cam_pts @ camera.global_rotation + camera.global_camera_center
    return world_pts[0] if scalar else world_pts


def verify_real_fusion_consistency(
    plan: AcceptedRunPlan,
    samples_per_window: int = 5,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict:
    """Compare global camera centers and backprojected pixels against saved fusion/frame_NNNN.npz."""
    if samples_per_window < 1:
        raise ValueError('samples_per_window must be at least 1')
    summary = json.loads((plan.fusion_dir / 'summary.json').read_text())
    summary_by_image = {item['image']: item for item in summary['frames']}

    first_in_window: dict[int, AcceptedFrameRecord] = {}
    for rec in plan.records:
        if rec.window not in first_in_window:
            first_in_window[rec.window] = rec

    target_images = {rec.image for rec in first_in_window.values()}
    checks = []
    max_xyz_residual = 0.0
    max_center_residual = 0.0

    for frame_data in iter_accepted_frames(plan):
        rec = frame_data.record
        if rec.image not in target_images:
            continue
        if frame_data.valid_pixels < samples_per_window:
            continue
        summary_item = summary_by_image[rec.image]
        fused_name = summary_item['data']
        if Path(fused_name).name != fused_name:
            raise ValueError(f'invalid fused filename in summary.json: {fused_name}')

        camera = convert_sim3_camera(frame_data.extrinsics, rec.transform_to_first, rec.scale_to_first)
        scaled_depth = scale_axial_depth(frame_data.depth, camera.scale)

        with np.load(plan.fusion_dir / fused_name, allow_pickle=False) as fused:
            saved_xyz = np.asarray(fused['xyz'], dtype=np.float64)
            pixel_index = np.asarray(fused['pixel_index'], dtype=np.int64)
            image_shape = tuple(int(x) for x in fused['image_shape'])
            saved_center = np.asarray(fused['camera_center'], dtype=np.float64)

        if image_shape != frame_data.depth.shape:
            raise ValueError(f'image_shape mismatch for {rec.image}: {image_shape} vs {frame_data.depth.shape}')
        if len(pixel_index) < samples_per_window:
            raise ValueError(f'fewer than {samples_per_window} saved valid pixels in {fused_name}')

        center_diff = float(np.max(np.abs(camera.global_camera_center - saved_center)))
        if not np.allclose(camera.global_camera_center, saved_center, atol=atol, rtol=rtol):
            raise ValueError(
                f'camera center mismatch for {rec.image} (window {rec.window}): max diff {center_diff:.6g}'
            )

        pick_rows = np.linspace(0, len(pixel_index) - 1, samples_per_window, dtype=int)
        chosen_pixels = pixel_index[pick_rows]
        v_coords, u_coords = np.divmod(chosen_pixels, image_shape[1])
        depths = scaled_depth[v_coords, u_coords]
        computed_xyz = backproject_global_pixels(u_coords, v_coords, depths, frame_data.intrinsics, camera)
        expected_xyz = saved_xyz[pick_rows]
        xyz_diff = float(np.max(np.abs(computed_xyz - expected_xyz)))
        if not np.allclose(computed_xyz, expected_xyz, atol=atol, rtol=rtol):
            raise ValueError(
                f'backprojected XYZ mismatch for {rec.image} (window {rec.window}): max diff {xyz_diff:.6g}'
            )

        max_xyz_residual = max(max_xyz_residual, xyz_diff)
        max_center_residual = max(max_center_residual, center_diff)
        checks.append({
            'window': rec.window,
            'frame': rec.frame,
            'image': Path(rec.image).name,
            'fused_file': fused_name,
            'scale': camera.scale,
            'sample_uv': [[int(u), int(v)] for u, v in zip(u_coords, v_coords)],
            'max_xyz_residual': xyz_diff,
            'max_center_residual': center_diff,
        })

    if len(checks) != len(first_in_window):
        raise ValueError(f'checked {len(checks)} windows, expected {len(first_in_window)}')

    return {
        'run_id': plan.run_id,
        'atol': atol,
        'rtol': rtol,
        'windows_checked': len(checks),
        'max_xyz_residual': max_xyz_residual,
        'max_center_residual': max_center_residual,
        'checks': checks,
    }


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == 'darwin' else peak * 1024)


def compute_scaled_depth_range(plan: AcceptedRunPlan) -> tuple[float, float]:
    """Measure global scaled depth range across all unique accepted frames one window at a time."""
    min_depth = math.inf
    max_depth = 0.0
    for frame_data in iter_accepted_frames(plan):
        scaled = scale_axial_depth(frame_data.depth, frame_data.record.scale_to_first)
        positive = scaled[scaled > 0.0]
        if positive.size == 0:
            continue
        min_depth = min(min_depth, float(positive.min()))
        max_depth = max(max_depth, float(positive.max()))
    if not math.isfinite(min_depth) or not math.isfinite(max_depth) or max_depth <= 0.0:
        raise ValueError('no positive scaled depth across accepted frames')
    return min_depth, max_depth


def compute_reference_depth(plan: AcceptedRunPlan) -> tuple[float, list[dict]]:
    """Compute reference depth D as the median of per-frame median scaled valid depths."""
    contributing: list[dict] = []
    for frame_data in iter_accepted_frames(plan):
        scaled = scale_axial_depth(frame_data.depth, frame_data.record.scale_to_first)
        positive = scaled[scaled > 0.0]
        if positive.size == 0:
            continue
        contributing.append({
            'image': frame_data.record.image,
            'window': int(frame_data.record.window),
            'timestamp_seconds': frame_data.record.timestamp_seconds,
            'scale_to_first': float(frame_data.record.scale_to_first),
            'valid_pixels': int(positive.size),
            'median_scaled_depth': float(np.median(positive)),
        })
    if not contributing:
        raise ValueError('no accepted frames to compute reference depth D')
    reference_depth_d = float(np.median([item['median_scaled_depth'] for item in contributing]))
    if not math.isfinite(reference_depth_d) or reference_depth_d <= 0.0:
        raise ValueError('computed reference depth D is not finite and positive')
    return reference_depth_d, contributing


def integrate_frame_into_tsdf(
    volume: object,
    scaled_depth: np.ndarray,
    intrinsics: np.ndarray,
    extrinsic: np.ndarray,
    depth_trunc: float,
    image_id: str = '',
    window_index: int = -1,
) -> int:
    """Integrate one scaled axial depth frame and rigid world-to-camera extrinsic into Open3D TSDF."""
    import open3d as o3d

    depth_f32 = np.ascontiguousarray(scaled_depth, dtype=np.float32)
    if depth_f32.ndim != 2 or depth_f32.shape[0] <= 0 or depth_f32.shape[1] <= 0:
        raise ValueError(f'invalid 2D scaled depth shape {depth_f32.shape} for {image_id} (window {window_index})')
    height, width = depth_f32.shape
    excluded_far = int((depth_f32 > float(depth_trunc)).sum())

    dummy_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    try:
        o3d_depth = o3d.geometry.Image(depth_f32)
        o3d_color = o3d.geometry.Image(dummy_rgb)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_color,
            o3d_depth,
            depth_scale=1.0,
            depth_trunc=float(depth_trunc),
            convert_rgb_to_intensity=False,
        )
        pinhole = o3d.camera.PinholeCameraIntrinsic(
            width=width,
            height=height,
            fx=float(intrinsics[0, 0]),
            fy=float(intrinsics[1, 1]),
            cx=float(intrinsics[0, 2]),
            cy=float(intrinsics[1, 2]),
        )
        volume.integrate(rgbd, pinhole, np.asarray(extrinsic, dtype=np.float64))
    except Exception as error:
        raise RuntimeError(
            f'TSDF integration failed for image {image_id!r} in window {window_index}: {error}'
        ) from error
    return excluded_far


def integrate_run_tsdf(
    plan: AcceptedRunPlan,
    voxel_size: float = 0.04,
    sdf_trunc: float = 0.12,
    depth_trunc: float | None = None,
    depth_sampling_stride: int = 1,
    clean_surface: bool = False,
    min_conf_percentile: float = 5.0,
    depth_edge_rel_tol: float = 0.18,
) -> TSDFIntegrationResult:
    """Integrate all unique accepted frames of a run into one CPU Open3D ScalableTSDFVolume."""
    import open3d as o3d

    validate_parameters(voxel_size, sdf_trunc, None)
    if depth_sampling_stride < 1:
        raise ValueError('depth_sampling_stride must be >= 1')
    if depth_trunc is not None and (not math.isfinite(depth_trunc) or depth_trunc <= 0.0):
        raise ValueError('depth_trunc must be finite and positive')

    start = time.perf_counter()
    min_scaled_depth, max_scaled_depth = compute_scaled_depth_range(plan)
    resolved_depth_trunc = float(max_scaled_depth + voxel_size) if depth_trunc is None else float(depth_trunc)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_size),
        sdf_trunc=float(sdf_trunc),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        depth_sampling_stride=int(depth_sampling_stride),
    )

    integrated_frames: list[dict] = []
    for frame_data in iter_accepted_frames(plan):
        rec = frame_data.record
        camera = convert_sim3_camera(frame_data.extrinsics, rec.transform_to_first, rec.scale_to_first)
        frame_depth = frame_data.depth.copy()
        filtered_clean = 0
        if clean_surface and (frame_depth > 0.0).any():
            pos_before = frame_depth > 0.0
            smooth_ok = smooth_depth_mask(frame_depth, rel_tol=depth_edge_rel_tol)
            if int(smooth_ok.sum()) >= 100:
                filtered_clean += int((pos_before & ~smooth_ok).sum())
                frame_depth[~smooth_ok] = 0.0
            if frame_data.conf is not None and min_conf_percentile > 0.0:
                pos_now = frame_depth > 0.0
                if int(pos_now.sum()) >= 100:
                    conf_vals = frame_data.conf[pos_now]
                    if float(conf_vals.max()) > float(conf_vals.min()):
                        thresh = float(np.percentile(conf_vals, min_conf_percentile))
                        low_conf = pos_now & (frame_data.conf < thresh)
                        if int((pos_now & ~low_conf).sum()) >= 100:
                            filtered_clean += int(low_conf.sum())
                            frame_depth[low_conf] = 0.0
        scaled_depth = scale_axial_depth(frame_depth, camera.scale)
        positive = scaled_depth[scaled_depth > 0.0]
        if positive.size == 0:
            continue
        frame_min = float(positive.min())
        frame_max = float(positive.max())
        excluded_far = integrate_frame_into_tsdf(
            volume=volume,
            scaled_depth=scaled_depth,
            intrinsics=frame_data.intrinsics,
            extrinsic=camera.extrinsic,
            depth_trunc=resolved_depth_trunc,
            image_id=rec.image,
            window_index=rec.window,
        )
        integrated_frames.append({
            'image': rec.image,
            'window': rec.window,
            'frame': rec.frame,
            'scale': camera.scale,
            'valid_depth_pixels': frame_data.valid_pixels,
            'dropped_pixels': frame_data.dropped_pixels,
            'filtered_edge_and_low_conf_pixels': filtered_clean,
            'excluded_far_pixels': excluded_far,
            'min_scaled_depth': frame_min,
            'max_scaled_depth': frame_max,
            'source_index': rec.source_index,
            'timestamp_seconds': rec.timestamp_seconds,
        })

    elapsed = time.perf_counter() - start
    return TSDFIntegrationResult(
        volume=volume,
        voxel_length=float(voxel_size),
        sdf_trunc=float(sdf_trunc),
        depth_sampling_stride=int(depth_sampling_stride),
        depth_scale=1.0,
        min_scaled_depth=min_scaled_depth,
        max_scaled_depth=max_scaled_depth,
        depth_trunc=resolved_depth_trunc,
        integrated_frames=tuple(integrated_frames),
        elapsed_seconds=elapsed,
        peak_process_rss_bytes=_peak_rss_bytes(),
        open3d_version=str(o3d.__version__),
    )


def extract_clean_surface(tsdf_result: TSDFIntegrationResult, remove_floaters: bool = False) -> ExtractedSurface:
    """Extract Marching Cubes triangles and apply structural cleanup without smoothing or hole filling."""
    o3d_mesh = tsdf_result.volume.extract_triangle_mesh()
    raw_vertex_count = len(o3d_mesh.vertices)
    raw_triangle_count = len(o3d_mesh.triangles)

    o3d_mesh.remove_duplicated_vertices()
    o3d_mesh.remove_duplicated_triangles()
    o3d_mesh.remove_degenerate_triangles()
    o3d_mesh.remove_unreferenced_vertices()

    removed_floater_tris = 0
    removed_floater_clusters = 0
    if remove_floaters and len(o3d_mesh.triangles) > 0:
        tri_clusters, cluster_n_tris, _ = o3d_mesh.cluster_connected_triangles()
        tri_clusters = np.asarray(tri_clusters, dtype=np.int64)
        cluster_n_tris = np.asarray(cluster_n_tris, dtype=np.int64)
        min_component_tris = max(120, int(0.015 * len(o3d_mesh.triangles)))
        if np.any(cluster_n_tris >= min_component_tris):
            remove_mask = cluster_n_tris[tri_clusters] < min_component_tris
            if np.any(remove_mask):
                removed_floater_tris = int(remove_mask.sum())
                removed_floater_clusters = int((cluster_n_tris < min_component_tris).sum())
                o3d_mesh.remove_triangles_by_mask(remove_mask.tolist())
                o3d_mesh.remove_unreferenced_vertices()

    o3d_mesh.compute_vertex_normals()

    vertices = np.asarray(o3d_mesh.vertices, dtype=np.float64)
    faces = np.asarray(o3d_mesh.triangles, dtype=np.int64)
    normals = np.asarray(o3d_mesh.vertex_normals, dtype=np.float64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError('extracted mesh has no valid triangles')

    tri_verts = vertices[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tri_verts[:, 1] - tri_verts[:, 0], tri_verts[:, 2] - tri_verts[:, 0]), axis=1)
    valid_face_mask = np.isfinite(areas) & (areas > 1e-12)
    faces = faces[valid_face_mask]
    if len(faces) == 0:
        raise ValueError('extracted mesh has no nonzero-area triangles')

    used_indices, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    vertices = np.ascontiguousarray(vertices[used_indices], dtype=np.float64)
    normals = np.ascontiguousarray(normals[used_indices], dtype=np.float64)
    faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64)

    if not np.isfinite(vertices).all() or not np.isfinite(normals).all():
        raise ValueError('extracted mesh contains non-finite vertices or normals')
    norm_lengths = np.linalg.norm(normals, axis=1)
    if np.any(norm_lengths <= 1e-12):
        raise ValueError('extracted mesh contains zero-length vertex normals')
    normals = normals / norm_lengths[:, None]

    return ExtractedSurface(
        vertices_rdf=vertices,
        faces=faces,
        normals_rdf=normals,
        raw_vertex_count=raw_vertex_count,
        raw_triangle_count=raw_triangle_count,
        removed_floater_triangles=removed_floater_tris,
        removed_floater_clusters=removed_floater_clusters,
    )


def _fit_plane_svd(points: np.ndarray, ref_normal: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Fit unit plane normal and offset n . x + d = 0 oriented with ref_normal."""
    if len(points) < 3:
        return None
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular[1] <= 1e-10:
        return None
    normal = vt[-1].astype(np.float64)
    norm_len = float(np.linalg.norm(normal))
    if norm_len <= 1e-12:
        return None
    normal /= norm_len
    if float(np.dot(normal, ref_normal)) < 0.0:
        normal = -normal
    offset = -float(np.dot(normal, centroid))
    return normal, offset


def _leveling_rotation_to_yup(normal_yup: np.ndarray) -> list[list[float]]:
    """Compute minimal 3x3 rotation matrix aligning normal_yup onto +Y [0, 1, 0]."""
    n = np.asarray(normal_yup, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    axis = np.cross(n, target)
    sin_a = float(np.linalg.norm(axis))
    cos_a = float(np.clip(np.dot(n, target), -1.0, 1.0))
    if sin_a <= 1e-12:
        if cos_a > 0.0:
            return np.eye(3, dtype=np.float64).tolist()
        return np.diag([1.0, -1.0, -1.0]).tolist()
    k = axis / sin_a
    k_mat = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    rot = np.eye(3, dtype=np.float64) + sin_a * k_mat + (1.0 - cos_a) * (k_mat @ k_mat)
    return rot.tolist()


def regularize_planar_patches(
    surface: ExtractedSurface,
    voxel_size: float,
    camera_centers_rdf: np.ndarray | None = None,
    min_patch_triangles: int = 80,
    normal_angle_deg: float = 18.0,
    crease_angle_deg: float = 25.0,
    inlier_voxel_factor: float = 1.0,
) -> PlanarRegularizationResult:
    """Group normal-continuous patches, fit bounded RANSAC planes, and project interior vertices."""
    if not math.isfinite(voxel_size) or voxel_size <= 0.0:
        raise ValueError('voxel_size must be finite and positive')
    verts = np.asarray(surface.vertices_rdf, dtype=np.float64).copy()
    faces = np.asarray(surface.faces, dtype=np.int64)
    orig_normals = np.asarray(surface.normals_rdf, dtype=np.float64)
    num_verts = len(verts)
    num_faces = len(faces)

    tri_verts = verts[faces]
    tri_cross = np.cross(tri_verts[:, 1] - tri_verts[:, 0], tri_verts[:, 2] - tri_verts[:, 0])
    tri_cross_len = np.linalg.norm(tri_cross, axis=1)
    if np.any(tri_cross_len <= 1e-12):
        raise ValueError('regularize_planar_patches received degenerate triangles')
    tri_areas = 0.5 * tri_cross_len
    tri_normals = tri_cross / tri_cross_len[:, None]
    tri_centroids = tri_verts.mean(axis=1)

    edge_to_tris: dict[tuple[int, int], list[int]] = {}
    vert_to_tris: list[list[int]] = [[] for _ in range(num_verts)]
    for t_idx, (a, b, c) in enumerate(faces):
        vert_to_tris[int(a)].append(t_idx)
        vert_to_tris[int(b)].append(t_idx)
        vert_to_tris[int(c)].append(t_idx)
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(key, []).append(t_idx)

    is_boundary = np.zeros(num_verts, dtype=bool)
    is_crease = np.zeros(num_verts, dtype=bool)
    # 1-ring normal smoothing gated by <50 deg rejects sharp corners while damping single-triangle corrugation
    cos_smooth_gate = math.cos(math.radians(50.0))
    smooth_tri_normals = tri_normals.copy()
    for _ in range(2):
        accum = smooth_tri_normals * tri_areas[:, None]
        for tris in edge_to_tris.values():
            if len(tris) == 2:
                t0, t1 = tris
                if float(np.dot(smooth_tri_normals[t0], smooth_tri_normals[t1])) >= cos_smooth_gate:
                    accum[t0] += smooth_tri_normals[t1] * tri_areas[t1]
                    accum[t1] += smooth_tri_normals[t0] * tri_areas[t0]
        lengths = np.linalg.norm(accum, axis=1)
        ok = lengths > 1e-12
        smooth_tri_normals[ok] = accum[ok] / lengths[ok, None]

    smooth_adj: list[list[int]] = [[] for _ in range(num_faces)]
    cos_crease = math.cos(math.radians(crease_angle_deg))
    cos_normal = math.cos(math.radians(normal_angle_deg))
    cos_mean = math.cos(math.radians(24.0))
    cos_ransac_align = math.cos(math.radians(25.0))

    for (u, v), tris in edge_to_tris.items():
        if len(tris) != 2:
            is_boundary[u] = True
            is_boundary[v] = True
            continue
        t0, t1 = tris
        dot = float(np.dot(smooth_tri_normals[t0], smooth_tri_normals[t1]))
        if dot < cos_crease:
            is_crease[u] = True
            is_crease[v] = True
        elif dot >= cos_normal:
            smooth_adj[t0].append(t1)
            smooth_adj[t1].append(t0)

    tri_patch_id = np.full(num_faces, -1, dtype=np.int64)
    patches_tris: list[list[int]] = []
    for seed in range(num_faces):
        if tri_patch_id[seed] != -1:
            continue
        pid = len(patches_tris)
        tri_patch_id[seed] = pid
        queue = [seed]
        comp = [seed]
        sum_normal = smooth_tri_normals[seed] * tri_areas[seed]
        q_idx = 0
        while q_idx < len(queue):
            curr = queue[q_idx]
            q_idx += 1
            mean_norm = float(np.linalg.norm(sum_normal))
            mean_dir = (sum_normal / mean_norm) if mean_norm > 1e-12 else smooth_tri_normals[seed]
            for nxt in smooth_adj[curr]:
                if tri_patch_id[nxt] != -1:
                    continue
                if float(np.dot(smooth_tri_normals[nxt], mean_dir)) >= cos_mean:
                    tri_patch_id[nxt] = pid
                    queue.append(nxt)
                    comp.append(nxt)
                    sum_normal = sum_normal + smooth_tri_normals[nxt] * tri_areas[nxt]
        patches_tris.append(comp)

    is_junction = np.zeros(num_verts, dtype=bool)
    for v_idx, inc_tris in enumerate(vert_to_tris):
        if inc_tris and len({int(tri_patch_id[t]) for t in inc_tris}) > 1:
            is_junction[v_idx] = True

    is_protected = is_boundary | is_crease | is_junction
    inlier_dist = float(inlier_voxel_factor) * float(voxel_size)
    rng = np.random.default_rng(42)

    candidate_patches = 0
    accepted_patches = 0
    total_moved_mask = np.zeros(num_verts, dtype=bool)
    patch_reports: list[dict] = []
    before_residuals_vox: list[np.ndarray] = []
    after_residuals_vox: list[np.ndarray] = []
    ground_inliers: list[np.ndarray] = []

    for pid, p_tris_list in enumerate(patches_tris):
        if len(p_tris_list) < min_patch_triangles:
            continue
        p_tris = np.asarray(p_tris_list, dtype=np.int64)
        p_mean = (tri_normals[p_tris] * tri_areas[p_tris, None]).sum(axis=0)
        p_mean_len = float(np.linalg.norm(p_mean))
        if p_mean_len <= 1e-12:
            continue
        p_mean /= p_mean_len

        if float(p_mean[1]) < -0.65:
            role = 'ground'
        elif abs(float(p_mean[1])) <= 0.45:
            role = 'facade'
        else:
            continue

        candidate_patches += 1
        p_verts = np.unique(faces[p_tris].reshape(-1))
        p_xyz = verts[p_verts]
        p_centroids = tri_centroids[p_tris]
        if len(p_centroids) < 3:
            continue

        best_inliers = None
        best_count = -1
        for _ in range(100):
            sample_idx = rng.choice(len(p_centroids), size=3, replace=False)
            c0, c1, c2 = p_centroids[sample_idx]
            cand_n = np.cross(c1 - c0, c2 - c0)
            cand_len = float(np.linalg.norm(cand_n))
            if cand_len <= 1e-10:
                continue
            cand_n /= cand_len
            if float(np.dot(cand_n, p_mean)) < 0.0:
                cand_n = -cand_n
            if float(np.dot(cand_n, p_mean)) < cos_ransac_align:
                continue
            cand_d = -float(np.dot(cand_n, c0))
            dists = np.abs(p_xyz @ cand_n + cand_d)
            inlier_mask = dists <= inlier_dist
            cnt = int(inlier_mask.sum())
            if cnt > best_count:
                best_count = cnt
                best_inliers = inlier_mask

        if best_inliers is None or best_count < 12:
            continue

        fitted = _fit_plane_svd(p_xyz[best_inliers], p_mean)
        if fitted is None:
            continue
        plane_n, plane_d = fitted
        signed_before = p_xyz @ plane_n + plane_d
        abs_before = np.abs(signed_before)
        inlier_mask = abs_before <= inlier_dist
        inlier_ratio = float(inlier_mask.mean())
        if inlier_ratio < 0.70:
            continue

        movable_local = [
            k for k, v_idx in enumerate(p_verts)
            if not is_protected[int(v_idx)] and abs_before[k] <= inlier_dist
        ]
        # Exclude interior vertices whose immediate neighbor triangle vertices deviate strongly from the plane
        filtered_movable = []
        for k in movable_local:
            v_idx = int(p_verts[k])
            inc = vert_to_tris[v_idx]
            nb_verts = np.unique(faces[inc].reshape(-1))
            nb_dists = np.abs(verts[nb_verts] @ plane_n + plane_d)
            if float(nb_dists.max()) <= 1.5 * inlier_dist:
                filtered_movable.append(k)
        if len(filtered_movable) < 10:
            continue

        proposed = verts.copy()
        moved_in_patch: set[int] = set()
        for k in filtered_movable:
            v_idx = int(p_verts[k])
            proposed[v_idx] = verts[v_idx] - signed_before[k] * plane_n
            moved_in_patch.add(v_idx)

        # Normal and non-degenerate area guard across patch triangles
        while True:
            reverted = False
            for t_idx in p_tris:
                va, vb, vc = (int(x) for x in faces[t_idx])
                if va not in moved_in_patch and vb not in moved_in_patch and vc not in moved_in_patch:
                    continue
                pa, pb, pc = proposed[va], proposed[vb], proposed[vc]
                cr = np.cross(pb - pa, pc - pa)
                cr_len = float(np.linalg.norm(cr))
                if cr_len <= 1e-12:
                    valid_tri = False
                else:
                    new_n = cr / cr_len
                    valid_tri = (
                        float(np.dot(new_n, plane_n)) > 0.2
                        and float(np.dot(new_n, tri_normals[t_idx])) > 0.2
                    )
                if not valid_tri:
                    for v_revert in (va, vb, vc):
                        if v_revert in moved_in_patch:
                            proposed[v_revert] = verts[v_revert]
                            moved_in_patch.remove(v_revert)
                            reverted = True
            if not reverted:
                break

        if not moved_in_patch:
            continue

        verts = proposed
        for v_idx in moved_in_patch:
            total_moved_mask[v_idx] = True

        accepted_patches += 1
        moved_xyz = verts[p_verts]
        abs_after = np.abs(moved_xyz @ plane_n + plane_d)
        before_vox = abs_before / voxel_size
        after_vox = abs_after / voxel_size
        before_residuals_vox.append(before_vox)
        after_residuals_vox.append(after_vox)
        if role == 'ground':
            ground_inliers.append(moved_xyz[abs_after <= inlier_dist])

        patch_reports.append({
            'patch_id': len(patch_reports),
            'role': role,
            'triangle_count': int(len(p_tris)),
            'vertex_count': int(len(p_verts)),
            'moved_vertex_count': int(len(moved_in_patch)),
            'inlier_ratio': round(inlier_ratio, 4),
            'normal_rdf': [float(x) for x in plane_n],
            'offset_rdf': float(plane_d),
            'median_residual_before_voxels': float(np.median(before_vox)),
            'median_residual_after_voxels': float(np.median(after_vox)),
        })

    ground_plane_rdf = None
    if ground_inliers:
        pooled_ground = np.concatenate(ground_inliers, axis=0)
        fitted_g = _fit_plane_svd(pooled_ground, np.array([0.0, -1.0, 0.0], dtype=np.float64))
        if fitted_g is not None:
            ng, dg = fitted_g
            ng_yup = ng @ DISPLAY_BASIS_RDF_TO_YUP.T
            ground_info: dict = {
                'normal_rdf': [float(x) for x in ng],
                'offset_rdf': float(dg),
                'inlier_vertices': int(len(pooled_ground)),
                'median_abs_residual_voxels': float(np.median(np.abs(pooled_ground @ ng + dg) / voxel_size)),
                'display_leveling_rotation_3x3': _leveling_rotation_to_yup(ng_yup),
            }
            if camera_centers_rdf is not None and len(camera_centers_rdf) > 0:
                cam_heights = np.asarray(camera_centers_rdf, dtype=np.float64) @ ng + dg
                ground_info['cameras_above_ground'] = bool(np.all(cam_heights > 0.0))
                ground_info['camera_height_min'] = float(cam_heights.min())
                ground_info['camera_height_median'] = float(np.median(cam_heights))
                ground_info['camera_height_max'] = float(cam_heights.max())
            ground_plane_rdf = ground_info

    moved_count = int(total_moved_mask.sum())
    displacements = np.linalg.norm(verts - surface.vertices_rdf, axis=1)
    max_disp = float(displacements.max()) if num_verts > 0 else 0.0
    med_before = float(np.median(np.concatenate(before_residuals_vox))) if before_residuals_vox else 0.0
    med_after = float(np.median(np.concatenate(after_residuals_vox))) if after_residuals_vox else 0.0

    # Recompute area-weighted vertex normals for the updated positions
    upd_verts = verts[faces]
    upd_cross = np.cross(upd_verts[:, 1] - upd_verts[:, 0], upd_verts[:, 2] - upd_verts[:, 0])
    upd_normals = np.zeros_like(verts)
    np.add.at(upd_normals, faces[:, 0], upd_cross)
    np.add.at(upd_normals, faces[:, 1], upd_cross)
    np.add.at(upd_normals, faces[:, 2], upd_cross)
    n_len = np.linalg.norm(upd_normals, axis=1)
    valid_n = n_len > 1e-12
    upd_normals[valid_n] = upd_normals[valid_n] / n_len[valid_n, None]
    if not np.all(valid_n):
        upd_normals[~valid_n] = orig_normals[~valid_n]

    updated_surface = ExtractedSurface(
        vertices_rdf=np.ascontiguousarray(verts, dtype=np.float64),
        faces=faces,
        normals_rdf=np.ascontiguousarray(upd_normals, dtype=np.float64),
        raw_vertex_count=surface.raw_vertex_count,
        raw_triangle_count=surface.raw_triangle_count,
    )
    return PlanarRegularizationResult(
        surface=updated_surface,
        candidate_patches=candidate_patches,
        accepted_patches=accepted_patches,
        moved_vertices=moved_count,
        protected_boundary_vertices=int(is_boundary.sum()),
        protected_junction_vertices=int(is_junction.sum()),
        max_vertex_displacement=max_disp,
        median_planar_residual_before_voxels=med_before,
        median_planar_residual_after_voxels=med_after,
        patches=tuple(patch_reports),
        ground_plane_rdf=ground_plane_rdf,
    )


def convert_rdf_to_yup(vertices_rdf: np.ndarray, normals_rdf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert reconstruction RDF coordinates and normals once into right-handed Y-up glTF basis."""
    if not np.isclose(np.linalg.det(DISPLAY_BASIS_RDF_TO_YUP), 1.0, atol=1e-9):
        raise ValueError('display basis transform must have determinant +1')
    verts_yup = np.ascontiguousarray(np.asarray(vertices_rdf, dtype=np.float64) @ DISPLAY_BASIS_RDF_TO_YUP.T)
    norms_yup = np.ascontiguousarray(np.asarray(normals_rdf, dtype=np.float64) @ DISPLAY_BASIS_RDF_TO_YUP.T)
    return verts_yup, norms_yup


def _inject_gltf_top_level_extras(glb_bytes: bytes, extras: dict) -> bytes:
    """Attach top-level glTF asset/scene extras into a GLB binary while keeping 4-byte chunk alignment."""
    if len(glb_bytes) < 28:
        raise ValueError('invalid GLB binary length')
    magic, version, _ = struct.unpack('<4sII', glb_bytes[:12])
    if magic != b'glTF' or version != 2:
        raise ValueError('not a glTF 2.0 binary')
    json_len, json_type = struct.unpack('<I4s', glb_bytes[12:20])
    if json_type != b'JSON':
        raise ValueError('missing GLB JSON chunk')
    json_end = 20 + json_len
    gltf = json.loads(glb_bytes[20:json_end].decode('utf-8'))
    gltf_extras = dict(gltf.get('extras') or {})
    gltf_extras.update(extras)
    gltf['extras'] = gltf_extras

    encoded = json.dumps(gltf, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    pad = (-len(encoded)) % 4
    padded_json = encoded + (b' ' * pad)
    rest = glb_bytes[json_end:]
    total_len = 12 + 8 + len(padded_json) + len(rest)
    return b''.join([
        struct.pack('<4sII', b'glTF', 2, total_len),
        struct.pack('<I4s', len(padded_json), b'JSON'),
        padded_json,
        rest,
    ])


def build_gray_glb_bytes(
    vertices_yup: np.ndarray,
    faces: np.ndarray,
    normals_yup: np.ndarray,
    run_id: str,
    node_name: str = 'observed_surface',
    surface_stage: str = 'baseline_tsdf',
    extra_nodes: tuple[dict, ...] = (),
) -> bytes:
    """Serialize indexed gray triangles into a standalone glTF 2.0 GLB binary."""
    import trimesh

    common_extras = {
        'scale_status': 'relative',
        'source_run_id': run_id,
        'source_axes': 'RDF',
        'display_axes': 'RUB_Y_UP',
        'display_axis_transform': DISPLAY_TRANSFORM_4X4.tolist(),
        'gravity_calibrated': False,
        'metric_calibrated': False,
    }
    scene = trimesh.Scene()
    scene.metadata = dict(common_extras)

    material = trimesh.visual.material.PBRMaterial(
        name='neutral_gray',
        baseColorFactor=[180, 180, 180, 255],
        metallicFactor=0.0,
        roughnessFactor=0.9,
        doubleSided=False,
    )
    primary = trimesh.Trimesh(
        vertices=np.asarray(vertices_yup, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int64),
        vertex_normals=np.asarray(normals_yup, dtype=np.float32),
        visual=trimesh.visual.TextureVisuals(material=material),
        process=False,
    )
    primary.metadata = {**common_extras, 'role': 'observed', 'surface_stage': surface_stage}
    scene.add_geometry(primary, node_name=node_name, geom_name=node_name)

    for extra in extra_nodes:
        extra_mat = trimesh.visual.material.PBRMaterial(
            name='neutral_gray_inferred',
            baseColorFactor=[160, 160, 160, 255],
            metallicFactor=0.0,
            roughnessFactor=0.9,
            doubleSided=False,
        )
        extra_mesh = trimesh.Trimesh(
            vertices=np.asarray(extra['vertices_yup'], dtype=np.float32),
            faces=np.asarray(extra['faces'], dtype=np.int64),
            vertex_normals=np.asarray(extra['normals_yup'], dtype=np.float32),
            visual=trimesh.visual.TextureVisuals(material=extra_mat),
            process=False,
        )
        extra_name = str(extra['node_name'])
        extra_mesh.metadata = {**common_extras, 'role': str(extra.get('role', 'inferred'))}
        scene.add_geometry(extra_mesh, node_name=extra_name, geom_name=extra_name)

    raw_glb = scene.export(file_type='glb')
    return _inject_gltf_top_level_extras(raw_glb, common_extras)


def validate_glb_binary(
    glb_bytes: bytes,
    expected_vertex_count: int,
    expected_triangle_count: int,
    expected_bounds_yup: np.ndarray,
    expected_run_id: str,
    primary_node: str = 'observed_surface',
) -> dict:
    """Independently parse the glTF 2.0 JSON chunk and reimport the GLB via trimesh."""
    import trimesh

    if len(glb_bytes) < 28:
        raise ValueError('GLB file is too small')
    magic, version, total_len = struct.unpack('<4sII', glb_bytes[:12])
    if magic != b'glTF' or version != 2 or total_len != len(glb_bytes):
        raise ValueError('invalid GLB 2.0 header or total length mismatch')

    json_len, json_type = struct.unpack('<I4s', glb_bytes[12:20])
    if json_type != b'JSON' or 20 + json_len > len(glb_bytes):
        raise ValueError('invalid GLB JSON chunk')
    gltf = json.loads(glb_bytes[20:20 + json_len].decode('utf-8'))

    if gltf.get('asset', {}).get('version') != '2.0':
        raise ValueError('glTF asset version is not 2.0')
    buffers = gltf.get('buffers', [])
    if not buffers or any('uri' in buf for buf in buffers):
        raise ValueError('GLB must use embedded binary buffers without external URIs')
    if any('uri' in img for img in gltf.get('images', [])) or gltf.get('textures'):
        raise ValueError('GLB must not contain textures or external image URIs')

    extras = gltf.get('extras') or {}
    if extras.get('scale_status') != 'relative' or extras.get('source_run_id') != expected_run_id:
        raise ValueError('GLB missing required relative scale_status or source_run_id extras')
    if 'display_axis_transform' not in extras:
        raise ValueError('GLB missing display_axis_transform extras')

    meshes = gltf.get('meshes', [])
    if not meshes:
        raise ValueError('GLB contains no meshes')
    for mesh_obj in meshes:
        for prim in mesh_obj.get('primitives', []):
            mode = prim.get('mode', 4)
            if mode != 4:
                raise ValueError(f'GLB contains non-triangle primitive mode {mode}')
            attrs = prim.get('attributes', {})
            if 'POSITION' not in attrs or 'NORMAL' not in attrs or 'indices' not in prim or 'material' not in prim:
                raise ValueError('GLB primitive missing POSITION, NORMAL, indices, or material')
            if 'COLOR_0' in attrs or 'TEXCOORD_0' in attrs:
                raise ValueError('GLB primitive must not include vertex colors or texture coordinates')

    materials = gltf.get('materials', [])
    if not materials:
        raise ValueError('GLB contains no materials')
    pbr = materials[0].get('pbrMetallicRoughness', {})
    base = pbr.get('baseColorFactor', [])
    if (len(base) != 4 or not np.allclose([base[0], base[1]], [base[2], base[2]], atol=1e-4)
            or base[0] <= 0 or not np.isclose(base[3], 1.0, atol=1e-4)
            or not np.isclose(pbr.get('metallicFactor', 0.0), 0.0, atol=1e-4)):
        raise ValueError(f'GLB material is not neutral gray opaque dielectric: {pbr}')

    reloaded = trimesh.load(io.BytesIO(glb_bytes), file_type='glb')
    if isinstance(reloaded, trimesh.Trimesh):
        geom = reloaded
        node_names = [primary_node]
    elif isinstance(reloaded, trimesh.Scene):
        node_names = list(reloaded.geometry.keys())
        if primary_node not in reloaded.geometry:
            raise ValueError(f'reloaded GLB scene missing primary geometry {primary_node!r}')
        geom = reloaded.geometry[primary_node]
    else:
        raise ValueError(f'unexpected reloaded GLB type: {type(reloaded).__name__}')

    verts = np.asarray(geom.vertices, dtype=np.float64)
    faces = np.asarray(geom.faces, dtype=np.int64)
    norms = np.asarray(geom.vertex_normals, dtype=np.float64)
    if len(verts) != expected_vertex_count or len(faces) != expected_triangle_count:
        raise ValueError(
            f'reloaded mesh counts ({len(verts)}, {len(faces)}) differ from exported ({expected_vertex_count}, {expected_triangle_count})'
        )
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError('reloaded GLB mesh is empty')
    if faces.min() < 0 or faces.max() >= len(verts):
        raise ValueError('reloaded GLB contains out-of-range face indices')
    if not np.isfinite(verts).all() or not np.isfinite(norms).all():
        raise ValueError('reloaded GLB contains non-finite vertices or normals')

    tri = verts[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if np.any(areas <= 0.0):
        raise ValueError('reloaded GLB contains zero-area triangles')

    reloaded_bounds = np.asarray(geom.bounds, dtype=np.float64)
    extents = reloaded_bounds[1] - reloaded_bounds[0]
    if not np.all(extents > 0.0):
        raise ValueError(f'reloaded GLB bounds lack positive extent: {extents.tolist()}')
    if not np.allclose(reloaded_bounds, expected_bounds_yup, atol=1e-4, rtol=1e-4):
        raise ValueError('reloaded GLB bounds disagree with in-memory display mesh bounds')

    return {
        'gltf_version': gltf['asset']['version'],
        'nodes': node_names,
        'vertex_count': int(len(verts)),
        'triangle_count': int(len(faces)),
        'bounds_min': reloaded_bounds[0].tolist(),
        'bounds_max': reloaded_bounds[1].tolist(),
    }


def _atomic_publish_directory(temp_dir: Path, target_dir: Path) -> None:
    if not target_dir.exists():
        os.replace(temp_dir, target_dir)
        return
    if not target_dir.is_dir():
        raise FileExistsError(f'output path exists and is not a directory: {target_dir}')
    existing = [p.name for p in target_dir.iterdir()]
    if not existing:
        target_dir.rmdir()
        os.replace(temp_dir, target_dir)
        return
    if existing != ['evidence'] or (target_dir / 'map.glb').exists() or (target_dir / 'mesh-report.json').exists():
        raise FileExistsError(f'output directory already exists and is not empty: {target_dir}')
    for artifact in ('map.glb', 'mesh-report.json'):
        os.replace(temp_dir / artifact, target_dir / artifact)
    shutil.rmtree(temp_dir, ignore_errors=True)


def export_run_mesh(
    run_dir: Path,
    output_dir: Path,
    voxel_size: float = 0.04,
    sdf_trunc: float = 0.12,
    depth_trunc: float | None = None,
    run_id: str | None = None,
    simplify_planes: bool = False,
    auto_scale: bool = False,
    voxel_size_over_d: float = FROZEN_VOXEL_SIZE_OVER_D,
    clean_surface: bool = False,
) -> dict:
    """Validate accepted frames, integrate into TSDF, export gray GLB, validate, and publish atomically."""
    import trimesh

    total_start = time.perf_counter()
    output_dir = Path(output_dir)
    if auto_scale:
        if not math.isfinite(voxel_size_over_d) or voxel_size_over_d <= 0.0:
            raise ValueError('voxel_size_over_d must be finite and positive')
        plan = read_accepted_frames(run_dir, run_id=run_id)
        reference_depth_d, contributing_frames = compute_reference_depth(plan)
        voxel_size = round(
            float(np.clip(reference_depth_d * float(voxel_size_over_d), MIN_AUTO_VOXEL_SIZE, MAX_AUTO_VOXEL_SIZE)),
            6,
        )
        sdf_trunc = round(float(FROZEN_SDF_TRUNC_VOXELS * voxel_size), 6)
        validate_parameters(voxel_size, sdf_trunc, output_dir)
    else:
        validate_parameters(voxel_size, sdf_trunc, output_dir)
        plan = read_accepted_frames(run_dir, run_id=run_id)
        reference_depth_d, contributing_frames = compute_reference_depth(plan)

    fusion_check = None
    if (plan.fusion_dir / 'frame_0000.npz').is_file():
        fusion_check = verify_real_fusion_consistency(plan, samples_per_window=5, atol=1e-4, rtol=1e-4)

    camera_centers_rdf = None
    if simplify_planes:
        camera_centers_rdf = np.asarray(
            [
                convert_sim3_camera(fd.extrinsics, fd.record.transform_to_first, fd.record.scale_to_first).global_camera_center
                for fd in iter_accepted_frames(plan)
            ],
            dtype=np.float64,
        )

    tsdf_result = integrate_run_tsdf(
        plan,
        voxel_size=voxel_size,
        sdf_trunc=sdf_trunc,
        depth_trunc=depth_trunc,
        clean_surface=clean_surface,
    )

    export_start = time.perf_counter()
    raw_surface = extract_clean_surface(tsdf_result, remove_floaters=clean_surface)
    planar_info = None
    if simplify_planes:
        reg = regularize_planar_patches(
            raw_surface,
            voxel_size=tsdf_result.voxel_length,
            camera_centers_rdf=camera_centers_rdf,
        )
        surface = reg.surface
        surface_stage = 'planar_regularized'
        variants = ['baseline_tsdf', 'planar_regularized']
        planar_info = {
            'enabled': True,
            'candidate_patches': reg.candidate_patches,
            'accepted_patches': reg.accepted_patches,
            'moved_vertices': reg.moved_vertices,
            'protected_boundary_vertices': reg.protected_boundary_vertices,
            'protected_junction_vertices': reg.protected_junction_vertices,
            'max_vertex_displacement': reg.max_vertex_displacement,
            'median_planar_residual_before_voxels': reg.median_planar_residual_before_voxels,
            'median_planar_residual_after_voxels': reg.median_planar_residual_after_voxels,
            'ground_plane_rdf': reg.ground_plane_rdf,
            'patches': list(reg.patches),
        }
    else:
        surface = raw_surface
        surface_stage = 'baseline_tsdf'
        variants = ['baseline_tsdf']

    verts_yup, norms_yup = convert_rdf_to_yup(surface.vertices_rdf, surface.normals_rdf)
    expected_bounds_yup = np.vstack((verts_yup.min(axis=0), verts_yup.max(axis=0)))
    bounds_rdf = np.vstack((surface.vertices_rdf.min(axis=0), surface.vertices_rdf.max(axis=0)))

    glb_bytes = build_gray_glb_bytes(
        vertices_yup=verts_yup,
        faces=surface.faces,
        normals_yup=norms_yup,
        run_id=plan.run_id,
        node_name='observed_surface',
        surface_stage=surface_stage,
    )
    reimport_check = validate_glb_binary(
        glb_bytes=glb_bytes,
        expected_vertex_count=len(verts_yup),
        expected_triangle_count=len(surface.faces),
        expected_bounds_yup=expected_bounds_yup,
        expected_run_id=plan.run_id,
        primary_node='observed_surface',
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f'.{output_dir.name}.tmp-', dir=output_dir.parent))
    try:
        temp_glb = temp_dir / 'map.glb'
        with temp_glb.open('wb') as glb_file:
            glb_file.write(glb_bytes)
            glb_file.flush()
            os.fsync(glb_file.fileno())

        glb_sha256 = prediction_hash(temp_glb)
        validate_glb_binary(
            glb_bytes=temp_glb.read_bytes(),
            expected_vertex_count=len(verts_yup),
            expected_triangle_count=len(surface.faces),
            expected_bounds_yup=expected_bounds_yup,
            expected_run_id=plan.run_id,
            primary_node='observed_surface',
        )

        frames_json = plan.run_dir / 'frames.json'
        source_digests = {
            'run_json_sha256': prediction_hash(plan.input_dir / 'run.json'),
            'alignment_json_sha256': prediction_hash(plan.run_dir / 'alignment.json'),
            'summary_json_sha256': prediction_hash(plan.fusion_dir / 'summary.json'),
            'frames_json_sha256': prediction_hash(frames_json) if frames_json.is_file() else None,
            'masks_json_sha256': prediction_hash(plan.masks_dir / 'masks.json') if plan.masks_dir is not None else None,
            'window_prediction_sha256': {
                str(rec.window): rec.prediction_sha256 for rec in plan.records
            },
        }
        export_elapsed = time.perf_counter() - export_start
        total_elapsed = time.perf_counter() - total_start

        report = {
            'run_id': plan.run_id,
            'input_run_dir': str(plan.run_dir.resolve()),
            'source_digests': source_digests,
            'coverage': {
                'accepted_windows': plan.accepted_windows,
                'total_windows': plan.total_windows,
                'accepted_frames': plan.accepted_frames,
                'total_frames': plan.total_frames,
                'partial': plan.partial,
                'last_accepted_timestamp_seconds': plan.last_accepted_timestamp_seconds,
                'source_end_timestamp_seconds': plan.source_end_timestamp_seconds,
            },
            'skipped_windows': list(plan.skipped_windows),
            'integrated_frames': list(tsdf_result.integrated_frames),
            'depth_mask_policy': (
                'finite_positive_depth_and_confidence'
                + ('+dynamic_mask' if plan.masks_dir is not None else '')
                + ('+sky_and_far_mask' if (plan.max_depth_median_factor is not None or plan.mask_sky) else '')
            ),
            'dynamic_masking': (
                json.loads((plan.masks_dir / 'masks.json').read_text()).get('summary')
                if plan.masks_dir is not None else None
            ),
            'conventions': {
                'camera_axes': 'RDF',
                'reconstruction_frame': 'first_accepted_window_relative',
                'display_axes': 'RUB_Y_UP',
                'display_axis_transform_4x4': DISPLAY_TRANSFORM_4X4.tolist(),
                'scale_status': 'relative',
                'metric_calibrated': False,
                'gravity_calibrated': False,
            },
            'parameters': {
                'voxel_size': tsdf_result.voxel_length,
                'sdf_trunc': tsdf_result.sdf_trunc,
                'depth_sampling_stride': tsdf_result.depth_sampling_stride,
                'depth_scale': tsdf_result.depth_scale,
                'min_scaled_depth': tsdf_result.min_scaled_depth,
                'max_scaled_depth': tsdf_result.max_scaled_depth,
                'depth_trunc': tsdf_result.depth_trunc,
                'max_depth_median_factor': plan.max_depth_median_factor,
                'mask_sky': plan.mask_sky,
                'simplify_planes': simplify_planes,
                'auto_scale': auto_scale,
                'clean_surface': clean_surface,
            },
            'scale_selection': {
                'mode': 'auto_ratio_d' if auto_scale else 'explicit',
                'reference_depth_D': reference_depth_d,
                'voxel_size_over_D': float(tsdf_result.voxel_length / reference_depth_d),
                'frozen_voxel_size_over_D': float(voxel_size_over_d),
                'band_to_voxel_ratio': float(tsdf_result.sdf_trunc / tsdf_result.voxel_length),
                'contributing_frames': contributing_frames,
            },
            'versions': {
                'python': sys.version.split()[0],
                'open3d': tsdf_result.open3d_version,
                'numpy': np.__version__,
                'trimesh': trimesh.__version__,
            },
            'fusion_consistency_check': fusion_check,
            'pose_graph': json.loads((plan.run_dir / 'alignment.json').read_text()).get('pose_graph'),
            'planar_regularization': planar_info,
            'mesh': {
                'surface_stage': surface_stage,
                'variants': variants,
                'raw_vertex_count': surface.raw_vertex_count,
                'raw_triangle_count': surface.raw_triangle_count,
                'removed_floater_triangles': surface.removed_floater_triangles,
                'removed_floater_clusters': surface.removed_floater_clusters,
                'vertex_count': int(len(verts_yup)),
                'triangle_count': int(len(surface.faces)),
                'bounds_rdf_min': bounds_rdf[0].tolist(),
                'bounds_rdf_max': bounds_rdf[1].tolist(),
                'bounds_display_yup_min': expected_bounds_yup[0].tolist(),
                'bounds_display_yup_max': expected_bounds_yup[1].tolist(),
                'nodes': [
                    {
                        'name': 'observed_surface',
                        'role': 'observed',
                        'vertex_count': int(len(verts_yup)),
                        'triangle_count': int(len(surface.faces)),
                    }
                ],
                'reimport_validation': reimport_check,
            },
            'timing_seconds': {
                'tsdf_integration': round(tsdf_result.elapsed_seconds, 4),
                'surface_extraction_and_export': round(export_elapsed, 4),
                'total': round(total_elapsed, 4),
            },
            'peak_process_rss_bytes': _peak_rss_bytes(),
            'output': {
                'glb_filename': 'map.glb',
                'glb_bytes': len(glb_bytes),
                'glb_sha256': glb_sha256,
            },
            'visual_acceptance': {
                'status': 'pending_mac_inspection',
                'note': 'Visual sign-off is stored separately on the Mac.',
            },
        }

        temp_report = temp_dir / 'mesh-report.json'
        with temp_report.open('w') as report_file:
            json.dump(report, report_file, indent=2, allow_nan=False)
            report_file.write('\n')
            report_file.flush()
            os.fsync(report_file.fileno())

        _atomic_publish_directory(temp_dir, output_dir)
        return report
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Run directory containing input/, alignment.json, and fusion/')
    parser.add_argument('--output-dir', type=Path, required=True, help='New output directory for map.glb and mesh-report.json')
    parser.add_argument('--voxel-size', type=float, default=0.04, help='TSDF voxel length in relative units')
    parser.add_argument('--sdf-trunc', type=float, default=0.12, help='TSDF truncation distance in relative units')
    parser.add_argument('--depth-trunc', type=float, help='Optional far scaled depth cutoff in relative units')
    parser.add_argument('--run-id', help='Override run ID stored in reports (defaults to run directory name)')
    parser.add_argument('--simplify-planes', action='store_true', help='Apply bounded U3 local planar patch regularization')
    parser.add_argument(
        '--auto-scale',
        action='store_true',
        help='Select voxel_size and sdf_trunc from reference depth D using frozen voxel_size/D ratio',
    )
    parser.add_argument(
        '--voxel-size-over-d',
        type=float,
        default=FROZEN_VOXEL_SIZE_OVER_D,
        help='Dimensionless voxel_size/D ratio used with --auto-scale',
    )
    parser.add_argument(
        '--clean-surface',
        action='store_true',
        help='Filter depth-discontinuity flying pixels, bottom-5%% confidence tail, and tiny floater clusters',
    )
    args = parser.parse_args()

    try:
        report = export_run_mesh(
            run_dir=args.run_dir,
            output_dir=args.output_dir,
            voxel_size=args.voxel_size,
            sdf_trunc=args.sdf_trunc,
            depth_trunc=args.depth_trunc,
            run_id=args.run_id,
            simplify_planes=args.simplify_planes,
            auto_scale=args.auto_scale,
            voxel_size_over_d=args.voxel_size_over_d,
            clean_surface=args.clean_surface,
        )
        print(
            f"Exported {report['mesh']['triangle_count']} triangles ({report['mesh']['vertex_count']} vertices) "
            f"to {args.output_dir / 'map.glb'} (sha256={report['output']['glb_sha256']})"
        )
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
