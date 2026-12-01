"""Tests for M1 accepted-frame reader and CLI validation in export_da3_mesh.py."""

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_da3_mesh import (
    DISPLAY_BASIS_RDF_TO_YUP,
    FROZEN_VOXEL_SIZE_OVER_D,
    ExtractedSurface,
    backproject_global_pixels,
    build_gray_glb_bytes,
    compute_reference_depth,
    convert_rdf_to_yup,
    convert_sim3_camera,
    export_run_mesh,
    integrate_frame_into_tsdf,
    integrate_run_tsdf,
    iter_accepted_frames,
    prediction_hash,
    read_accepted_frames,
    regularize_planar_patches,
    scale_axial_depth,
    validate_glb_binary,
    validate_parameters,
    verify_real_fusion_consistency,
)

HAS_OPEN3D = importlib.util.find_spec('open3d') is not None
HAS_TRIMESH = importlib.util.find_spec('trimesh') is not None


def _write_npz(path: Path, depth: np.ndarray, conf: np.ndarray, k: np.ndarray | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    n, h, w = depth.shape
    if k is None:
        k = np.array([[50.0, 0.0, w / 2.0], [0.0, 50.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    intrinsics = np.tile(k, (n, 1, 1))
    extrinsics = np.tile(np.column_stack((np.eye(3), np.zeros(3))), (n, 1, 1))
    image = np.full((n, h, w, 3), 128, dtype=np.uint8)
    np.savez(path, depth=depth, conf=conf, intrinsics=intrinsics, extrinsics=extrinsics, image=image)
    return prediction_hash(path)


def _build_fixture(root: Path, *, include_frames_json: bool = True) -> dict:
    run_dir = root / 'run-01'
    input_dir = run_dir / 'input'
    fusion_dir = run_dir / 'fusion'
    input_dir.mkdir(parents=True)
    fusion_dir.mkdir(parents=True)

    d0 = np.ones((2, 4, 4), dtype=np.float32) * 2.0
    d0[0, 0, 0] = np.nan
    d0[1, 3, 3] = 0.0
    c0 = np.ones((2, 4, 4), dtype=np.float32)
    c0[0, 0, 1] = 0.0

    d1 = np.ones((2, 4, 4), dtype=np.float32) * 3.0
    c1 = np.ones((2, 4, 4), dtype=np.float32)

    sha0 = _write_npz(input_dir / 'window_0000/exports/mini_npz/results.npz', d0, c0)
    sha1 = _write_npz(input_dir / 'window_0002/exports/mini_npz/results.npz', d1, c1)

    manifest = {
        'windows': [
            {'output': 'out/window_0000', 'images': ['frames/000.png', 'frames/001.png']},
            {'output': 'out/window_0002', 'images': ['frames/001.png', 'frames/002.png']},
            {'output': 'out/window_0004', 'images': ['frames/002.png', 'frames/003.png']},
        ]
    }
    (input_dir / 'run.json').write_text(json.dumps(manifest))

    ident = np.eye(4).tolist()
    shifted = np.eye(4)
    shifted[0, 3] = 1.5
    alignment = {
        'status': 'failed',
        'windows': [
            {
                'index': 0,
                'images': manifest['windows'][0]['images'],
                'status': 'accepted',
                'prediction_sha256': sha0,
                'transform_to_first': ident,
                'scale_to_first': 1.0,
            },
            {
                'index': 1,
                'images': manifest['windows'][1]['images'],
                'status': 'accepted',
                'prediction_sha256': sha1,
                'transform_to_first': shifted.tolist(),
                'scale_to_first': 1.0,
            },
            {
                'index': 2,
                'images': manifest['windows'][2]['images'],
                'status': 'rejected',
                'reason': 'overlap residual threshold exceeded',
            },
        ],
    }
    (run_dir / 'alignment.json').write_text(json.dumps(alignment))

    summary = {
        'frames': [
            {'image': 'frames/000.png', 'window': 0, 'frame': 0, 'prediction_sha256': sha0,
             'prediction': str(input_dir / 'window_0000/exports/mini_npz/results.npz')},
            {'image': 'frames/001.png', 'window': 0, 'frame': 1, 'prediction_sha256': sha0,
             'prediction': str(input_dir / 'window_0000/exports/mini_npz/results.npz')},
            {'image': 'frames/002.png', 'window': 1, 'frame': 1, 'prediction_sha256': sha1,
             'prediction': str(input_dir / 'window_0002/exports/mini_npz/results.npz')},
        ],
        'skipped_windows': [
            {'index': 2, 'status': 'rejected', 'reason': 'overlap residual threshold exceeded'}
        ],
    }
    (fusion_dir / 'summary.json').write_text(json.dumps(summary))

    if include_frames_json:
        frames_json = {
            'duration_seconds': 0.9,
            'frames': [
                {'image': 'frames/000.png', 'source_index': 0, 'timestamp_seconds': 0.0},
                {'image': 'frames/001.png', 'source_index': 15, 'timestamp_seconds': 0.25},
                {'image': 'frames/002.png', 'source_index': 30, 'timestamp_seconds': 0.5},
                {'image': 'frames/003.png', 'source_index': 45, 'timestamp_seconds': 0.75},
            ],
        }
        (run_dir / 'frames.json').write_text(json.dumps(frames_json))

    return {'run_dir': run_dir, 'sha0': sha0, 'sha1': sha1}


class ExportMeshReaderTests(unittest.TestCase):
    def test_reads_partial_prefix_deduplicates_first_occurrence_and_masks_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = _build_fixture(Path(tmp))
            plan = read_accepted_frames(info['run_dir'])
            self.assertTrue(plan.partial)
            self.assertEqual(plan.accepted_windows, 2)
            self.assertEqual(plan.total_windows, 3)
            self.assertEqual(plan.accepted_frames, 3)
            self.assertEqual(plan.total_frames, 4)
            self.assertEqual(plan.last_accepted_timestamp_seconds, 0.5)
            self.assertEqual(plan.source_end_timestamp_seconds, 0.9)
            self.assertEqual(plan.skipped_windows[0]['reason'], 'overlap residual threshold exceeded')
            self.assertEqual(
                [(r.image, r.window, r.frame) for r in plan.records],
                [('frames/000.png', 0, 0), ('frames/001.png', 0, 1), ('frames/002.png', 1, 1)],
            )

            frames = list(iter_accepted_frames(plan))
            self.assertEqual(len(frames), 3)
            self.assertEqual(frames[0].valid_pixels, 14)
            self.assertEqual(frames[0].dropped_pixels, 2)
            self.assertEqual(frames[0].depth.dtype, np.float32)
            self.assertTrue(frames[0].depth.flags['C_CONTIGUOUS'])
            self.assertEqual(frames[0].depth[0, 0], 0.0)
            self.assertEqual(frames[0].depth[0, 1], 0.0)
            self.assertEqual(frames[1].valid_pixels, 15)
            self.assertEqual(frames[1].dropped_pixels, 1)
            self.assertEqual(frames[2].valid_pixels, 16)

    def test_rejects_non_contiguous_accepted_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = _build_fixture(Path(tmp))
            align_path = info['run_dir'] / 'alignment.json'
            alignment = json.loads(align_path.read_text())
            alignment['windows'][1]['status'] = 'rejected'
            alignment['windows'].append({
                'index': 2,
                'images': ['frames/002.png', 'frames/003.png'],
                'status': 'accepted',
                'prediction_sha256': info['sha1'],
                'transform_to_first': np.eye(4).tolist(),
            })
            # Keep window 2 entry count matched
            del alignment['windows'][2]
            alignment['windows'][2] = {
                'index': 2,
                'images': ['frames/002.png', 'frames/003.png'],
                'status': 'accepted',
                'prediction_sha256': info['sha1'],
                'transform_to_first': np.eye(4).tolist(),
            }
            align_path.write_text(json.dumps(alignment))
            with self.assertRaisesRegex(ValueError, 'non-contiguous accepted window prefix'):
                read_accepted_frames(info['run_dir'])

    def test_rejects_duplicate_or_missing_or_wrong_occurrence_in_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = _build_fixture(Path(tmp))
            summary_path = info['run_dir'] / 'fusion/summary.json'
            original = json.loads(summary_path.read_text())

            # Missing frame
            missing = dict(original, frames=original['frames'][:2])
            summary_path.write_text(json.dumps(missing))
            with self.assertRaisesRegex(ValueError, 'frame count disagrees'):
                read_accepted_frames(info['run_dir'])

            # Wrong occurrence of overlap frame (window 1 frame 0 instead of window 0 frame 1)
            wrong_occ = json.loads(json.dumps(original))
            wrong_occ['frames'][1]['window'] = 1
            wrong_occ['frames'][1]['frame'] = 0
            wrong_occ['frames'][1]['prediction_sha256'] = info['sha1']
            summary_path.write_text(json.dumps(wrong_occ))
            with self.assertRaisesRegex(ValueError, 'frame mismatch'):
                read_accepted_frames(info['run_dir'])

            # Duplicate frame replacing third frame
            dup = json.loads(json.dumps(original))
            dup['frames'][2] = dict(dup['frames'][0])
            summary_path.write_text(json.dumps(dup))
            with self.assertRaisesRegex(ValueError, 'frame mismatch'):
                read_accepted_frames(info['run_dir'])

    def test_rejects_mismatched_archive_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = _build_fixture(Path(tmp))
            archive = info['run_dir'] / 'input/window_0002/exports/mini_npz/results.npz'
            _write_npz(archive, np.ones((2, 4, 4), dtype=np.float32) * 5.0, np.ones((2, 4, 4), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, 'prediction hash mismatch'):
                read_accepted_frames(info['run_dir'])

    def test_rejects_zero_usable_depth_and_invalid_skew_and_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = _build_fixture(Path(tmp))
            archive = info['run_dir'] / 'input/window_0002/exports/mini_npz/results.npz'
            new_sha = _write_npz(archive, np.zeros((2, 4, 4), dtype=np.float32), np.ones((2, 4, 4), dtype=np.float32))
            align_path = info['run_dir'] / 'alignment.json'
            alignment = json.loads(align_path.read_text())
            alignment['windows'][1]['prediction_sha256'] = new_sha
            align_path.write_text(json.dumps(alignment))
            summary_path = info['run_dir'] / 'fusion/summary.json'
            summary = json.loads(summary_path.read_text())
            summary['frames'][2]['prediction_sha256'] = new_sha
            summary_path.write_text(json.dumps(summary))

            plan = read_accepted_frames(info['run_dir'])
            with self.assertRaisesRegex(ValueError, 'no usable depth.*frames/002.png'):
                list(iter_accepted_frames(plan))

            # Non-zero skew check
            skew_k = np.array([[50.0, 0.5, 2.0], [0.0, 50.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            skew_sha = _write_npz(archive, np.ones((2, 4, 4), dtype=np.float32), np.ones((2, 4, 4), dtype=np.float32), k=skew_k)
            alignment['windows'][1]['prediction_sha256'] = skew_sha
            align_path.write_text(json.dumps(alignment))
            summary['frames'][2]['prediction_sha256'] = skew_sha
            summary_path.write_text(json.dumps(summary))

            plan_skew = read_accepted_frames(info['run_dir'])
            with self.assertRaisesRegex(ValueError, 'non-zero intrinsic skew'):
                list(iter_accepted_frames(plan_skew))

            # Parameter validation
            with self.assertRaisesRegex(ValueError, 'finite and positive'):
                validate_parameters(0.0, 0.12, None)
            with self.assertRaisesRegex(ValueError, 'multiple voxels'):
                validate_parameters(0.04, 0.05, None)
            existing = Path(tmp) / 'nonempty'
            existing.mkdir()
            (existing / 'file.txt').write_text('x')
            with self.assertRaisesRegex(FileExistsError, 'not empty'):
                validate_parameters(0.04, 0.12, existing)


def _rot_x(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class ExportMeshCameraTests(unittest.TestCase):
    def test_m2a_analytic_sim3_conversion_and_reprojection(self):
        u, v = 210, 75
        raw_depth = 3.5
        k = np.array([[280.0, 0.0, 175.0], [0.0, 260.0, 133.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        q = _rot_y(90.0)
        r = _rot_y(45.0) @ _rot_x(30.0)
        t = np.array([-0.4, 0.3, 1.1], dtype=np.float64)
        b = np.array([1.25, -0.75, 2.5], dtype=np.float64)
        s = 2.0

        extrinsics = np.column_stack((r, t))
        sim3 = np.eye(4, dtype=np.float64)
        sim3[:3, :3] = s * q
        sim3[:3, 3] = b

        # Independent reference calculation in window frame then similarity transform.
        x_cam_win = raw_depth * (np.linalg.inv(k) @ np.array([u, v, 1.0], dtype=np.float64))
        x_win = r.T @ (x_cam_win - t)
        xg_expected = s * (q @ x_win) + b
        cg_expected = s * (q @ (-r.T @ t)) + b

        camera = convert_sim3_camera(extrinsics, sim3, recorded_scale=s)
        zg = scale_axial_depth(np.array([[raw_depth]], dtype=np.float32), camera.scale)[0, 0]
        xg = backproject_global_pixels(u, v, zg, k, camera)

        np.testing.assert_allclose(xg, xg_expected, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(camera.global_camera_center, cg_expected, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(camera.global_translation, s * t - camera.global_rotation @ b, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(camera.global_rotation.T @ camera.global_rotation, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(camera.global_rotation)), 1.0, places=6)

        # Reproject Xg through Open3D extrinsic E.
        x_cam_g_hom = camera.extrinsic @ np.append(xg, 1.0)
        x_cam_g = x_cam_g_hom[:3]
        self.assertGreater(x_cam_g[2], 0.0)
        self.assertAlmostEqual(float(x_cam_g[2]), float(s * raw_depth), places=6)
        uv_reproj = k @ (x_cam_g / x_cam_g[2])
        np.testing.assert_allclose(uv_reproj, [u, v, 1.0], atol=1e-6, rtol=0.0)

        # Mistakenly using unscaled depth or inverted camera rotation must fail the 1e-6 check.
        xg_unscaled = backproject_global_pixels(u, v, raw_depth, k, camera)
        self.assertGreater(float(np.linalg.norm(xg_unscaled - xg_expected)), 1.0)
        wrong_cam = convert_sim3_camera(np.column_stack((r.T, t)), sim3, recorded_scale=s)
        xg_wrong_rot = backproject_global_pixels(u, v, zg, k, wrong_cam)
        self.assertGreater(float(np.linalg.norm(xg_wrong_rot - xg_expected)), 1.0)

    def test_m2a_rejects_reflected_or_invalid_transforms(self):
        r = _rot_z(25.0)
        t = np.array([0.1, -0.2, 0.3], dtype=np.float64)
        sim3 = np.eye(4, dtype=np.float64)
        sim3[:3, :3] = 2.0 * _rot_y(90.0)

        reflected_sim3 = sim3.copy()
        reflected_sim3[:3, 0] *= -1.0
        with self.assertRaisesRegex(ValueError, 'determinant|reflected'):
            convert_sim3_camera(np.column_stack((r, t)), reflected_sim3)

        reflected_ext = np.column_stack((r @ np.diag([-1.0, 1.0, 1.0]), t))
        with self.assertRaisesRegex(ValueError, 'reflected'):
            convert_sim3_camera(reflected_ext, sim3)

    def test_m2b_synthetic_fusion_consistency_and_scale_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / 'run-m2b'
            input_dir = run_dir / 'input'
            fusion_dir = run_dir / 'fusion'
            input_dir.mkdir(parents=True)
            fusion_dir.mkdir(parents=True)

            h, w = 4, 5
            k = np.array([[50.0, 0.0, 2.5], [0.0, 50.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            r0 = _rot_x(10.0)
            t0 = np.array([0.1, -0.2, 0.5], dtype=np.float64)
            r1 = _rot_y(90.0)
            t1 = np.array([-0.3, 0.4, 0.8], dtype=np.float64)
            q1 = _rot_z(20.0)
            b1 = np.array([0.5, -0.4, 1.2], dtype=np.float64)
            s1 = 2.39049

            d0 = np.full((2, h, w), 1.5, dtype=np.float32)
            c0 = np.ones((2, h, w), dtype=np.float32)
            d1 = np.full((2, h, w), 2.0, dtype=np.float32)
            c1 = np.ones((2, h, w), dtype=np.float32)

            p0 = input_dir / 'window_0000/exports/mini_npz/results.npz'
            p1 = input_dir / 'window_0001/exports/mini_npz/results.npz'
            p0.parent.mkdir(parents=True, exist_ok=True)
            p1.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                p0,
                depth=d0,
                conf=c0,
                intrinsics=np.tile(k, (2, 1, 1)),
                extrinsics=np.tile(np.column_stack((r0, t0)), (2, 1, 1)),
                image=np.zeros((2, h, w, 3), dtype=np.uint8),
            )
            np.savez(
                p1,
                depth=d1,
                conf=c1,
                intrinsics=np.tile(k, (2, 1, 1)),
                extrinsics=np.tile(np.column_stack((r1, t1)), (2, 1, 1)),
                image=np.zeros((2, h, w, 3), dtype=np.uint8),
            )
            sha0 = prediction_hash(p0)
            sha1 = prediction_hash(p1)

            manifest = {
                'windows': [
                    {'output': 'out/window_0000', 'images': ['0.png', '1.png']},
                    {'output': 'out/window_0001', 'images': ['1.png', '2.png']},
                ]
            }
            (input_dir / 'run.json').write_text(json.dumps(manifest))

            sim0 = np.eye(4, dtype=np.float64)
            sim1 = np.eye(4, dtype=np.float64)
            sim1[:3, :3] = s1 * q1
            sim1[:3, 3] = b1
            alignment = {
                'windows': [
                    {'index': 0, 'images': ['0.png', '1.png'], 'status': 'accepted',
                     'prediction_sha256': sha0, 'transform_to_first': sim0.tolist(), 'scale_to_first': 1.0},
                    {'index': 1, 'images': ['1.png', '2.png'], 'status': 'accepted',
                     'prediction_sha256': sha1, 'transform_to_first': sim1.tolist(), 'scale_to_first': s1},
                ]
            }
            (run_dir / 'alignment.json').write_text(json.dumps(alignment))

            # Build matching fusion/frame_NNNN.npz using raw window points + Sim(3) transform.
            summary_frames = []
            for rec_idx, (win_idx, f_idx, img, sha, ext, depth_arr, sim) in enumerate([
                (0, 0, '0.png', sha0, np.column_stack((r0, t0)), d0[0], sim0),
                (0, 1, '1.png', sha0, np.column_stack((r0, t0)), d0[1], sim0),
                (1, 1, '2.png', sha1, np.column_stack((r1, t1)), d1[1], sim1),
            ]):
                yy, xx = np.indices((h, w))
                pix = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
                cam = (pix @ np.linalg.inv(k).T) * depth_arr[..., None]
                world = (cam - ext[:, 3]) @ ext[:, :3]
                xyz = world.reshape(-1, 3) @ sim[:3, :3].T + sim[:3, 3]
                center = sim[:3, :3] @ (-ext[:, :3].T @ ext[:, 3]) + sim[:3, 3]
                fname = f'frame_{rec_idx:04d}.npz'
                np.savez(fusion_dir / fname, xyz=xyz, pixel_index=np.arange(h * w),
                         image_shape=(h, w), camera_center=center)
                summary_frames.append({'image': img, 'window': win_idx, 'frame': f_idx,
                                       'prediction_sha256': sha, 'data': fname})

            (fusion_dir / 'summary.json').write_text(json.dumps({'frames': summary_frames, 'skipped_windows': []}))
            plan = read_accepted_frames(run_dir)
            report = verify_real_fusion_consistency(plan, samples_per_window=5, atol=1e-4, rtol=1e-4)
            self.assertEqual(report['windows_checked'], 2)
            self.assertLess(report['max_xyz_residual'], 1e-5)
            self.assertLess(report['max_center_residual'], 1e-6)


def _render_panels_and_rear_depth(
    camera_center: np.ndarray,
    width: int,
    height: int,
    k: np.ndarray,
) -> np.ndarray:
    """Render analytical axial Z depth for two foreground panels (Z=1.2) and a rear plane (Z=2.0)."""
    v_grid, u_grid = np.indices((height, width), dtype=np.float64)
    ray_x = (u_grid - k[0, 2]) / k[0, 0]
    ray_y = (v_grid - k[1, 2]) / k[1, 1]
    depth = np.zeros((height, width), dtype=np.float32)

    # Rear plane at Z = 2.0
    z_rear = 2.0 - camera_center[2]
    x_rear = camera_center[0] + z_rear * ray_x
    y_rear = camera_center[1] + z_rear * ray_y
    rear_hit = (np.abs(x_rear) <= 0.80) & (np.abs(y_rear) <= 0.60)
    depth[rear_hit] = np.float32(z_rear)

    # Two foreground panels at Z = 1.2 with central aperture X in (-0.16, +0.16) (8 voxels wide)
    z_front = 1.2 - camera_center[2]
    x_front = camera_center[0] + z_front * ray_x
    y_front = camera_center[1] + z_front * ray_y
    left_panel = (x_front >= -0.70) & (x_front <= -0.16) & (np.abs(y_front) <= 0.45)
    right_panel = (x_front >= 0.16) & (x_front <= 0.70) & (np.abs(y_front) <= 0.45)
    depth[left_panel | right_panel] = np.float32(z_front)

    # Known invalid pixels
    depth[:5, :] = 0.0
    return depth


def _first_ray_triangle_hit_z(origin: np.ndarray, direction: np.ndarray, triangles: np.ndarray) -> float | None:
    """Return the smallest positive hit Z using vectorized Moller-Trumbore ray-triangle intersection."""
    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    a = np.einsum('ij,ij->i', e1, h)
    valid = np.abs(a) > 1e-12
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = origin - v0
    u = f * np.einsum('ij,ij->i', s, h)
    q = np.cross(s, e1)
    v = f * np.einsum('ij,j->i', q, direction)
    t = f * np.einsum('ij,ij->i', e2, q)
    hits = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-6)
    if not np.any(hits):
        return None
    t_min = float(np.min(t[hits]))
    return float(origin[2] + t_min * direction[2])


@unittest.skipUnless(HAS_OPEN3D, 'open3d required for M3 TSDF tests')
class ExportMeshTSDFTests(unittest.TestCase):
    def test_m3_analytic_panels_and_aperture_raycast(self):
        import open3d as o3d

        voxel_size = 0.04
        sdf_trunc = 0.12
        width, height = 160, 120
        k = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
            depth_sampling_stride=1,
        )

        cam_centers = [np.array([-0.06, 0.0, 0.0]), np.array([0.06, 0.0, 0.0])]
        for idx, center in enumerate(cam_centers):
            depth = _render_panels_and_rear_depth(center, width, height, k)
            extrinsic = np.eye(4, dtype=np.float64)
            extrinsic[:3, 3] = -center
            integrate_frame_into_tsdf(
                volume=volume,
                scaled_depth=depth,
                intrinsics=k,
                extrinsic=extrinsic,
                depth_trunc=2.5,
                image_id=f'synth_{idx}.png',
                window_index=0,
            )

        o3d_mesh = volume.extract_triangle_mesh()
        verts = np.asarray(o3d_mesh.vertices, dtype=np.float64)
        faces = np.asarray(o3d_mesh.triangles, dtype=np.int64)
        self.assertGreater(len(verts), 100)
        self.assertGreater(len(faces), 100)
        triangles = verts[faces]

        # Cast unnormalized rays with dz=1.0 so ray parameter t equals camera axial Z offset.
        views = [
            ('source_cam0', np.array([-0.06, 0.0, 0.0])),
            ('offset_view', np.array([0.0, 0.04, -0.10])),
        ]
        targets = [
            ('left_panel', np.array([-0.42, 0.0, 1.2]), 1.2),
            ('right_panel', np.array([0.42, 0.0, 1.2]), 1.2),
            ('aperture_rear', np.array([0.0, 0.0, 2.0]), 2.0),
        ]
        for view_name, origin in views:
            for label, pt, z_exp in targets:
                direction = (pt - origin) / (pt[2] - origin[2])
                hit_z = _first_ray_triangle_hit_z(origin, direction, triangles)
                self.assertIsNotNone(hit_z, msg=f'missing ray hit for {view_name} {label}')
                self.assertLessEqual(
                    abs(hit_z - z_exp),
                    2.0 * voxel_size,
                    msg=f'{view_name} {label} hit Z={hit_z:.4f}, expected {z_exp:.4f}',
                )

    def test_m3_integrate_run_tsdf_on_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = _build_fixture(Path(tmp))
            plan = read_accepted_frames(info['run_dir'])
            res = integrate_run_tsdf(plan, voxel_size=0.04, sdf_trunc=0.12)
            self.assertEqual(len(res.integrated_frames), plan.accepted_frames)
            self.assertAlmostEqual(res.depth_trunc, res.max_scaled_depth + 0.04, places=5)
            self.assertGreater(res.elapsed_seconds, 0.0)
            self.assertGreater(res.peak_process_rss_bytes, 0)
            self.assertEqual(sum(f['excluded_far_pixels'] for f in res.integrated_frames), 0)


@unittest.skipUnless(HAS_OPEN3D and HAS_TRIMESH, 'open3d and trimesh required for M4 GLB tests')
class ExportMeshGLBTests(unittest.TestCase):
    def test_m4_end_to_end_glb_export_and_reimport_validation(self):
        import struct
        import trimesh

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / 'run-glb'
            input_dir = run_dir / 'input'
            fusion_dir = run_dir / 'fusion'
            input_dir.mkdir(parents=True)
            fusion_dir.mkdir(parents=True)

            w, h = 160, 120
            k = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            c0 = np.array([-0.06, 0.0, 0.0])
            c1 = np.array([0.06, 0.0, 0.0])
            d0 = _render_panels_and_rear_depth(c0, w, h, k)
            d1 = _render_panels_and_rear_depth(c1, w, h, k)
            conf = np.ones((1, h, w), dtype=np.float32)

            ext0 = np.column_stack((np.eye(3), -c0))
            ext1 = np.column_stack((np.eye(3), -c1))

            p0 = input_dir / 'window_0000/exports/mini_npz/results.npz'
            p1 = input_dir / 'window_0001/exports/mini_npz/results.npz'
            p0.parent.mkdir(parents=True, exist_ok=True)
            p1.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p0, depth=d0[None], conf=conf, intrinsics=k[None], extrinsics=ext0[None], image=np.zeros((1, h, w, 3), dtype=np.uint8))
            np.savez(p1, depth=d1[None], conf=conf, intrinsics=k[None], extrinsics=ext1[None], image=np.zeros((1, h, w, 3), dtype=np.uint8))
            sha0 = prediction_hash(p0)
            sha1 = prediction_hash(p1)

            (input_dir / 'run.json').write_text(json.dumps({
                'windows': [
                    {'output': 'out/window_0000', 'images': ['f0.png']},
                    {'output': 'out/window_0001', 'images': ['f1.png']},
                ]
            }))
            ident = np.eye(4).tolist()
            (run_dir / 'alignment.json').write_text(json.dumps({
                'windows': [
                    {'index': 0, 'images': ['f0.png'], 'status': 'accepted', 'prediction_sha256': sha0, 'transform_to_first': ident, 'scale_to_first': 1.0},
                    {'index': 1, 'images': ['f1.png'], 'status': 'accepted', 'prediction_sha256': sha1, 'transform_to_first': ident, 'scale_to_first': 1.0},
                ]
            }))
            (fusion_dir / 'summary.json').write_text(json.dumps({
                'frames': [
                    {'image': 'f0.png', 'window': 0, 'frame': 0, 'prediction_sha256': sha0},
                    {'image': 'f1.png', 'window': 1, 'frame': 0, 'prediction_sha256': sha1},
                ],
                'skipped_windows': [],
            }))

            out_dir = root / 'mesh_out'
            report = export_run_mesh(run_dir, out_dir, voxel_size=0.04, sdf_trunc=0.12)
            glb_path = out_dir / 'map.glb'
            report_path = out_dir / 'mesh-report.json'
            self.assertTrue(glb_path.is_file())
            self.assertTrue(report_path.is_file())
            self.assertEqual(prediction_hash(glb_path), report['output']['glb_sha256'])
            self.assertEqual(report['visual_acceptance']['status'], 'pending_mac_inspection')
            self.assertEqual(report['conventions']['scale_status'], 'relative')
            self.assertEqual(report['mesh']['surface_stage'], 'baseline_tsdf')

            # RDF Z > 0 maps to Y-up Z < 0
            self.assertGreater(report['mesh']['bounds_rdf_min'][2], 0.0)
            self.assertLess(report['mesh']['bounds_display_yup_max'][2], 0.0)
            self.assertAlmostEqual(float(np.linalg.det(DISPLAY_BASIS_RDF_TO_YUP)), 1.0, places=9)

            # Inspect raw glTF JSON chunk independently
            raw = glb_path.read_bytes()
            json_len, _ = struct.unpack('<I4s', raw[12:20])
            gltf = json.loads(raw[20:20 + json_len].decode('utf-8'))
            self.assertEqual(gltf['asset']['version'], '2.0')
            self.assertEqual(gltf['extras']['scale_status'], 'relative')
            self.assertEqual(gltf['extras']['source_run_id'], 'run-glb')
            self.assertEqual(gltf['nodes'][0]['name'], 'observed_surface')
            self.assertEqual(len(gltf['buffers']), 1)
            self.assertNotIn('uri', gltf['buffers'][0])
            self.assertFalse(gltf.get('textures'))
            pbr = gltf['materials'][0]['pbrMetallicRoughness']
            self.assertEqual(pbr['baseColorFactor'][0], pbr['baseColorFactor'][1])
            self.assertEqual(pbr['baseColorFactor'][1], pbr['baseColorFactor'][2])
            self.assertEqual(pbr['baseColorFactor'][3], 1.0)
            self.assertEqual(pbr['metallicFactor'], 0.0)

            scene = trimesh.load(glb_path, file_type='glb')
            self.assertIn('observed_surface', scene.geometry)
            self.assertEqual(len(scene.geometry['observed_surface'].faces), report['mesh']['triangle_count'])

    def test_m4_rejects_invalid_primitives_colors_and_rolls_back_failed_export(self):
        import trimesh

        # Point cloud GLB must be rejected by validate_glb_binary
        pc = trimesh.points.PointCloud(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
        pc_glb = pc.export(file_type='glb')
        with self.assertRaisesRegex(ValueError, 'no meshes|mode|scale_status'):
            validate_glb_binary(pc_glb, 2, 0, np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float64), 'x')

        # Mesh with vertex colors and no scale_status must be rejected
        v_rdf = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
        n_rdf = np.array([[0.0, 0.0, -1.0]] * 3)
        v_yup, n_yup = convert_rdf_to_yup(v_rdf, n_rdf)
        tri = trimesh.Trimesh(vertices=v_yup, faces=[[0, 1, 2]], vertex_normals=n_yup,
                              vertex_colors=np.full((3, 4), 200, dtype=np.uint8), process=False)
        colored_glb = tri.export(file_type='glb')
        with self.assertRaisesRegex(ValueError, 'scale_status'):
            validate_glb_binary(colored_glb, 3, 1, np.vstack((v_yup.min(0), v_yup.max(0))), 'run-x')

        # Valid gray GLB passes validate_glb_binary
        valid_glb = build_gray_glb_bytes(v_yup, np.array([[0, 1, 2]]), n_yup, run_id='run-x')
        bounds = np.vstack((v_yup.min(0), v_yup.max(0)))
        # Ensure positive extent on all axes for a 3D box check: test missing Z extent rejection
        with self.assertRaisesRegex(ValueError, 'positive extent'):
            validate_glb_binary(valid_glb, 3, 1, bounds, 'run-x')

        # Atomic rollback check: nonexistent run_dir leaves output_dir unpublished
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'should_not_exist'
            with self.assertRaises(FileNotFoundError):
                export_run_mesh(Path(tmp) / 'missing_run', out_dir)
            self.assertFalse(out_dir.exists())

    def test_m5_preserves_existing_evidence_dir_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / 'run-glb'
            input_dir = run_dir / 'input'
            fusion_dir = run_dir / 'fusion'
            input_dir.mkdir(parents=True)
            fusion_dir.mkdir(parents=True)

            w, h = 160, 120
            k = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            c0 = np.array([-0.06, 0.0, 0.0])
            d0 = _render_panels_and_rear_depth(c0, w, h, k)
            conf = np.ones((1, h, w), dtype=np.float32)
            ext0 = np.column_stack((np.eye(3), -c0))
            p0 = input_dir / 'window_0000/exports/mini_npz/results.npz'
            p0.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p0, depth=d0[None], conf=conf, intrinsics=k[None], extrinsics=ext0[None], image=np.zeros((1, h, w, 3), dtype=np.uint8))
            sha0 = prediction_hash(p0)

            (input_dir / 'run.json').write_text(json.dumps({'windows': [{'output': 'out/window_0000', 'images': ['f0.png']}]}))
            (run_dir / 'alignment.json').write_text(json.dumps({'windows': [{'index': 0, 'images': ['f0.png'], 'status': 'accepted', 'prediction_sha256': sha0, 'transform_to_first': np.eye(4).tolist(), 'scale_to_first': 1.0}]}))
            (fusion_dir / 'summary.json').write_text(json.dumps({'frames': [{'image': 'f0.png', 'window': 0, 'frame': 0, 'prediction_sha256': sha0}], 'skipped_windows': []}))

            out_dir = root / 'v01'
            evidence = out_dir / 'evidence'
            evidence.mkdir(parents=True)
            (evidence / 'note.txt').write_text('keep')

            report = export_run_mesh(run_dir, out_dir, voxel_size=0.04, sdf_trunc=0.12)
            self.assertTrue((out_dir / 'map.glb').is_file())
            self.assertTrue((out_dir / 'mesh-report.json').is_file())
            self.assertEqual((evidence / 'note.txt').read_text(), 'keep')
            self.assertEqual(prediction_hash(out_dir / 'map.glb'), report['output']['glb_sha256'])

            with self.assertRaisesRegex(FileExistsError, 'already contains exported artifacts'):
                validate_parameters(0.04, 0.12, out_dir)

    def test_honors_alignment_sky_and_far_depth_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / 'run-masked'
            input_dir = run_dir / 'input'
            fusion_dir = run_dir / 'fusion'
            input_dir.mkdir(parents=True)
            fusion_dir.mkdir(parents=True)

            h, w = 24, 32
            k = np.array([[40.0, 0.0, 16.0], [0.0, 40.0, 12.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            ext = np.column_stack((np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)))
            depth = np.ones((1, h, w), dtype=np.float32)
            rgb = np.full((1, h, w, 3), 90, dtype=np.uint8)
            depth[0, 0:4, 8:16] = 2.0
            rgb[0, 0:4, 8:16] = (225, 225, 228)   # top-connected sky -> dropped (32 px)
            depth[0, 12:18, 0:4] = 0.9
            rgb[0, 12:18, 0:4] = (235, 232, 225)  # sunlit near wall -> kept
            depth[0, 10:15, 24:28] = 3.5          # far tail > 2.5*med -> dropped (20 px)
            conf = np.ones((1, h, w), dtype=np.float32)

            p0 = input_dir / 'window_0000/exports/mini_npz/results.npz'
            p0.parent.mkdir(parents=True)
            np.savez(p0, depth=depth, conf=conf, intrinsics=k[None], extrinsics=ext[None], image=rgb)
            sha0 = prediction_hash(p0)

            (input_dir / 'run.json').write_text(json.dumps({'windows': [{'output': 'out/window_0000', 'images': ['f0.png']}]}))
            (run_dir / 'alignment.json').write_text(json.dumps({
                'thresholds': {
                    'maximum_depth_median_factor': 2.5,
                    'sky_mask': 'top_connected_bright_low_chroma_far',
                },
                'windows': [{'index': 0, 'images': ['f0.png'], 'status': 'accepted', 'prediction_sha256': sha0,
                             'transform_to_first': np.eye(4).tolist(), 'scale_to_first': 1.0}],
            }))
            (fusion_dir / 'summary.json').write_text(json.dumps({
                'frames': [{'image': 'f0.png', 'window': 0, 'frame': 0, 'prediction_sha256': sha0}],
                'skipped_windows': [],
            }))

            plan = read_accepted_frames(run_dir)
            self.assertEqual(plan.max_depth_median_factor, 2.5)
            self.assertTrue(plan.mask_sky)
            frames = list(iter_accepted_frames(plan))
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].dropped_pixels, 52)
            self.assertEqual(frames[0].valid_pixels, h * w - 52)
            self.assertTrue((frames[0].depth[12:18, 0:4] > 0).all())
            self.assertTrue((frames[0].depth[0:4, 8:16] == 0).all())
            self.assertTrue((frames[0].depth[10:15, 24:28] == 0).all())

    def test_u3_planar_regularization_flattens_corrugated_wall_and_protects_boundaries_and_obstacles(self):
        nx, ny, nz = 9, 9, 11
        xs = np.linspace(0.0, 0.8, nx)
        ys = -np.linspace(0.0, 0.8, ny)  # RDF -Y is up
        zs = np.linspace(0.0, 1.0, nz)

        verts: list[list[float]] = []
        floor_idx = np.zeros((nx, nz), dtype=np.int64)
        for ix, x in enumerate(xs):
            for iz, z in enumerate(zs):
                ripple = 0.015 * np.sin(2.5 * ix + 1.7 * iz) if (0 < ix < nx - 1 and 0 < iz < nz - 1) else 0.0
                floor_idx[ix, iz] = len(verts)
                verts.append([float(x), float(ripple), float(z)])

        wall_idx = np.zeros((ny, nz), dtype=np.int64)
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                if iy == 0:
                    # Share the exact 90-degree junction line with floor edge ix=0
                    wall_idx[iy, iz] = floor_idx[0, iz]
                else:
                    ripple = 0.015 * np.cos(2.3 * iy - 1.9 * iz) if (0 < iy < ny - 1 and 0 < iz < nz - 1) else 0.0
                    wall_idx[iy, iz] = len(verts)
                    verts.append([float(ripple), float(y), float(z)])

        faces: list[list[int]] = []
        for ix in range(nx - 1):
            for iz in range(nz - 1):
                v00, v10 = int(floor_idx[ix, iz]), int(floor_idx[ix + 1, iz])
                v01, v11 = int(floor_idx[ix, iz + 1]), int(floor_idx[ix + 1, iz + 1])
                faces.append([v00, v10, v01])
                faces.append([v10, v11, v01])
        for iy in range(ny - 1):
            for iz in range(nz - 1):
                v00, v10 = int(wall_idx[iy, iz]), int(wall_idx[iy + 1, iz])
                v01, v11 = int(wall_idx[iy, iz + 1]), int(wall_idx[iy + 1, iz + 1])
                faces.append([v00, v01, v10])
                faces.append([v01, v11, v10])

        # Small 3D obstacle box disconnected from floor/wall (< min_patch_triangles) sitting inside corridor
        obs_start = len(verts)
        for dx, dy, dz in (
            (0.10, -0.02, 0.40), (0.22, -0.02, 0.40), (0.22, -0.18, 0.40), (0.10, -0.18, 0.40),
            (0.10, -0.02, 0.60), (0.22, -0.02, 0.60), (0.22, -0.18, 0.60), (0.10, -0.18, 0.60),
        ):
            verts.append([dx, dy, dz])
        obs_end = len(verts)
        for a, b, c in (
            (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
            (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
            (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0),
        ):
            faces.append([obs_start + a, obs_start + b, obs_start + c])

        verts_arr = np.asarray(verts, dtype=np.float64)
        faces_arr = np.asarray(faces, dtype=np.int64)
        normals_arr = np.zeros_like(verts_arr)
        tri = verts_arr[faces_arr]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        np.add.at(normals_arr, faces_arr[:, 0], cr)
        np.add.at(normals_arr, faces_arr[:, 1], cr)
        np.add.at(normals_arr, faces_arr[:, 2], cr)
        normals_arr /= np.linalg.norm(normals_arr, axis=1, keepdims=True)

        surface = ExtractedSurface(
            vertices_rdf=verts_arr,
            faces=faces_arr,
            normals_rdf=normals_arr,
            raw_vertex_count=len(verts_arr),
            raw_triangle_count=len(faces_arr),
        )
        cams = np.array([[0.4, -0.35, 0.2], [0.4, -0.35, 0.8]], dtype=np.float64)
        result = regularize_planar_patches(surface, voxel_size=0.04, camera_centers_rdf=cams, min_patch_triangles=40)

        self.assertEqual(result.accepted_patches, 2)
        self.assertGreater(result.moved_vertices, 50)
        self.assertLessEqual(result.max_vertex_displacement, 0.04 + 1e-9)
        self.assertLess(result.median_planar_residual_after_voxels, result.median_planar_residual_before_voxels * 0.2)
        self.assertEqual(len(result.surface.faces), len(faces_arr))

        # Protected 90-degree junction edge (floor_idx[0, :]) and obstacle vertices must not move
        np.testing.assert_allclose(result.surface.vertices_rdf[floor_idx[0, :]], verts_arr[floor_idx[0, :]], atol=1e-12)
        np.testing.assert_allclose(result.surface.vertices_rdf[obs_start:obs_end], verts_arr[obs_start:obs_end], atol=1e-12)
        self.assertIsNotNone(result.ground_plane_rdf)
        self.assertTrue(result.ground_plane_rdf['cameras_above_ground'])

    def test_auto_scale_from_reference_depth_d(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / 'run-auto'
            input_dir = run_dir / 'input'
            fusion_dir = run_dir / 'fusion'
            input_dir.mkdir(parents=True)
            fusion_dir.mkdir(parents=True)

            w, h = 160, 120
            k = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            c0 = np.array([-0.06, 0.0, 0.0])
            d0 = _render_panels_and_rear_depth(c0, w, h, k)
            conf = np.ones((1, h, w), dtype=np.float32)
            ext0 = np.column_stack((np.eye(3), -c0))
            p0 = input_dir / 'window_0000/exports/mini_npz/results.npz'
            p0.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p0, depth=d0[None], conf=conf, intrinsics=k[None], extrinsics=ext0[None], image=np.zeros((1, h, w, 3), dtype=np.uint8))
            sha0 = prediction_hash(p0)

            (input_dir / 'run.json').write_text(json.dumps({'windows': [{'output': 'out/window_0000', 'images': ['f0.png']}]}))
            (run_dir / 'alignment.json').write_text(json.dumps({'windows': [{'index': 0, 'images': ['f0.png'], 'status': 'accepted', 'prediction_sha256': sha0, 'transform_to_first': np.eye(4).tolist(), 'scale_to_first': 1.0}]}))
            (fusion_dir / 'summary.json').write_text(json.dumps({'frames': [{'image': 'f0.png', 'window': 0, 'frame': 0, 'prediction_sha256': sha0}], 'skipped_windows': []}))

            plan = read_accepted_frames(run_dir)
            ref_d, contributing = compute_reference_depth(plan)
            self.assertTrue(math.isfinite(ref_d) and ref_d > 0.0)
            self.assertEqual(len(contributing), 1)
            self.assertEqual(contributing[0]['image'], 'f0.png')

            out_dir = root / 'auto_mesh'
            report = export_run_mesh(
                run_dir,
                out_dir,
                auto_scale=True,
                voxel_size_over_d=FROZEN_VOXEL_SIZE_OVER_D,
                simplify_planes=True,
            )
            self.assertEqual(report['scale_selection']['mode'], 'auto_ratio_d')
            self.assertAlmostEqual(report['scale_selection']['band_to_voxel_ratio'], 3.0, places=3)
            self.assertTrue((out_dir / 'map.glb').is_file())

    def test_reads_robust_selected_segment_and_rejects_unbridged_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / 'run-seg'
            input_dir = run_dir / 'input'
            fusion_dir = run_dir / 'fusion'
            input_dir.mkdir(parents=True)
            fusion_dir.mkdir(parents=True)

            d = np.ones((3, 4, 4), dtype=np.float32) * 2.0
            c = np.ones((3, 4, 4), dtype=np.float32)
            sha0 = _write_npz(input_dir / 'window_0000/exports/mini_npz/results.npz', d, c)
            sha1 = _write_npz(input_dir / 'window_0001/exports/mini_npz/results.npz', d, c)
            sha2 = _write_npz(input_dir / 'window_0002/exports/mini_npz/results.npz', d, c)
            ident = np.eye(4).tolist()

            (input_dir / 'run.json').write_text(json.dumps({
                'windows': [
                    {'output': 'out/window_0000', 'images': ['x0', 'x1', 'x2']},
                    {'output': 'out/window_0001', 'images': ['a', 'b', 'c']},
                    {'output': 'out/window_0002', 'images': ['b', 'c', 'd']},
                ]
            }))
            (run_dir / 'alignment.json').write_text(json.dumps({
                'status': 'failed',
                'selected_segment': {'root_window': 1, 'accepted_windows': [1, 2], 'bridged_windows': {}},
                'windows': [
                    {'index': 0, 'images': ['x0', 'x1', 'x2'], 'status': 'rejected', 'reason': 'outside'},
                    {'index': 1, 'images': ['a', 'b', 'c'], 'status': 'accepted', 'prediction_sha256': sha1, 'transform_to_first': ident, 'scale_to_first': 1.0},
                    {'index': 2, 'images': ['b', 'c', 'd'], 'status': 'accepted', 'prediction_sha256': sha2, 'transform_to_first': ident, 'scale_to_first': 1.0},
                ],
            }))
            (fusion_dir / 'summary.json').write_text(json.dumps({
                'frames': [
                    {'image': 'a', 'window': 1, 'frame': 0, 'prediction_sha256': sha1},
                    {'image': 'b', 'window': 1, 'frame': 1, 'prediction_sha256': sha1},
                    {'image': 'c', 'window': 1, 'frame': 2, 'prediction_sha256': sha1},
                    {'image': 'd', 'window': 2, 'frame': 2, 'prediction_sha256': sha2},
                ],
                'skipped_windows': [{'index': 0, 'status': 'rejected', 'reason': 'outside'}],
            }))
            plan = read_accepted_frames(run_dir)
            self.assertEqual(plan.accepted_windows, 2)
            self.assertEqual(plan.accepted_frames, 4)

            # Reject if consecutive accepted windows share < 2 frames
            bad_align = json.loads((run_dir / 'alignment.json').read_text())
            bad_align['selected_segment'] = {'root_window': 0, 'accepted_windows': [0, 2], 'bridged_windows': {}}
            bad_align['windows'][0] = {'index': 0, 'images': ['x0', 'x1', 'x2'], 'status': 'accepted', 'prediction_sha256': sha0, 'transform_to_first': ident, 'scale_to_first': 1.0}
            bad_align['windows'][1] = {'index': 1, 'images': ['a', 'b', 'c'], 'status': 'rejected', 'reason': 'bad'}
            (run_dir / 'alignment.json').write_text(json.dumps(bad_align))
            with self.assertRaisesRegex(ValueError, 'share fewer than 2 images'):
                read_accepted_frames(run_dir)


if __name__ == '__main__':
    unittest.main()
