"""Unit tests for dynamic person and moving-vehicle masking (V3)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from align_da3 import prediction_hash  # noqa: E402
from mask_da3 import (  # noqa: E402
    build_frame_masks_from_detections,
    classify_vehicle_motion,
    load_frame_mask,
)

HAS_OPEN3D = importlib.util.find_spec("open3d") is not None
if HAS_OPEN3D:
    from export_da3_mesh import export_run_mesh  # noqa: E402


def _make_synthetic_pinhole(w: int = 80, h: int = 60, fx: float = 80.0) -> np.ndarray:
    return np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _render_box_depth(
    base_depth: float,
    w: int,
    h: int,
    k: np.ndarray,
    cam_x: float,
    box_x_range: tuple[float, float] | None,
    box_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render depth map of a Z=base_depth wall with an optional foreground box."""
    depth = np.full((h, w), base_depth, dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    if box_x_range is not None:
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        y_grid, x_grid = np.indices((h, w))
        x_world = ((x_grid - cx) / fx) * box_z + cam_x
        y_world = ((y_grid - cy) / fy) * box_z
        in_box = (
            (x_world >= box_x_range[0])
            & (x_world <= box_x_range[1])
            & (y_world >= -0.45)
            & (y_world <= 0.45)
        )
        depth[in_box] = box_z
        mask[in_box] = True
    return depth, mask


class MaskDa3Tests(unittest.TestCase):
    def test_grid_projection_and_carried_accessory_attachment(self) -> None:
        h_src, w_src = 120, 160
        h_p, w_p = 30, 40

        person_prob = np.zeros((h_src, w_src), dtype=np.float32)
        person_prob[20:100, 30:70] = 0.9

        # Backpack overlapping person halo
        bag_near = np.zeros((h_src, w_src), dtype=np.float32)
        bag_near[40:70, 65:80] = 0.9

        # Isolated bag far away from any person
        bag_far = np.zeros((h_src, w_src), dtype=np.float32)
        bag_far[40:70, 130:150] = 0.9

        car_prob = np.zeros((h_src, w_src), dtype=np.float32)
        car_prob[60:90, 95:115] = 0.9  # small curb-parked car (<20% area)

        train_prob = np.zeros((h_src, w_src), dtype=np.float32)
        train_prob[0:100, 0:90] = 0.9  # storefront false-positive as COCO train (7)

        truck_prob = np.zeros((h_src, w_src), dtype=np.float32)
        truck_prob[10:115, 70:155] = 0.9  # large foreground van (>=20% area)

        built = build_frame_masks_from_detections(
            [
                {"label": 1, "score": 0.95, "prob": person_prob},
                {"label": 27, "score": 0.85, "prob": bag_near},
                {"label": 27, "score": 0.85, "prob": bag_far},
                {"label": 7, "score": 0.95, "prob": train_prob},
                {"label": 3, "score": 0.92, "prob": car_prob},
                {"label": 8, "score": 0.92, "prob": truck_prob},
            ],
            target_shape=(h_p, w_p),
            dilation_px=1,
        )
        self.assertEqual(built["person_mask"].shape, (h_p, w_p))
        self.assertEqual(built["vehicle_instances"].shape, (2, h_p, w_p))
        # Near bag is attached to person_mask; far bag is not
        self.assertTrue(built["person_mask"][13, 18])
        self.assertFalse(built["person_mask"][13, 35])
        # COCO train (7) is ignored; large foreground truck (>=20%) is in align_exclude
        self.assertFalse(built["align_exclude"][2, 2])
        self.assertTrue(built["align_exclude"][15, 28])

    def test_classify_parked_vs_moving_vehicle_3d(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            input_dir = run_dir / "input"
            win_dir = input_dir / "window_0000" / "exports" / "mini_npz"
            masks_dir = run_dir / "masks"
            win_dir.mkdir(parents=True)
            masks_dir.mkdir(parents=True)

            w, h = 80, 60
            k = _make_synthetic_pinhole(w, h, fx=80.0)
            cam_xs = [0.0, 0.25, 0.50, 0.75]
            images = [str(run_dir / f"frame_{i:02d}.png") for i in range(4)]

            depths, confs, ints, exts, rgbs = [], [], [], [], []
            mask_frames = []
            for i, cx_pos in enumerate(cam_xs):
                d_wall, parked_m = _render_box_depth(4.0, w, h, k, cx_pos, (-1.1, -0.3), 2.0)
                if i == 0:
                    d_van, moving_m = _render_box_depth(4.0, w, h, k, cx_pos, (0.3, 1.1), 1.8)
                    d_wall[moving_m] = d_van[moving_m]
                    insts = np.stack([parked_m, moving_m], axis=0)
                    labels = np.array([3, 8], dtype=np.int32)
                    scores = np.array([0.95, 0.92], dtype=np.float32)
                else:
                    insts = np.stack([parked_m], axis=0)
                    labels = np.array([3], dtype=np.int32)
                    scores = np.array([0.95], dtype=np.float32)

                depths.append(d_wall)
                confs.append(np.ones((h, w), dtype=np.float32))
                ints.append(k)
                ext = np.eye(3, 4, dtype=np.float32)
                ext[0, 3] = -cx_pos
                exts.append(ext)
                rgbs.append(np.full((h, w, 3), 128, dtype=np.uint8))

                union_m = np.any(insts, axis=0)
                mask_file = f"mask_{i:04d}.npz"
                np.savez_compressed(
                    masks_dir / mask_file,
                    align_exclude=union_m,
                    fusion_exclude=union_m,
                    person_mask=np.zeros((h, w), dtype=bool),
                    moving_vehicle_mask=union_m,
                    parked_vehicle_mask=np.zeros((h, w), dtype=bool),
                    vehicle_instances=insts,
                    vehicle_labels=labels,
                    vehicle_scores=scores,
                )
                mask_frames.append({
                    "index": i,
                    "image": images[i],
                    "image_name": Path(images[i]).name,
                    "mask_file": mask_file,
                    "persons": 0,
                    "vehicles": len(insts),
                    "moving_vehicles": len(insts),
                    "parked_vehicles": 0,
                    "ambiguous_vehicles": 0,
                    "align_masked_pixels": int(union_m.sum()),
                    "fusion_masked_pixels": int(union_m.sum()),
                    "align_masked_ratio": 0.1,
                    "fusion_masked_ratio": 0.1,
                    "vehicle_decisions": [],
                })

            npz_path = win_dir / "results.npz"
            np.savez_compressed(
                npz_path,
                depth=np.stack(depths, axis=0),
                conf=np.stack(confs, axis=0),
                intrinsics=np.stack(ints, axis=0),
                extrinsics=np.stack(exts, axis=0),
                image=np.stack(rgbs, axis=0),
            )
            (input_dir / "run.json").write_text(json.dumps({
                "windows": [{"images": images, "output": "window_0000"}]
            }))
            align_path = run_dir / "alignment.json"
            align_path.write_text(json.dumps({
                "status": "ok",
                "thresholds": {"dynamic_mask": True, "masks_dir": str(masks_dir)},
                "windows": [{
                    "index": 0,
                    "images": images,
                    "status": "accepted",
                    "prediction_sha256": prediction_hash(npz_path),
                    "transform_to_first": np.eye(4).tolist(),
                    "scale_to_first": 1.0,
                }],
            }))
            (run_dir / "frames.json").write_text(json.dumps({
                "duration_seconds": 1.0,
                "frames": [{"image": img, "source_index": i, "timestamp_seconds": i * 0.25} for i, img in enumerate(images)],
            }))
            (masks_dir / "masks.json").write_text(json.dumps({
                "version": 1,
                "stage": "segmented",
                "target_shape": [h, w],
                "dilation_px": 1,
                "summary": {"total_frames": 4},
                "frames": mask_frames,
            }))

            classified = classify_vehicle_motion(run_dir, align_path, masks_dir)
            decisions_f0 = classified["frames"][0]["vehicle_decisions"]
            self.assertEqual(decisions_f0[0]["status"], "parked")
            self.assertEqual(decisions_f0[1]["status"], "moving")

            fusion_excl_0 = load_frame_mask(masks_dir, images[0], "fusion_exclude", (h, w))
            parked_0 = load_frame_mask(masks_dir, images[0], "parked_vehicle_mask", (h, w))
            self.assertTrue(parked_0.any())
            self.assertFalse((fusion_excl_0 & parked_0).any())

    @unittest.skipUnless(HAS_OPEN3D, "open3d is required for TSDF background recovery test")
    def test_tsdf_recovers_background_behind_masked_person(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            input_dir = run_dir / "input"
            win_dir = input_dir / "window_0000" / "exports" / "mini_npz"
            fusion_dir = run_dir / "fusion"
            masks_dir = run_dir / "masks"
            mesh_out = run_dir / "mesh"
            win_dir.mkdir(parents=True)
            fusion_dir.mkdir(parents=True)
            masks_dir.mkdir(parents=True)

            w, h = 80, 60
            k = _make_synthetic_pinhole(w, h, fx=80.0)
            cam_xs = [0.0, 0.15, 0.30]
            images = [str(run_dir / f"frame_{i:02d}.png") for i in range(3)]
            depths, confs, ints, exts, rgbs = [], [], [], [], []
            mask_frames = []
            for i, cx_pos in enumerate(cam_xs):
                if i == 1:
                    d_wall, person_m = _render_box_depth(3.0, w, h, k, cx_pos, (-0.3, 0.3), 1.2)
                else:
                    d_wall, person_m = _render_box_depth(3.0, w, h, k, cx_pos, None, 1.2)
                # Add a slanted ground strip on the bottom rows so the TSDF mesh has positive 3D extent
                d_wall[45:, :] = np.linspace(2.6, 2.0, h - 45, dtype=np.float32)[:, None]
                depths.append(d_wall)
                confs.append(np.ones((h, w), dtype=np.float32))
                ints.append(k)
                ext = np.eye(3, 4, dtype=np.float32)
                ext[0, 3] = -cx_pos
                exts.append(ext)
                rgbs.append(np.full((h, w, 3), 128, dtype=np.uint8))

                mask_file = f"mask_{i:04d}.npz"
                np.savez_compressed(
                    masks_dir / mask_file,
                    align_exclude=person_m,
                    fusion_exclude=person_m,
                    person_mask=person_m,
                    moving_vehicle_mask=np.zeros((h, w), dtype=bool),
                    parked_vehicle_mask=np.zeros((h, w), dtype=bool),
                )
                mask_frames.append({
                    "index": i,
                    "image": images[i],
                    "image_name": Path(images[i]).name,
                    "mask_file": mask_file,
                    "persons": 1 if i == 1 else 0,
                    "vehicles": 0,
                    "moving_vehicles": 0,
                    "parked_vehicles": 0,
                    "ambiguous_vehicles": 0,
                })

            npz_path = win_dir / "results.npz"
            np.savez_compressed(
                npz_path,
                depth=np.stack(depths, axis=0),
                conf=np.stack(confs, axis=0),
                intrinsics=np.stack(ints, axis=0),
                extrinsics=np.stack(exts, axis=0),
                image=np.stack(rgbs, axis=0),
            )
            run_manifest = {"windows": [{"images": images, "output": "window_0000"}]}
            (input_dir / "run.json").write_text(json.dumps(run_manifest))
            align_report = {
                "status": "ok",
                "thresholds": {"dynamic_mask": True, "masks_dir": str(masks_dir)},
                "windows": [{
                    "index": 0,
                    "images": images,
                    "status": "accepted",
                    "prediction_sha256": prediction_hash(npz_path),
                    "transform_to_first": np.eye(4).tolist(),
                    "scale_to_first": 1.0,
                }],
            }
            (run_dir / "alignment.json").write_text(json.dumps(align_report))
            (fusion_dir / "run.json").write_text(json.dumps(run_manifest))
            (fusion_dir / "alignment.json").write_text(json.dumps(align_report))
            (fusion_dir / "summary.json").write_text(json.dumps({
                "skipped_windows": [],
                "frames": [
                    {
                        "image": img,
                        "window": 0,
                        "frame": i,
                        "prediction_sha256": align_report["windows"][0]["prediction_sha256"],
                        "data": f"frame_{i:04d}.npz",
                    }
                    for i, img in enumerate(images)
                ],
            }))
            (masks_dir / "masks.json").write_text(json.dumps({
                "version": 1,
                "stage": "classified",
                "target_shape": [h, w],
                "summary": {"total_frames": 3, "frames_with_persons": 1},
                "frames": mask_frames,
            }))

            report = export_run_mesh(
                run_dir,
                mesh_out,
                voxel_size=0.08,
                sdf_trunc=0.24,
                run_id="tsdf-mask-test",
                clean_surface=True,
            )
            self.assertGreater(report["mesh"]["triangle_count"], 10)
            self.assertTrue(report["parameters"]["clean_surface"])
            # Wall is at Z=3.0 and ground strip >=2.0; masked person was at Z=1.2
            self.assertGreater(report["mesh"]["bounds_rdf_min"][2], 1.8)


if __name__ == "__main__":
    unittest.main()
