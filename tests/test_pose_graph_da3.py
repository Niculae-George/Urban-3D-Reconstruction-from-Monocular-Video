"""Unit tests for Sim(3) pose-graph optimization, ground-height priors, and feature bridging (V4)."""

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from align_da3 import prediction_hash  # noqa: E402
from pose_graph_da3 import (  # noqa: E402
    optimize_sim3_pose_graph,
    sim3_compose,
    sim3_edge_residual,
    sim3_exp,
    sim3_inverse,
    sim3_log,
)

HAS_OPEN3D = importlib.util.find_spec("open3d") is not None
if HAS_OPEN3D:
    from export_da3_mesh import read_accepted_frames  # noqa: E402


def _make_sim3(rotvec: tuple[float, float, float], trans: tuple[float, float, float], scale: float) -> np.ndarray:
    return sim3_exp(np.array([*rotvec, *trans, math.log(scale)], dtype=np.float64))


class PoseGraphDa3Tests(unittest.TestCase):
    def test_sim3_log_exp_roundtrip_and_composition(self) -> None:
        t_a = _make_sim3((0.15, -0.25, 0.35), (1.2, -0.4, 2.5), 1.37)
        t_b = _make_sim3((-0.1, 0.4, -0.2), (-0.5, 1.1, 0.8), 0.78)
        xi = sim3_log(t_a)
        t_a_rt = sim3_exp(xi)
        self.assertTrue(np.allclose(t_a, t_a_rt, atol=1e-9))
        self.assertTrue(np.allclose(sim3_compose(t_a, sim3_inverse(t_a)), np.eye(4), atol=1e-9))

        t_ab = sim3_compose(sim3_inverse(t_a), t_b)
        res = sim3_edge_residual(t_a, t_b, t_ab)
        self.assertTrue(np.allclose(res, np.zeros(7), atol=1e-9))

    def test_pose_graph_eliminates_synthetic_open_loop_scale_drift(self) -> None:
        n = 20
        node_ids = list(range(n))
        # Ground truth: constant forward motion at true scale 1.0
        true_transforms = {i: _make_sim3((0.0, 0.02 * i, 0.0), (0.0, 0.0, 0.5 * i), 1.0) for i in node_ids}
        # Biased sequential hops: -4% scale drift per hop => 0.96^19 = 0.460x cumulative drift
        edges = []
        init_transforms = {0: np.eye(4, dtype=np.float64)}
        for i in range(n - 1):
            t_rel_true = sim3_compose(sim3_inverse(true_transforms[i]), true_transforms[i + 1])
            t_bias = _make_sim3((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.96)
            t_rel_meas = sim3_compose(t_rel_true, t_bias)
            edges.append({"src": i, "dst": i + 1, "transform": t_rel_meas, "weight": 1.0, "kind": "sequential"})
            init_transforms[i + 1] = sim3_compose(init_transforms[i], t_rel_meas)

        ground_heights = {i: {"h_local": 0.15, "inlier_ratio": 0.6, "abs_ny": 1.0} for i in node_ids}
        opt_transforms, stats = optimize_sim3_pose_graph(
            node_ids=node_ids,
            root_id=0,
            init_transforms=init_transforms,
            edges=edges,
            ground_heights=ground_heights,
        )
        self.assertTrue(stats["optimized"])
        self.assertGreater(stats["cam_height_cv_before"], 0.20)
        self.assertLess(stats["cam_height_cv_after"], 0.05)
        final_scale = float(np.cbrt(np.linalg.det(opt_transforms[n - 1][:3, :3])))
        self.assertLess(abs(final_scale - 1.0), 0.15)

    def test_pose_graph_loop_closure_closes_square_trajectory(self) -> None:
        n = 16
        node_ids = list(range(n))
        true_transforms = {}
        for i in node_ids:
            angle = (2.0 * math.pi * i) / n
            x = 2.0 * math.cos(angle) - 2.0
            z = 2.0 * math.sin(angle)
            true_transforms[i] = _make_sim3((0.0, angle, 0.0), (x, 0.0, z), 1.0)

        edges = []
        init_transforms = {0: np.eye(4, dtype=np.float64)}
        drift_hop = _make_sim3((0.0, 0.015, 0.0), (0.04, 0.0, 0.02), 0.97)
        for i in range(n - 1):
            t_rel_true = sim3_compose(sim3_inverse(true_transforms[i]), true_transforms[i + 1])
            t_rel_meas = sim3_compose(t_rel_true, drift_hop)
            edges.append({"src": i, "dst": i + 1, "transform": t_rel_meas, "weight": 1.0, "kind": "sequential"})
            init_transforms[i + 1] = sim3_compose(init_transforms[i], t_rel_meas)

        # True loop closure edge (15 -> 0)
        t_loop_true = sim3_compose(sim3_inverse(true_transforms[n - 1]), true_transforms[0])
        edges.append({"src": n - 1, "dst": 0, "transform": t_loop_true, "weight": 1.2, "kind": "loop"})

        err_before = float(np.linalg.norm(init_transforms[n - 1][:3, 3] - true_transforms[n - 1][:3, 3]))
        opt_transforms, stats = optimize_sim3_pose_graph(
            node_ids=node_ids,
            root_id=0,
            init_transforms=init_transforms,
            edges=edges,
            ground_heights=None,
        )
        err_after = float(np.linalg.norm(opt_transforms[n - 1][:3, 3] - true_transforms[n - 1][:3, 3]))
        self.assertTrue(stats["optimized"])
        self.assertEqual(stats["loop_closures_accepted"], 1)
        self.assertLess(err_after, 0.1 * err_before)

    @unittest.skipUnless(HAS_OPEN3D, "open3d required for export_da3_mesh reader test")
    def test_feature_bridge_validation_in_export_da3_mesh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            input_dir = run_dir / "input"
            fusion_dir = run_dir / "fusion"
            fusion_dir.mkdir(parents=True)

            win_entries = []
            shas = []
            for w in range(3):
                wdir = input_dir / f"window_{w:04d}" / "exports" / "mini_npz"
                wdir.mkdir(parents=True)
                npz_path = wdir / "results.npz"
                imgs = [f"img_{w}_{k}.png" for k in range(3)]
                np.savez_compressed(
                    npz_path,
                    depth=np.ones((3, 8, 8), dtype=np.float32),
                    conf=np.ones((3, 8, 8), dtype=np.float32),
                    intrinsics=np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy(),
                    extrinsics=np.broadcast_to(np.eye(3, 4, dtype=np.float32), (3, 3, 4)).copy(),
                    image=np.zeros((3, 8, 8, 3), dtype=np.uint8),
                )
                win_entries.append({"images": imgs, "output": f"window_{w:04d}"})
                shas.append(prediction_hash(npz_path))

            manifest = {"windows": win_entries}
            (input_dir / "run.json").write_text(json.dumps(manifest))
            alignment = {
                "status": "failed",
                "selected_segment": {"root_window": 0, "accepted_windows": [0, 2]},
                "windows": [
                    {
                        "index": 0,
                        "images": win_entries[0]["images"],
                        "status": "accepted",
                        "prediction_sha256": shas[0],
                        "transform_to_first": np.eye(4).tolist(),
                        "scale_to_first": 1.0,
                    },
                    {
                        "index": 1,
                        "images": win_entries[1]["images"],
                        "status": "rejected",
                        "reason": "feature-bridged over single failed window",
                    },
                    {
                        "index": 2,
                        "images": win_entries[2]["images"],
                        "status": "accepted",
                        "prediction_sha256": shas[2],
                        "transform_to_first": np.eye(4).tolist(),
                        "scale_to_first": 1.0,
                        "feature_bridged_from": 0,
                        "feature_bridge": {"inliers": 32, "inlier_ratio": 0.75},
                    },
                ],
            }
            (run_dir / "alignment.json").write_text(json.dumps(alignment))
            (fusion_dir / "run.json").write_text(json.dumps(manifest))
            (fusion_dir / "alignment.json").write_text(json.dumps(alignment))
            frames = []
            for w_idx, sha in ((0, shas[0]), (2, shas[2])):
                for f_idx, img in enumerate(win_entries[w_idx]["images"]):
                    frames.append({
                        "image": img,
                        "window": w_idx,
                        "frame": f_idx,
                        "prediction_sha256": sha,
                        "data": f"frame_{len(frames):04d}.npz",
                    })
            (fusion_dir / "summary.json").write_text(json.dumps({
                "skipped_windows": [{"index": 1, "status": "rejected", "reason": "feature-bridged over single failed window"}],
                "frames": frames,
            }))

            plan = read_accepted_frames(run_dir, run_id="fb-test")
            self.assertEqual(plan.accepted_windows, 2)
            self.assertEqual(plan.accepted_frames, 6)


if __name__ == "__main__":
    unittest.main()
