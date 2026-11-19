import contextlib
import io
import json
import sys
import tempfile
import types
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.reconstruct_da3 import main


class ReconstructDa3Tests(unittest.TestCase):
    def test_rejects_existing_output_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = [root / f"frame{index}.png" for index in range(4)]
            for image in images:
                image.touch()
            model = root / "model"
            model.mkdir()
            output = root / "output"
            output.mkdir()

            with patch.object(sys, "argv", ["reconstruct_da3", *map(str, images), "--model", str(model), "--output", str(output)]):
                with self.assertRaises(SystemExit) as error:
                    main()

            self.assertEqual(error.exception.code, 2)

    def test_rejects_invalid_window_arguments(self):
        for options in (["--window-size", "1"], ["--window-size", "7"],
                        ["--stride", "0"], ["--stride", "4"],
                        ["--process-res", "0"], ["--process-res", "-1"], ["--process-res", "13"],
                        ["--process-res", "abc"]):
            with self.subTest(options=options), patch.object(
                sys, "argv", ["reconstruct_da3", "a", "b", "c", "d", "e", "f", "--model", "model",
                              "--output", "output", *options]
            ), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_window_grouping_includes_tail(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = [root / f"frame{index}.png" for index in range(9)]
            for image in images:
                image.touch()
            model_dir = root / "model"
            model_dir.mkdir()
            output = root / "output"
            model = Mock()
            model.to.return_value = model
            model.inference.return_value = types.SimpleNamespace(
                depth=np.ones((2, 1, 1)), processed_images=np.zeros((2, 1, 1, 3)),
                conf=None, intrinsics=None, extrinsics=None,
            )
            glb = types.ModuleType("depth_anything_3.utils.export.glb")
            glb.export_to_glb = Mock()
            api = types.ModuleType("depth_anything_3.api")
            api.DepthAnything3 = Mock(from_pretrained=Mock(return_value=model))
            package = types.ModuleType("depth_anything_3")
            package.__path__ = []
            torch = types.ModuleType("torch")
            torch.cuda = Mock(is_available=Mock(return_value=True),
                              get_device_name=Mock(return_value="mock CUDA"),
                              max_memory_allocated=Mock(return_value=0),
                              max_memory_reserved=Mock(return_value=0))
            with (
                patch.object(sys, "argv", ["reconstruct_da3", *map(str, images), "--model", str(model_dir),
                                           "--output", str(output), "--ref-view-strategy", "saddle_balanced",
                                           "--process-res", "700"]),
                patch.dict(sys.modules, {"torch": torch, "depth_anything_3": package, "depth_anything_3.api": api,
                                         "depth_anything_3.utils": types.ModuleType("depth_anything_3.utils"),
                                         "depth_anything_3.utils.export": types.ModuleType("depth_anything_3.utils.export"),
                                         "depth_anything_3.utils.export.glb": glb}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()
            result = json.loads((output / "run.json").read_text())
            self.assertEqual([window["frame_indices"] for window in result["pairs"]],
                             [[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7], [5, 6, 7, 8]])
            self.assertEqual((result["window_size"], result["stride"]), (4, 2))
            self.assertEqual(result["ref_view_strategy"], "saddle_balanced")
            self.assertEqual(result["process_res"], 700)
            self.assertEqual([call.kwargs["image"] for call in model.inference.call_args_list],
                             [[str(image) for image in images[start:start + 4]] for start in (0, 2, 4, 5)])
            self.assertTrue(all(call.kwargs["ref_view_strategy"] == "saddle_balanced"
                                for call in model.inference.call_args_list))
            self.assertTrue(all(call.kwargs["process_res"] == 700 for call in model.inference.call_args_list))

    def test_runs_overlapping_pairs_with_one_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = [root / f"frame{index}.png" for index in range(3)]
            for image in images:
                image.touch()
            model_dir = root / "model"
            model_dir.mkdir()
            output = root / "output"

            model = Mock()
            model.to.return_value = model
            model.inference.return_value = types.SimpleNamespace(
                depth=np.ones((2, 1, 1)), processed_images=np.zeros((2, 1, 1, 3)),
                conf=None, intrinsics=None, extrinsics=None,
            )
            glb = types.ModuleType("depth_anything_3.utils.export.glb")
            glb.export_to_glb = Mock(side_effect=lambda prediction, **kwargs: prediction.depth.fill(9))

            def inference(**kwargs):
                self.assertEqual(kwargs["ref_view_strategy"], "middle")
                self.assertEqual(kwargs["process_res"], 504)
                return model.inference.return_value

            model.inference.side_effect = inference
            depth_anything = types.ModuleType("depth_anything_3")
            depth_anything.__path__ = []
            api = types.ModuleType("depth_anything_3.api")
            api.DepthAnything3 = Mock(from_pretrained=Mock(return_value=model))
            torch = types.ModuleType("torch")
            torch.cuda = Mock(
                is_available=Mock(return_value=True),
                get_device_name=Mock(return_value="mock CUDA"),
                max_memory_allocated=Mock(return_value=0),
                max_memory_reserved=Mock(return_value=0),
            )

            with (
                patch.object(sys, "argv", ["reconstruct_da3", *map(str, images), "--model", str(model_dir), "--output", str(output), "--window-size", "2", "--stride", "1"]),
                patch.dict(sys.modules, {"torch": torch, "depth_anything_3": depth_anything, "depth_anything_3.api": api,
                                         "depth_anything_3.utils": types.ModuleType("depth_anything_3.utils"),
                                         "depth_anything_3.utils.export": types.ModuleType("depth_anything_3.utils.export"),
                                         "depth_anything_3.utils.export.glb": glb}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()
                failed_output = root / "failed"
                with patch.object(sys, "argv", ["reconstruct_da3", *map(str, images), "--model", str(model_dir), "--output", str(failed_output), "--window-size", "2", "--stride", "1"]), patch.object(np, "savez_compressed", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        main()
                self.assertFalse((failed_output / "run.json").exists())

            with np.load(output / "pair_0000" / "exports" / "mini_npz" / "results.npz") as raw:
                self.assertEqual(raw["depth"][0, 0, 0], 1)
                self.assertIn("image", raw.files)
            self.assertEqual(api.DepthAnything3.from_pretrained.call_count, 2)
            self.assertEqual(
                [call.kwargs["image"] for call in model.inference.call_args_list[:2]],
                [[str(images[0]), str(images[1])], [str(images[1]), str(images[2])]],
            )
            self.assertEqual(
                [call.kwargs["export_dir"] for call in glb.export_to_glb.call_args_list],
                [str(output / "pair_0000"), str(output / "pair_0001")],
            )
            self.assertTrue((output / "run.json").is_file())
            self.assertEqual(len(json.loads((output / "run.json").read_text())["pairs"]), 2)
            self.assertEqual(json.loads((output / "run.json").read_text())["process_res"], 504)


if __name__ == "__main__":
    unittest.main()
