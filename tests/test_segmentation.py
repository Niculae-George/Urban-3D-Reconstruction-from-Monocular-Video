import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

from scripts.segment_image import boundaries, class_mapping, export_results, predict


class SegmentationTests(unittest.TestCase):
    def test_mapping_and_incompatible_labels(self):
        self.assertEqual(class_mapping({0: "road", 1: "wall", 2: "building", 3: "person", 4: "house"}).tolist(), [1, 0, 2, 3, 2])
        with self.assertRaises(ValueError):
            class_mapping({0: "LABEL_0"})

    def test_boundaries_include_occlusion_but_not_image_border(self):
        mask = np.full((5, 5), 2, dtype=np.uint8)
        self.assertFalse(boundaries(mask).any())
        mask[2, 2] = 3
        edge = boundaries(mask)
        self.assertEqual(int(edge.sum()), 5)
        self.assertTrue(edge[2, 2])
        self.assertFalse(edge[0].any())

    def test_probability_grouping_precedes_argmax(self):
        class FixedModel:
            config = SimpleNamespace(id2label={0: "road", 1: "building", 2: "person", 3: "house"})

            def __call__(self, **inputs):
                # Road is strongest individual label, but building + house wins.
                return SimpleNamespace(logits=torch.tensor([0.4, 0.3, 0.01, 0.29]).log().reshape(1, 4, 1, 1))

        processor = SegformerImageProcessor(size={"height": 32, "width": 32}, do_reduce_labels=False)
        image = Image.new("RGB", (9, 7))
        mask, probabilities = predict(image, processor, FixedModel(), "cpu")
        self.assertTrue((mask == 2).all())
        np.testing.assert_allclose(probabilities.sum(axis=0), 1, atol=1e-6)

    def test_real_model_forward_and_exports(self):
        torch.manual_seed(0)
        config = SegformerConfig(
            depths=[1, 1, 1, 1], hidden_sizes=[8, 16, 32, 64],
            num_attention_heads=[1, 2, 4, 8], sr_ratios=[8, 4, 2, 1],
            decoder_hidden_size=16,
            id2label={0: "road", 1: "building", 2: "person", 3: "sky"},
        )
        model = SegformerForSemanticSegmentation(config).eval()
        processor = SegformerImageProcessor(size={"height": 32, "width": 32}, do_reduce_labels=False)
        image = Image.new("RGB", (19, 13), "gray")
        mask, probabilities = predict(image, processor, model, "cpu")
        self.assertEqual(mask.shape, (13, 19))
        self.assertEqual(probabilities.shape, (4, 13, 19))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "result"
            export_results(image, mask, probabilities, output, {})
            with Image.open(output / "mask.png") as saved:
                np.testing.assert_array_equal(np.asarray(saved), mask)
            with np.load(output / "probabilities.npz") as saved:
                np.testing.assert_array_equal(saved["probabilities"], probabilities)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(sum(report["pixel_counts"].values()), 19 * 13)
            with self.assertRaises(ValueError):
                export_results(image, mask, probabilities, output, {})


if __name__ == "__main__":
    unittest.main()
