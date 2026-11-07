"""Estimate monocular depth; model output is not verified metric axial depth."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache/huggingface"))

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


CHECKPOINT = "depth-anything/Depth-Anything-V2-Small-hf"
METRIC_INDOOR_CHECKPOINT = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def checkpoint_for_model(model: str) -> str:
    return METRIC_INDOOR_CHECKPOINT if model == "metric-indoor" else CHECKPOINT


def load_depth_model(model_name: str, device: str):
    checkpoint = checkpoint_for_model(model_name)
    processor = AutoImageProcessor.from_pretrained(checkpoint, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(checkpoint).to(device).eval()
    return processor, model


def estimate_depth(image: Image.Image, processor, model, device: str) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    inputs = {key: value.to(device) for key, value in processor(images=image, return_tensors="pt").items()}
    with torch.inference_mode():
        prediction = model(**inputs).predicted_depth
        depth = F.interpolate(
            prediction.unsqueeze(1), size=(image.height, image.width), mode="bicubic", align_corners=False
        )[0, 0].float().cpu().numpy()
    return depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--model", choices=["relative", "metric-indoor"], default="relative")
    parser.add_argument("--heatmap", action="store_true", help="Also save depth_heatmap.png")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Use a new or empty output directory")
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available")

    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    processor, model = load_depth_model(args.model, device)
    depth = estimate_depth(image, processor, model, device)

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "depth.npy", depth)
    if args.heatmap:
        low, high = float(depth.min()), float(depth.max())
        normalized = (
            np.zeros(depth.shape, dtype=np.uint8)
            if high == low
            else ((depth - low) * (255 / (high - low))).astype(np.uint8)
        )
        # Compact blue-cyan-yellow-red ramp for visual inspection; depth.npy retains raw predictions.
        x = normalized.astype(np.float32) / 255
        heatmap = np.stack(
            (
                np.clip(1.5 - np.abs(4 * x - 3), 0, 1),
                np.clip(1.5 - np.abs(4 * x - 2), 0, 1),
                np.clip(1.5 - np.abs(4 * x - 1), 0, 1),
            ),
            axis=-1,
        )
        Image.fromarray((heatmap * 255).astype(np.uint8)).save(args.output / "depth_heatmap.png")
    output_kind = "relative depth" if args.model == "relative" else "metric-indoor model depth prediction"
    print(f"Saved {output_kind} to {args.output.resolve() / 'depth.npy'}")


if __name__ == "__main__":
    main()
