"""Reconstruct bounded overlapping RGB windows using Depth Anything 3 Small."""

import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", help="Ordered RGB frames")
    parser.add_argument("--images-json", type=Path, help="JSON list of ordered RGB frame paths")
    parser.add_argument("--model", type=Path, required=True, help="Local DA3 Small snapshot")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--window-size", type=int, default=4, help="Frames per inference window (default: 4)")
    parser.add_argument("--stride", type=int, default=2, help="Frames between windows (alignment requires at least two shared frames; default: 2)")
    parser.add_argument("--process-res", type=int, default=504, help="DA3 processing resolution, minimum 14 (default: 504)")
    parser.add_argument("--ref-view-strategy", choices=("middle", "saddle_balanced"), default="middle",
                        help="DA3 reference-view selection strategy (default: middle)")
    parser.add_argument("--skip-window-glb", action="store_true",
                        help="Skip per-window debug GLB export to save disk and time on long clips")
    args = parser.parse_args()

    if args.images_json:
        if args.images:
            parser.error("Provide images or --images-json, not both")
        try:
            images = json.loads(args.images_json.read_text())
            if not isinstance(images, list) or not all(isinstance(x, str) and x for x in images):
                raise ValueError("Expected a JSON list of image paths")
            args.images = [Path(image) for image in images]
        except (OSError, ValueError) as error:
            parser.error(f"Cannot read image list: {error}")

    if len(args.images) < 2:
        parser.error("Provide at least two RGB frames")
    if args.window_size < 2 or args.window_size > len(args.images):
        parser.error("Window size must be between 2 and the number of frames")
    if args.stride < 1 or args.stride >= args.window_size:
        parser.error("Stride must be between 1 and window size minus 1")
    if args.process_res < 14:
        parser.error("Process resolution must be at least 14")
    for image in args.images:
        if not image.is_file():
            parser.error(f"Image does not exist: {image}")
    if not args.model.is_dir():
        parser.error(f"Model directory does not exist: {args.model}")
    if args.output.exists():
        parser.error("Use a new output directory")

    import numpy as np
    import torch
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.export.glb import export_to_glb

    if not torch.cuda.is_available():
        parser.error("CUDA is not available")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = DepthAnything3.from_pretrained(str(args.model)).to("cuda")
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    pairs = []
    starts = list(range(0, len(args.images) - args.window_size + 1, args.stride))
    if starts[-1] != len(args.images) - args.window_size:
        starts.append(len(args.images) - args.window_size)
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    for index in starts:
        torch.cuda.reset_peak_memory_stats()
        pair_start = time.perf_counter()
        prefix = "pair" if args.window_size == 2 and args.stride == 1 else "window"
        pair_dir = args.output / f"{prefix}_{index:04d}"
        prediction = model.inference(
            image=[str(image) for image in args.images[index:index + args.window_size]],
            ref_view_strategy=args.ref_view_strategy,
            process_res=args.process_res,
        )
        raw_dir = pair_dir / "exports" / "mini_npz"
        raw_dir.mkdir(parents=True)
        arrays = {"depth": prediction.depth, "image": prediction.processed_images}
        arrays.update({name: value for name in ("conf", "intrinsics", "extrinsics")
                       if (value := getattr(prediction, name)) is not None})
        np.savez_compressed(raw_dir / "results.npz", **arrays)
        if not args.skip_window_glb:
            export_to_glb(prediction, export_dir=str(pair_dir))
        del prediction, arrays
        torch.cuda.synchronize()
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        peak_allocated = max(peak_allocated, allocated)
        peak_reserved = max(peak_reserved, reserved)
        pairs.append({
            "frame_indices": list(range(index, index + args.window_size)),
            "peak_cuda_allocated_bytes": allocated,
            "peak_cuda_reserved_bytes": reserved,
            "images": [str(image.resolve()) for image in args.images[index:index + args.window_size]],
            "output": str(pair_dir),
            "inference_and_export_seconds": time.perf_counter() - pair_start,
        })
    finished = time.perf_counter()
    result = {
        "pairs": pairs,
        "window_size": args.window_size,
        "stride": args.stride,
        "process_res": args.process_res,
        "ref_view_strategy": args.ref_view_strategy,
        "export_format": "synchronous raw mini_npz and glb",
        "timing_scope": "Model load and preprocessing, inference, and export; excludes Python imports, sequence fusion, and display",
        "model": str(args.model.resolve()),
        "device": torch.cuda.get_device_name(),
        "model_load_seconds": loaded - start,
        "all_pairs_seconds": finished - loaded,
        "total_seconds": finished - start,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "depth_scale": "relative",
    }
    (args.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
