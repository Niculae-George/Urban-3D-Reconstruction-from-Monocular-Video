"""Evaluate metric-indoor depth predictions on a TUM RGB-D sequence."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.estimate_depth import estimate_depth, load_depth_model
from scripts.evaluate_depth import evaluate_depth


def read_associations(path: Path) -> list[tuple[float, str]]:
    entries = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"{path}:{line_number}: expected timestamp and filename")
        try:
            timestamp = float(fields[0])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid timestamp") from error
        if not np.isfinite(timestamp):
            raise ValueError(f"{path}:{line_number}: timestamp must be finite")
        entries.append((timestamp, fields[1]))
    return entries


def match_timestamps(rgb: list[tuple[float, str]], depth: list[tuple[float, str]], max_delta: float = 0.020):
    """Greedily select closest timestamp edges; ties sort by RGB then depth timestamp."""
    if max_delta < 0 or not np.isfinite(max_delta):
        raise ValueError("max_delta must be finite and non-negative")
    sorted_rgb = sorted(enumerate(rgb), key=lambda item: (item[1][0], item[0]))
    sorted_depth = sorted(enumerate(depth), key=lambda item: (item[1][0], item[0]))
    candidates = []
    start = 0
    for ri, (rt, _) in sorted_rgb:
        while start < len(sorted_depth) and sorted_depth[start][1][0] < rt - max_delta:
            start += 1
        di = start
        while di < len(sorted_depth) and sorted_depth[di][1][0] <= rt + max_delta:
            original_di, (dt, _) = sorted_depth[di]
            candidates.append((abs(rt - dt), rt, dt, ri, original_di))
            di += 1
    candidates.sort()
    used_rgb, used_depth, pairs = set(), set(), []
    for delta, rt, dt, ri, di in candidates:
        if ri not in used_rgb and di not in used_depth:
            used_rgb.add(ri)
            used_depth.add(di)
            pairs.append((rt, rgb[ri][1], dt, depth[di][1], delta))
    return sorted(pairs, key=lambda pair: (pair[0], pair[2])), used_rgb, used_depth


def frame_average(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot aggregate an empty evaluation")
    return {
        "frame_count": len(rows),
        "valid_pixels_total": sum(row["valid_pixels"] for row in rows),
        "abs_rel_frame_average": float(np.mean([row["abs_rel"] for row in rows])),
        "rmse_m_frame_average": float(np.mean([row["rmse_m"] for row in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="TUM sequence root containing rgb.txt, depth.txt and image paths")
    parser.add_argument("--output", type=Path, required=True, help="new JSON path; existing files are never overwritten")
    parser.add_argument("--stride", type=int, default=1, help="evaluate every Nth matched pair after timestamp sorting")
    parser.add_argument("--max-delta", type=float, default=0.020, help="maximum timestamp difference in seconds")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError(f"output already exists: {args.output}")
        if args.stride < 1:
            raise ValueError("stride must be at least 1")
        if not args.sequence.is_dir():
            raise ValueError(f"sequence directory does not exist: {args.sequence}")
        rgb = read_associations(args.sequence / "rgb.txt")
        depth = read_associations(args.sequence / "depth.txt")
        pairs, used_rgb, used_depth = match_timestamps(rgb, depth, args.max_delta)
        selected = pairs[::args.stride]
        if not selected:
            raise ValueError("no timestamp-matched frames to evaluate")

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available")
        processor, model = load_depth_model("metric-indoor", device)
        rows = []
        for rgb_time, rgb_name, depth_time, depth_name, delta in selected:
            rgb_path, depth_path = args.sequence / rgb_name, args.sequence / depth_name
            with Image.open(rgb_path) as image:
                predicted = estimate_depth(image, processor, model, device)
            with Image.open(depth_path) as image:
                reference = np.asarray(image)
            abs_rel, rmse, valid_pixels = evaluate_depth(predicted, reference)
            rows.append({
                "rgb_timestamp": rgb_time,
                "depth_timestamp": depth_time,
                "timestamp_delta_s": delta,
                "rgb_path": rgb_name,
                "depth_path": depth_name,
                "valid_pixels": valid_pixels,
                "abs_rel": abs_rel,
                "rmse_m": rmse,
            })
        result = {
            "model": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
            "device": device,
            "matching": {
                "algorithm": "all timestamp pairs within max_delta sorted by (absolute delta, RGB timestamp, depth timestamp); accept edge only when neither frame was used",
                "max_delta_s": args.max_delta,
                "rgb_frame_count": len(rgb),
                "depth_frame_count": len(depth),
                "matched_pair_count": len(pairs),
                "sampled_pair_count": len(selected),
                "stride": args.stride,
                "unpaired_rgb": [name for i, (_, name) in enumerate(rgb) if i not in used_rgb],
                "unpaired_depth": [name for i, (_, name) in enumerate(depth) if i not in used_depth],
            },
            "aggregation": "unweighted arithmetic mean of per-frame metrics; no reference fitting",
            "frames": rows,
            "aggregate": frame_average(rows),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Wrote evaluation: {args.output}")


if __name__ == "__main__":
    main()
