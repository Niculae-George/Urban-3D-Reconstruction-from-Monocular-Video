"""Reproject metric depth into a camera-frame PLY point cloud."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def load_depth(path: Path, format: str, scale_to_meters: float | None) -> np.ndarray:
    if format == "tum-png":
        if scale_to_meters is not None:
            raise ValueError("--scale-to-meters applies only to .npy input")
        with Image.open(path) as image:
            depth = np.asarray(image)
        if depth.dtype != np.uint16 or depth.ndim != 2:
            raise ValueError("TUM depth PNG must be a single-channel uint16 image")
        return depth.astype(np.float64) / 5000.0

    if scale_to_meters is None or not np.isfinite(scale_to_meters) or scale_to_meters <= 0:
        raise ValueError(".npy input requires a positive finite --scale-to-meters")
    depth = np.load(path, allow_pickle=False)
    if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError(".npy depth must be a 2D floating-point array")
    return depth.astype(np.float64) * scale_to_meters


def reproject_depth(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    if depth.ndim != 2:
        raise ValueError("depth must be a 2D array")
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
        raise ValueError("intrinsics must be finite and fx, fy must be positive")

    v, u = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    return np.column_stack(((u[valid] - cx) * z / fx, (v[valid] - cy) * z / fy, z))


def write_ply(path: Path, points: np.ndarray) -> None:
    with path.open("x", encoding="ascii", newline="\n") as ply:
        ply.write("ply\nformat ascii 1.0\n")
        ply.write(f"element vertex {len(points)}\n")
        ply.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(ply, points, fmt="%.9g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth", type=Path)
    parser.add_argument("output", type=Path, help="new PLY path; existing files are never overwritten")
    parser.add_argument("--format", choices=("tum-png", "npy"), required=True)
    parser.add_argument("--scale-to-meters", type=float, help="required for .npy; multiply stored values by this")
    parser.add_argument("--fx", type=float, required=True)
    parser.add_argument("--fy", type=float, required=True)
    parser.add_argument("--cx", type=float, required=True)
    parser.add_argument("--cy", type=float, required=True)
    args = parser.parse_args()
    try:
        depth = load_depth(args.depth, args.format, args.scale_to_meters)
        points = reproject_depth(depth, args.fx, args.fy, args.cx, args.cy)
        write_ply(args.output, points)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {len(points)} points to {args.output}")


if __name__ == "__main__":
    main()
