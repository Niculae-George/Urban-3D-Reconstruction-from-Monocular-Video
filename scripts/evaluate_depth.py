"""Evaluate metric predicted depth against a TUM uint16 depth PNG."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def evaluate_depth(predicted: np.ndarray, reference_raw: np.ndarray) -> tuple[float, float, int]:
    if predicted.ndim != 2 or reference_raw.ndim != 2:
        raise ValueError("predicted and reference depth must be 2D arrays")
    if predicted.shape != reference_raw.shape:
        raise ValueError("predicted and reference depth must have the same shape")
    if reference_raw.dtype != np.uint16:
        raise ValueError("TUM reference depth must be uint16")

    valid = reference_raw != 0
    count = int(np.count_nonzero(valid))
    if count == 0:
        raise ValueError("reference depth contains no valid pixels")
    if not np.issubdtype(predicted.dtype, np.floating):
        raise ValueError("predicted depth must contain floating-point metric values")
    values = predicted[valid]
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("predictions must be finite and positive on valid reference pixels")

    reference = reference_raw[valid].astype(np.float64) / 5000.0
    error = values.astype(np.float64) - reference
    return float(np.mean(np.abs(error) / reference)), float(np.sqrt(np.mean(error**2))), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predicted", type=Path, help="metric predicted depth .npy file")
    parser.add_argument("reference", type=Path, help="matching TUM uint16 depth PNG")
    args = parser.parse_args()
    try:
        predicted = np.load(args.predicted, allow_pickle=False)
        with Image.open(args.reference) as image:
            reference = np.asarray(image)
        abs_rel, rmse, count = evaluate_depth(predicted, reference)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Valid pixels: {count}")
    print(f"AbsRel: {abs_rel:.6f}")
    print(f"RMSE (m): {rmse:.6f}")


if __name__ == "__main__":
    main()
