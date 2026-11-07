"""Inspect labeled NYU v2 metadata and write a scene-disjoint split manifest."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


TARGET_FIELD = "rawDepths"
VALIDATION_FRACTION = 0.2
SEED = 42


def _scene_name(file: h5py.File, reference: h5py.Reference) -> str:
    if not reference:
        raise ValueError("scenes contains a null HDF5 reference")
    value = np.asarray(file[reference][()])
    if value.dtype.kind not in "ui" or value.ndim > 2:
        raise ValueError("scenes references must contain MATLAB character codes")
    name = "".join(chr(int(code)) for code in value.reshape(-1) if code)
    if not name:
        raise ValueError("scenes contains an empty scene name")
    return name


def build_manifest(dataset_path: Path, splits_path: Path, seed: int = SEED) -> dict:
    """Validate NYU v2 HDF5 metadata and return a deterministic scene split."""
    with h5py.File(dataset_path, "r") as file:
        for field in ("images", TARGET_FIELD, "scenes"):
            if field not in file:
                raise ValueError(f"dataset is missing required field {field!r}")
        target = file[TARGET_FIELD]
        if target.ndim != 3 or not np.issubdtype(target.dtype, np.floating):
            raise ValueError("rawDepths must be a 3D floating-point HDF5 array")
        sample_count = target.shape[0]
        images = file["images"]
        if images.shape != (sample_count, 3, *target.shape[1:]) or images.dtype != np.uint8:
            raise ValueError("images must contain matching uint8 RGB frames")
        scene_data = file["scenes"]
        if scene_data.shape != (1, sample_count) or scene_data.dtype.kind != "O":
            raise ValueError("scenes must be a 1-by-sample-count MATLAB reference array")
        refs = scene_data[0]
        scenes = [_scene_name(file, refs[index]) for index in range(sample_count)]

    split_data = loadmat(splits_path)
    if "trainNdxs" not in split_data or "testNdxs" not in split_data:
        raise ValueError("splits.mat must contain trainNdxs and testNdxs")
    train = np.asarray(split_data["trainNdxs"]).reshape(-1)
    test = np.asarray(split_data["testNdxs"]).reshape(-1)
    if train.dtype.kind not in "iu" or test.dtype.kind not in "iu":
        raise ValueError("official split indices must be integers")
    if not len(train) or not len(test):
        raise ValueError("official train and test splits must both be non-empty")
    if (np.any(train < 1) or np.any(test < 1) or np.any(train > sample_count)
            or np.any(test > sample_count)):
        raise ValueError("official split indices are outside the dataset bounds")
    if len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test):
        raise ValueError("official split indices must be unique")
    if set(train.tolist()) & set(test.tolist()):
        raise ValueError("official train and test sample indices overlap")
    if set(train.tolist()) | set(test.tolist()) != set(range(1, sample_count + 1)):
        raise ValueError("official splits must cover every dataset sample")

    train_scenes = {scenes[index - 1] for index in train}
    test_scenes = {scenes[index - 1] for index in test}
    if train_scenes & test_scenes:
        raise ValueError("official train and test scenes overlap")
    ordered_train_scenes = sorted(train_scenes)
    if len(ordered_train_scenes) < 2:
        raise ValueError("at least two official training scenes are required")
    validation_count = max(1, round(len(ordered_train_scenes) * VALIDATION_FRACTION))
    validation_scenes = set(
        np.random.default_rng(seed).choice(ordered_train_scenes, size=validation_count, replace=False).tolist()
    )
    scene_assignments = {
        scene: ("validation" if scene in validation_scenes else "train")
        for scene in ordered_train_scenes
    }
    scene_assignments.update({scene: "test" for scene in sorted(test_scenes)})

    samples = []
    for index, scene in enumerate(scenes, start=1):
        samples.append({"index": index, "scene": scene, "split": scene_assignments[scene], "target_field": TARGET_FIELD})
    counts = {split: sum(sample["split"] == split for sample in samples) for split in ("train", "validation", "test")}
    return {
        "source": {"dataset": str(dataset_path), "official_splits": str(splits_path)},
        "target_field": TARGET_FIELD,
        "validation_fraction": VALIDATION_FRACTION,
        "seed": seed,
        "counts": {
            "samples": len(samples),
            "scenes": len(scene_assignments),
            "by_split": counts,
            "scenes_by_split": {
                split: sum(value == split for value in scene_assignments.values())
                for split in ("train", "validation", "test")
            },
        },
        "scene_assignments": scene_assignments,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="nyu_depth_v2_labeled.mat")
    parser.add_argument("splits", type=Path, help="official splits.mat")
    parser.add_argument("output", type=Path, help="new manifest JSON path")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        manifest = build_manifest(args.dataset, args.splits, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(manifest, output, indent=2)
            output.write("\n")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Wrote {len(manifest['samples'])} samples to {args.output}")


if __name__ == "__main__":
    main()
