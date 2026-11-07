"""Fine-tune the metric Depth Anything V2 indoor neck and head on NYU rawDepths."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache/huggingface"))

import h5py
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


CHECKPOINT = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
TARGET_FIELD = "rawDepths"
SPLITS = {"train", "validation", "test"}


def load_manifest(path: Path) -> tuple[dict, Path, list[dict], list[dict]]:
    """Validate scene split integrity and return data path plus train/validation samples."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("target_field") != TARGET_FIELD:
        raise ValueError(f"manifest target_field must be {TARGET_FIELD!r}")
    source = payload.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("dataset"), str):
        raise ValueError("manifest source.dataset must be a path string")
    data_path = Path(source["dataset"])
    if not data_path.is_absolute():
        data_path = path.parent / data_path
    if not data_path.is_file():
        raise ValueError(f"dataset file does not exist: {data_path}")

    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("manifest samples must be a non-empty list")
    indexes: set[int] = set()
    scenes: dict[str, set[str]] = {split: set() for split in SPLITS}
    selected: dict[str, list[dict]] = {"train": [], "validation": []}
    assignments = payload.get("scene_assignments")
    if not isinstance(assignments, dict):
        raise ValueError("manifest scene_assignments must be an object")
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("manifest samples must contain objects")
        index, scene, split = sample.get("index"), sample.get("scene"), sample.get("split")
        if isinstance(index, bool) or not isinstance(index, int) or index < 1 or index in indexes:
            raise ValueError("manifest sample indices must be unique positive 1-based integers")
        if not isinstance(scene, str) or not scene or split not in SPLITS:
            raise ValueError("manifest sample must contain a scene and valid split")
        if sample.get("target_field") != TARGET_FIELD:
            raise ValueError(f"all samples must use target_field {TARGET_FIELD!r}")
        if assignments.get(scene) != split:
            raise ValueError(f"scene assignment disagrees with sample split for {scene!r}")
        indexes.add(index)
        scenes[split].add(scene)
        if split in selected:
            selected[split].append(sample)

    if not selected["train"] or not selected["validation"]:
        raise ValueError("manifest must contain train and validation samples")
    if scenes["train"] & scenes["validation"] or scenes["test"] & (scenes["train"] | scenes["validation"]):
        raise ValueError("train, validation, and test scenes must be disjoint")
    return payload, data_path, selected["train"], selected["validation"]


class NYUDepthDataset(Dataset):
    """Read aligned RGB and raw meter-depth samples from the labeled NYU HDF5 file."""

    def __init__(self, data_path: Path, samples: list[dict]):
        self.data_path = data_path
        self.samples = samples
        self._file = None
        self._pid = None
        with h5py.File(data_path, "r") as file:
            if "images" not in file or TARGET_FIELD not in file:
                raise ValueError("NYU HDF5 file must contain images and rawDepths")
            images, depths = file["images"], file[TARGET_FIELD]
            if images.ndim != 4 or images.shape[1] != 3 or images.dtype != np.uint8:
                raise ValueError("images must be uint8 with HDF5 shape (N, 3, W, H)")
            if depths.ndim != 3 or not np.issubdtype(depths.dtype, np.floating):
                raise ValueError("rawDepths must be a floating-point HDF5 array with shape (N, W, H)")
            if images.shape[0] != depths.shape[0] or images.shape[2:] != depths.shape[1:]:
                raise ValueError("images and rawDepths sample and spatial dimensions must match")
            self.sample_count = images.shape[0]
        if any(sample["index"] > self.sample_count for sample in samples):
            raise ValueError("manifest sample index exceeds the NYU HDF5 sample count")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, position: int) -> tuple[Image.Image, torch.Tensor]:
        if self._file is None or self._pid != os.getpid():
            self.close()
            self._file = h5py.File(self.data_path, "r")
            self._pid = os.getpid()
        index = self.samples[position]["index"] - 1
        rgb = np.asarray(self._file["images"][index]).transpose(2, 1, 0)
        depth = np.asarray(self._file[TARGET_FIELD][index]).T
        if rgb.shape[:2] != depth.shape:
            raise ValueError(f"RGB/depth dimensions differ for 1-based sample {index + 1}")
        return Image.fromarray(np.ascontiguousarray(rgb), mode="RGB"), torch.from_numpy(
            np.ascontiguousarray(depth, dtype=np.float32)
        )

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._pid = None

    def __del__(self):
        self.close()


def silog_loss(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None,
               variance_weight: float = 0.85, epsilon: float = 1e-6) -> torch.Tensor:
    """Compute masked metric scale-invariant log loss; invalid targets never enter the reduction."""
    if predicted.shape != target.shape:
        raise ValueError("predicted and target depth shapes must match")
    valid = torch.isfinite(target) & (target > 0)
    if mask is not None:
        if mask.shape != target.shape:
            raise ValueError("mask shape must match depth tensors")
        valid &= mask.bool()
    if not torch.any(valid):
        raise ValueError("depth target contains no valid pixels")
    values = predicted.float()[valid]
    if not torch.isfinite(values).all() or torch.any(values <= 0):
        raise ValueError("predicted depth must be finite and positive on valid target pixels")
    difference = torch.log(values.clamp_min(epsilon)) - torch.log(target.float()[valid].clamp_min(epsilon))
    mean = difference.mean()
    variance = (difference.square().mean() - variance_weight * mean.square()).clamp_min(0)
    return torch.sqrt(variance + epsilon)


def depth_metrics(predicted: torch.Tensor, target: torch.Tensor) -> tuple[dict[str, float], int]:
    """Compute pixel-weighted AbsRel, RMSE in meters, and delta1 on valid raw depth pixels."""
    if predicted.shape != target.shape:
        raise ValueError("predicted and target depth shapes must match")
    valid = torch.isfinite(target) & (target > 0)
    if not torch.any(valid):
        raise ValueError("depth target contains no valid pixels")
    prediction, reference = predicted.float()[valid], target.float()[valid]
    if not torch.isfinite(prediction).all() or torch.any(prediction <= 0):
        raise ValueError("predicted depth must be finite and positive on valid target pixels")
    error = prediction - reference
    ratio = torch.maximum(prediction / reference, reference / prediction)
    return {
        "abs_rel": float((error.abs() / reference).mean().item()),
        "rmse_m": float(error.square().mean().sqrt().item()),
        "delta1": float((ratio < 1.25).float().mean().item()),
    }, int(valid.sum().item())


def _single_item(batch):
    return batch[0]


def _predict_original_size(model, processor, image: Image.Image, target: torch.Tensor,
                           device: torch.device) -> torch.Tensor:
    inputs = {key: value.to(device) for key, value in processor(images=image, return_tensors="pt").items()}
    prediction = model(**inputs).predicted_depth
    if prediction.shape[-2:] != target.shape:
        prediction = F.interpolate(
            prediction.unsqueeze(1), size=target.shape, mode="bilinear", align_corners=False
        ).squeeze(1)
    return prediction


def _run_epoch(model, processor, loader, device, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    model.backbone.eval()
    loss_sum = 0.0
    batches = 0
    abs_rel_sum = rmse_sq_sum = delta1_sum = 0.0
    valid_pixels = 0
    for image, target in loader:
        target = target.to(device).unsqueeze(0)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = _predict_original_size(model, processor, image, target[0], device)
            loss = silog_loss(prediction, target)
            if training:
                loss.backward()
                optimizer.step()
        metrics, count = depth_metrics(prediction.detach(), target[0])
        loss_sum += float(loss.detach().item())
        batches += 1
        abs_rel_sum += metrics["abs_rel"] * count
        rmse_sq_sum += metrics["rmse_m"] ** 2 * count
        delta1_sum += metrics["delta1"] * count
        valid_pixels += count
    if not batches or not valid_pixels:
        raise ValueError("epoch has no usable samples or valid depth pixels")
    return {
        "loss": loss_sum / batches,
        "abs_rel": abs_rel_sum / valid_pixels,
        "rmse_m": (rmse_sq_sum / valid_pixels) ** 0.5,
        "delta1": delta1_sum / valid_pixels,
        "valid_pixels": valid_pixels,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def train(manifest_path: Path, output: Path, epochs: int, learning_rate: float,
          weight_decay: float, seed: int, device_name: str) -> None:
    if epochs < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("epochs and learning rate must be positive; weight decay cannot be negative")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output must be a new or empty directory")
    manifest_path = manifest_path.resolve()
    manifest, data_path, train_samples, validation_samples = load_manifest(manifest_path)
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    device = torch.device(device_name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_dataset = NYUDepthDataset(data_path, train_samples)
    validation_dataset = NYUDepthDataset(data_path, validation_samples)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=0, collate_fn=_single_item)
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False, num_workers=0,
                                   collate_fn=_single_item)
    processor = AutoImageProcessor.from_pretrained(CHECKPOINT, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(CHECKPOINT).to(device)
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate, weight_decay=weight_decay)

    output.mkdir(parents=True, exist_ok=True)
    manifest_bytes = manifest_path.read_bytes()
    run_config = {
        "checkpoint": CHECKPOINT,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "dataset": str(data_path),
        "target_field": TARGET_FIELD,
        "seed": seed,
        "epochs": epochs,
        "batch_size": 1,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "loss": "silog",
        "silog_variance_weight": 0.85,
        "silog_epsilon": 1e-6,
        "train_samples": len(train_samples),
        "validation_samples": len(validation_samples),
        "device": str(device),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
    }
    _write_json(output / "config.json", run_config)
    best_abs_rel = float("inf")
    try:
        with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
            for epoch in range(1, epochs + 1):
                train_metrics = _run_epoch(model, processor, train_loader, device, optimizer)
                validation_metrics = _run_epoch(model, processor, validation_loader, device)
                row = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
                log.write(json.dumps(row, sort_keys=True) + "\n")
                log.flush()
                print(json.dumps(row, sort_keys=True), flush=True)
                if validation_metrics["abs_rel"] < best_abs_rel:
                    best_abs_rel = validation_metrics["abs_rel"]
                    temporary = output / "best.pt.tmp"
                    torch.save({
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "validation": validation_metrics,
                        "config": run_config,
                    }, temporary)
                    temporary.replace(output / "best.pt")
    finally:
        train_dataset.close()
        validation_dataset.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True, help="maximum number of training epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    try:
        train(args.manifest, args.output, args.epochs, args.learning_rate, args.weight_decay,
              args.seed, args.device)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
