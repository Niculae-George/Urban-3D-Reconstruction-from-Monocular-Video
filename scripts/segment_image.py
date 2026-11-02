"""Pretrained SegFormer demo; no Mapillary training or hidden-surface completion."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache/huggingface"))

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


CHECKPOINT = "nvidia/segformer-b0-finetuned-ade-512-512"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models/pretrained/segformer-b0-ade20k"
CLASSES = {0: "rest", 1: "road", 2: "building", 3: "person"}
# ADE20K distinguishes several types of buildings. Walls/fences remain 'rest'.
TARGETS = {"road": 1, "building": 2, "house": 2, "skyscraper": 2, "hovel": 2, "person": 3}
COLORS = np.array([[70, 70, 70], [128, 64, 128], [70, 130, 180], [220, 20, 60]], dtype=np.uint8)


def class_mapping(id2label):
    """Fail rather than silently interpreting incompatible checkpoint labels."""
    names = {int(index): name.strip().lower() for index, name in id2label.items()}
    if sorted(names) != list(range(len(names))):
        raise ValueError("Checkpoint labels must have contiguous IDs starting at zero")
    missing = {"road", "building", "person"} - set(names.values())
    if missing:
        raise ValueError(f"Checkpoint missing required classes: {sorted(missing)}")
    return torch.tensor([TARGETS.get(names[i], 0) for i in range(len(names))])


def boundaries(mask):
    """Mark both sides of a four-neighbour class transition, without image border."""
    edge = np.zeros(mask.shape, dtype=bool)
    horizontal = mask[:, 1:] != mask[:, :-1]
    vertical = mask[1:, :] != mask[:-1, :]
    edge[:, 1:] |= horizontal
    edge[:, :-1] |= horizontal
    edge[1:, :] |= vertical
    edge[:-1, :] |= vertical
    return edge


def predict(image, processor, model, device):
    inputs = processor(images=image, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in inputs.items()}
    mapping = class_mapping(model.config.id2label).to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits
        original = logits.softmax(dim=1)
        # Sum probabilities BEFORE argmax: multiple ADE labels map to the same class.
        grouped = torch.zeros((1, 4, *logits.shape[-2:]), device=device, dtype=original.dtype)
        grouped.index_add_(1, mapping, original)
        # Upsample four channels rather than 150 to bound memory for large photographs.
        grouped = F.interpolate(grouped, size=(image.height, image.width), mode="bilinear", align_corners=False)
        probabilities = grouped[0].cpu().numpy()
    return probabilities.argmax(axis=0).astype(np.uint8), probabilities


def export_results(image, mask, probabilities, output, metadata):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    rgb = np.asarray(image)
    colored = COLORS[mask]
    edge = boundaries(mask)
    overlay = (0.55 * rgb + 0.45 * colored).astype(np.uint8)
    overlay[edge] = [255, 255, 0]
    Image.fromarray(mask).save(output / "mask.png")
    Image.fromarray(colored).save(output / "mask_color.png")
    Image.fromarray(overlay).save(output / "overlay.png")
    Image.fromarray(edge.astype(np.uint8) * 255).save(output / "contours.png")
    Image.fromarray((mask == 3).astype(np.uint8) * 255).save(output / "person_mask.png")
    np.savez_compressed(output / "probabilities.npz", probabilities=probabilities)
    report = {
        **metadata,
        "classes": CLASSES,
        "width": image.width,
        "height": image.height,
        "pixel_counts": {name: int((mask == index).sum()) for index, name in CLASSES.items()},
        "probabilities_axes": "class,height,width",
        "notes": [
            "Pretrained ADE20K demo; not fine-tuned or evaluated on Mapillary Vistas.",
            "Contours include occlusions, not just physical building edges.",
            "Person predictions are not a complete dynamic-object filter.",
            "Occluded surfaces remain unknown; probabilities are not calibrated confidence.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new or empty output directory")
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    # shortcut: fixed 512x512 model input loses fine detail; revisit resolution after baseline evaluation.
    local = MODEL_DIR.exists()
    source = MODEL_DIR if local else CHECKPOINT
    processor = SegformerImageProcessor.from_pretrained(source, do_reduce_labels=False, local_files_only=local)
    model = SegformerForSemanticSegmentation.from_pretrained(source, local_files_only=local)
    if not local:
        model.save_pretrained(MODEL_DIR)
        processor.save_pretrained(MODEL_DIR)
    model = model.to(device).eval()
    mask, probabilities = predict(image, processor, model, device)
    export_results(image, mask, probabilities, args.output, {
        "checkpoint": CHECKPOINT,
        "model_directory": str(MODEL_DIR),
        "source": str(args.image.resolve()),
        "device": device,
        "model_input_size": processor.size,
        "checkpoint_commit": getattr(model.config, "_commit_hash", None),
    })
    print(f"Saved segmentation to {args.output.resolve()}")


if __name__ == "__main__":
    main()
