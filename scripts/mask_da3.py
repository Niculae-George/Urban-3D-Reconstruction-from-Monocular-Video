"""Automatic person and moving-vehicle masking for DA3 outdoor reconstruction."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


DEFAULT_WEIGHTS = Path("models/pretrained/maskrcnn-resnet50-fpn-v2/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth")
ALWAYS_EXCLUDE_IDS = {
    1: "person",
    2: "bicycle",
    4: "motorcycle",
    16: "bird",
    17: "cat",
    18: "dog",
    19: "horse",
}
CARRIED_ACCESSORY_IDS = {
    27: "backpack",
    28: "umbrella",
    31: "handbag",
    33: "suitcase",
}
CONDITIONAL_VEHICLE_IDS = {
    3: "car",
    6: "bus",
    8: "truck",
}

ALWAYS_SCORE_THRESHOLD = 0.45
VEHICLE_SCORE_THRESHOLD = 0.50
VEHICLE_CLASS_THRESHOLDS = {
    3: 0.50,
    6: 0.75,
    8: 0.50,
}
LARGE_FOREGROUND_VEHICLE_AREA_RATIO = 0.20
MASK_PROB_THRESHOLD = 0.45
MIN_TIME_GAP_SECONDS = 0.45
FREE_SPACE_DEPTH_MARGIN = 0.20
STATIC_AGREE_REL_TOL = 0.18
MIN_PROJECTED_PIXELS = 20
MOVING_VIOLATION_RATIO = 0.45
STATIC_SUPPORT_RATIO = 0.35
VALID_MASK_KINDS = (
    "align_exclude",
    "fusion_exclude",
    "person_mask",
    "moving_vehicle_mask",
    "parked_vehicle_mask",
)


def default_dilation_px(shape: tuple[int, int]) -> int:
    """Return safety dilation radius in pixels scaled to the DA3 grid."""
    return max(1, int(round(3.0 * max(shape) / 350.0)))


def _disk_offsets(radius: int) -> list[tuple[int, int]]:
    return [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy * dy + dx * dx <= radius * radius
    ]


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary disk dilation using pure NumPy."""
    arr = np.asarray(mask, dtype=bool)
    if radius <= 0 or not arr.any():
        return arr.copy()
    h, w = arr.shape
    out = np.zeros_like(arr)
    for dy, dx in _disk_offsets(radius):
        y_src = slice(max(0, -dy), min(h, h - dy))
        x_src = slice(max(0, -dx), min(w, w - dx))
        y_dst = slice(max(0, dy), min(h, h + dy))
        x_dst = slice(max(0, dx), min(w, w + dx))
        out[y_dst, x_dst] |= arr[y_src, x_src]
    return out


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary disk erosion using pure NumPy."""
    arr = np.asarray(mask, dtype=bool)
    if radius <= 0 or not arr.any():
        return arr.copy()
    h, w = arr.shape
    out = np.ones_like(arr)
    for dy, dx in _disk_offsets(radius):
        y_src = slice(max(0, -dy), min(h, h - dy))
        x_src = slice(max(0, -dx), min(w, w - dx))
        y_dst = slice(max(0, dy), min(h, h + dy))
        x_dst = slice(max(0, dx), min(w, w + dx))
        layer = np.zeros_like(arr)
        layer[y_dst, x_dst] = arr[y_src, x_src]
        out &= layer
    return out


def project_instance_mask_to_grid(
    prob_src: np.ndarray,
    target_shape: tuple[int, int],
    prob_threshold: float = MASK_PROB_THRESHOLD,
) -> np.ndarray:
    """Resize source probability mask onto DA3 processed grid (H_p, W_p) without cropping."""
    prob = np.asarray(prob_src, dtype=np.float32)
    h_t, w_t = int(target_shape[0]), int(target_shape[1])
    if prob.shape == (h_t, w_t):
        return prob >= prob_threshold
    try:
        import cv2

        resized = cv2.resize(prob, (w_t, h_t), interpolation=cv2.INTER_AREA)
    except ImportError:
        from PIL import Image

        pil_img = Image.fromarray(prob, mode="F")
        resized = np.asarray(pil_img.resize((w_t, h_t), resample=Image.Resampling.BILINEAR), dtype=np.float32)
    return resized >= prob_threshold


def build_frame_masks_from_detections(
    detections: list[dict],
    target_shape: tuple[int, int],
    dilation_px: int | None = None,
) -> dict:
    """Build per-frame person, vehicle-instance, align_exclude, and initial fusion_exclude masks."""
    h_t, w_t = int(target_shape[0]), int(target_shape[1])
    radius = default_dilation_px((h_t, w_t)) if dilation_px is None else int(dilation_px)

    person_raw = np.zeros((h_t, w_t), dtype=bool)
    accessory_masks: list[np.ndarray] = []
    vehicle_instances: list[np.ndarray] = []
    vehicle_labels: list[int] = []
    vehicle_scores: list[float] = []
    person_count = 0

    for det in detections:
        label = int(det["label"])
        score = float(det["score"])
        prob = det["prob"]
        if label in ALWAYS_EXCLUDE_IDS and score >= ALWAYS_SCORE_THRESHOLD:
            inst = project_instance_mask_to_grid(prob, (h_t, w_t))
            if inst.any():
                person_raw |= inst
                if label == 1:
                    person_count += 1
        elif label in CARRIED_ACCESSORY_IDS and score >= ALWAYS_SCORE_THRESHOLD:
            inst = project_instance_mask_to_grid(prob, (h_t, w_t))
            if inst.any():
                accessory_masks.append(inst)
        elif label in CONDITIONAL_VEHICLE_IDS and score >= VEHICLE_CLASS_THRESHOLDS.get(label, VEHICLE_SCORE_THRESHOLD):
            inst = project_instance_mask_to_grid(prob, (h_t, w_t))
            if int(inst.sum()) >= 8:
                vehicle_instances.append(inst)
                vehicle_labels.append(label)
                vehicle_scores.append(score)

    if accessory_masks and person_raw.any():
        person_halo = dilate_mask(person_raw, radius + 2)
        for acc in accessory_masks:
            if (person_halo & acc).any():
                person_raw |= acc

    person_mask = dilate_mask(person_raw, radius)
    vehicle_union_raw = np.zeros((h_t, w_t), dtype=bool)
    large_vehicle_raw = np.zeros((h_t, w_t), dtype=bool)
    for inst in vehicle_instances:
        vehicle_union_raw |= inst
        if float(inst.mean()) >= LARGE_FOREGROUND_VEHICLE_AREA_RATIO:
            large_vehicle_raw |= inst
    vehicle_union = dilate_mask(vehicle_union_raw, radius)
    large_vehicle_union = dilate_mask(large_vehicle_raw, radius)

    align_exclude = person_mask | large_vehicle_union
    fusion_exclude = person_mask | vehicle_union

    if vehicle_instances:
        stacked_vehicles = np.stack(vehicle_instances, axis=0).astype(bool)
    else:
        stacked_vehicles = np.zeros((0, h_t, w_t), dtype=bool)

    return {
        "align_exclude": align_exclude,
        "fusion_exclude": fusion_exclude,
        "person_mask": person_mask,
        "moving_vehicle_mask": vehicle_union,
        "parked_vehicle_mask": np.zeros((h_t, w_t), dtype=bool),
        "vehicle_instances": stacked_vehicles,
        "vehicle_labels": np.asarray(vehicle_labels, dtype=np.int32),
        "vehicle_scores": np.asarray(vehicle_scores, dtype=np.float32),
        "person_count": person_count,
        "vehicle_count": len(vehicle_instances),
        "dilation_px": radius,
    }


def _resolve_input_dir(run_dir: Path) -> Path:
    if (run_dir / "input" / "run.json").is_file():
        return run_dir / "input"
    if (run_dir / "run.json").is_file():
        return run_dir
    raise FileNotFoundError(f"missing run.json under {run_dir} or {run_dir / 'input'}")


def _ordered_unique_images(manifest: dict) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for entry in manifest.get("windows", manifest.get("pairs", [])):
        for image in entry["images"]:
            if image not in seen:
                seen.add(image)
                ordered.append(image)
    return ordered


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def segment_run(
    run_dir: Path,
    output_dir: Path,
    weights_path: Path = DEFAULT_WEIGHTS,
    batch_size: int = 2,
    device: str | None = None,
    save_previews: bool = False,
) -> dict:
    """Run Mask R-CNN v2 instance segmentation once per unique frame onto the DA3 grid."""
    import torch
    from PIL import Image
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from torchvision.transforms.functional import to_tensor

    start = time.perf_counter()
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Mask R-CNN weights not found: {weights_path}")

    input_dir = _resolve_input_dir(run_dir)
    manifest = json.loads((input_dir / "run.json").read_text())
    entries = manifest.get("windows", manifest.get("pairs", []))
    if not entries:
        raise ValueError("manifest has no windows")
    first_npz = input_dir / Path(entries[0]["output"]).name / "exports" / "mini_npz" / "results.npz"
    with np.load(first_npz, allow_pickle=False) as data:
        target_shape = tuple(int(x) for x in data["depth"].shape[1:])

    images = _ordered_unique_images(manifest)
    if not images:
        raise ValueError("manifest has no images")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(dev)
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    frame_records: list[dict] = []
    dilation_px = default_dilation_px(target_shape)

    with torch.inference_mode():
        for batch_start in range(0, len(images), max(1, int(batch_size))):
            batch_paths = images[batch_start:batch_start + max(1, int(batch_size))]
            tensors = []
            for img_str in batch_paths:
                with Image.open(img_str) as pil_img:
                    tensors.append(to_tensor(pil_img.convert("RGB")).to(dev))
            outputs = model(tensors)
            for offset, (img_str, pred) in enumerate(zip(batch_paths, outputs)):
                idx = batch_start + offset
                labels = pred["labels"].detach().cpu().numpy()
                scores = pred["scores"].detach().cpu().numpy()
                masks = pred["masks"].detach().cpu().numpy()
                detections = []
                for k in range(len(labels)):
                    lab = int(labels[k])
                    sc = float(scores[k])
                    if lab in ALWAYS_EXCLUDE_IDS or lab in CARRIED_ACCESSORY_IDS:
                        if sc < ALWAYS_SCORE_THRESHOLD:
                            continue
                    elif lab in CONDITIONAL_VEHICLE_IDS:
                        if sc < VEHICLE_CLASS_THRESHOLDS.get(lab, VEHICLE_SCORE_THRESHOLD):
                            continue
                    else:
                        continue
                    detections.append({"label": lab, "score": sc, "prob": masks[k, 0]})

                built = build_frame_masks_from_detections(detections, target_shape, dilation_px=dilation_px)
                mask_file = f"mask_{idx:04d}.npz"
                np.savez_compressed(
                    output_dir / mask_file,
                    align_exclude=built["align_exclude"],
                    fusion_exclude=built["fusion_exclude"],
                    person_mask=built["person_mask"],
                    moving_vehicle_mask=built["moving_vehicle_mask"],
                    parked_vehicle_mask=built["parked_vehicle_mask"],
                    vehicle_instances=built["vehicle_instances"],
                    vehicle_labels=built["vehicle_labels"],
                    vehicle_scores=built["vehicle_scores"],
                )
                total_px = int(target_shape[0] * target_shape[1])
                frame_records.append({
                    "index": idx,
                    "image": img_str,
                    "image_name": Path(img_str).name,
                    "mask_file": mask_file,
                    "persons": int(built["person_count"]),
                    "vehicles": int(built["vehicle_count"]),
                    "moving_vehicles": int(built["vehicle_count"]),
                    "parked_vehicles": 0,
                    "ambiguous_vehicles": 0,
                    "align_masked_pixels": int(built["align_exclude"].sum()),
                    "fusion_masked_pixels": int(built["fusion_exclude"].sum()),
                    "align_masked_ratio": round(float(built["align_exclude"].sum() / total_px), 6),
                    "fusion_masked_ratio": round(float(built["fusion_exclude"].sum() / total_px), 6),
                    "vehicle_decisions": [],
                })

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    report = {
        "version": 1,
        "stage": "segmented",
        "model": "maskrcnn_resnet50_fpn_v2",
        "weights_path": str(weights_path.resolve()),
        "weights_sha256": _file_sha256(weights_path),
        "target_shape": [target_shape[0], target_shape[1]],
        "dilation_px": dilation_px,
        "thresholds": {
            "always_score": ALWAYS_SCORE_THRESHOLD,
            "vehicle_score": VEHICLE_SCORE_THRESHOLD,
            "mask_prob": MASK_PROB_THRESHOLD,
        },
        "device": str(dev),
        "peak_cuda_allocated_bytes": peak_vram,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "summary": {
            "total_frames": len(frame_records),
            "frames_with_persons": sum(1 for r in frame_records if r["persons"] > 0),
            "frames_with_vehicles": sum(1 for r in frame_records if r["vehicles"] > 0),
            "total_person_detections": sum(r["persons"] for r in frame_records),
            "total_vehicle_detections": sum(r["vehicles"] for r in frame_records),
            "moving_vehicles": sum(r["moving_vehicles"] for r in frame_records),
            "parked_vehicles": 0,
            "ambiguous_vehicles": 0,
        },
        "frames": frame_records,
    }
    (output_dir / "masks.json").write_text(json.dumps(report, indent=2) + "\n")
    if save_previews:
        _write_preview_contact_sheet(output_dir, report)
    return report


def _smooth_depth_mask(depth: np.ndarray, rel_tol: float = 0.15) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(d) & (d > 0.0)
    smooth = valid.copy()
    if d.shape[0] < 2 or d.shape[1] < 2:
        return smooth
    for axis, s0, s1 in ((0, slice(None, -1), slice(1, None)), (1, slice(None, -1), slice(1, None))):
        a = d[s0, :] if axis == 0 else d[:, s0]
        b = d[s1, :] if axis == 0 else d[:, s1]
        va = valid[s0, :] if axis == 0 else valid[:, s0]
        vb = valid[s1, :] if axis == 0 else valid[:, s1]
        both = va & vb
        rel_diff = np.zeros_like(a)
        rel_diff[both] = np.abs(a[both] - b[both]) / np.maximum(np.minimum(a[both], b[both]), 1e-6)
        ok = ~both | (rel_diff <= rel_tol)
        if axis == 0:
            smooth[s0, :] &= ok
            smooth[s1, :] &= ok
        else:
            smooth[:, s0] &= ok
            smooth[:, s1] &= ok
    return smooth


def _write_preview_contact_sheet(masks_dir: Path, report: dict, max_tiles: int = 12) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    frames = report.get("frames", [])
    if not frames:
        return
    indices = np.linspace(0, len(frames) - 1, min(max_tiles, len(frames)), dtype=int)
    tiles = []
    tile_w, tile_h = 350, 196
    for idx in indices:
        rec = frames[int(idx)]
        img_path = Path(rec["image"])
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB").resize((tile_w, tile_h)), dtype=np.float32)
        with np.load(masks_dir / rec["mask_file"], allow_pickle=False) as data:
            person_m = data["person_mask"]
            moving_m = data["moving_vehicle_mask"]
            parked_m = data["parked_vehicle_mask"]
        if person_m.shape != (tile_h, tile_w):
            def _rs(m):
                return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((tile_w, tile_h), Image.Resampling.NEAREST)) > 0
            person_m, moving_m, parked_m = _rs(person_m), _rs(moving_m), _rs(parked_m)
        overlay = rgb.copy()
        overlay[parked_m] = 0.55 * overlay[parked_m] + 0.45 * np.array([40.0, 210.0, 90.0])
        overlay[moving_m] = 0.55 * overlay[moving_m] + 0.45 * np.array([245.0, 150.0, 30.0])
        overlay[person_m] = 0.55 * overlay[person_m] + 0.45 * np.array([230.0, 50.0, 50.0])
        tile = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(tile)
        draw.text((6, 6), f"#{rec['index']} P:{rec['persons']} M:{rec['moving_vehicles']} K:{rec['parked_vehicles']}", fill=(255, 255, 255))
        tiles.append(tile)
    if not tiles:
        return
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (20, 20, 20))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * tile_w, r * tile_h))
    sheet.save(masks_dir / "preview_contact_sheet.jpg", quality=90)


def classify_vehicle_motion(
    run_dir: Path,
    alignment_path: Path,
    masks_dir: Path,
    save_previews: bool = False,
) -> dict:
    """Classify each vehicle instance as moving, parked, or ambiguous using multi-view 3D depth consistency."""
    start = time.perf_counter()
    run_dir = Path(run_dir)
    alignment_path = Path(alignment_path)
    masks_dir = Path(masks_dir)

    input_dir = _resolve_input_dir(run_dir)
    manifest = json.loads((input_dir / "run.json").read_text())
    alignment = json.loads(alignment_path.read_text())
    report = json.loads((masks_dir / "masks.json").read_text())
    timestamps: dict[str, float] = {}
    frames_json = run_dir / "frames.json"
    if frames_json.is_file():
        for fr in json.loads(frames_json.read_text()).get("frames", []):
            timestamps[fr["image"]] = float(fr["timestamp_seconds"])

    entries = manifest.get("windows", manifest.get("pairs", []))
    align_windows = alignment.get("windows", [])
    if len(entries) != len(align_windows):
        raise ValueError("alignment report and manifest window counts differ")

    accepted_frames: list[dict] = []
    seen: set[str] = set()
    for entry, item in zip(entries, align_windows):
        if item.get("status") != "accepted" or "transform_to_first" not in item:
            continue
        t_mat = np.asarray(item["transform_to_first"], dtype=np.float64)
        scale = float(np.cbrt(np.linalg.det(t_mat[:3, :3])))
        q = t_mat[:3, :3] / scale
        b = t_mat[:3, 3]
        npz_path = input_dir / Path(entry["output"]).name / "exports" / "mini_npz" / "results.npz"
        with np.load(npz_path, allow_pickle=False) as data:
            depths = data["depth"]
            confs = data["conf"]
            intrinsics = data["intrinsics"]
            extrinsics = data["extrinsics"]
        for f_idx, image_id in enumerate(entry["images"]):
            if image_id in seen:
                continue
            seen.add(image_id)
            ext = extrinsics[f_idx].astype(np.float64)
            rot = ext[:, :3]
            trans = ext[:, 3]
            c_win = -rot.T @ trans
            c_glob = scale * (q @ c_win) + b
            r_glob = rot @ q.T
            t_glob = -r_glob @ c_glob
            accepted_frames.append({
                "pos": len(accepted_frames),
                "image": image_id,
                "timestamp": timestamps.get(image_id),
                "depth": depths[f_idx].astype(np.float64),
                "conf": confs[f_idx].astype(np.float64),
                "smooth": _smooth_depth_mask(depths[f_idx]),
                "k": intrinsics[f_idx].astype(np.float64),
                "k_inv": np.linalg.inv(intrinsics[f_idx].astype(np.float64)),
                "r_glob": r_glob,
                "t_glob": t_glob,
                "c_glob": c_glob,
                "scale": scale,
            })

    by_image = {rec["image"]: rec for rec in report["frames"]}
    accepted_by_image = {af["image"]: af for af in accepted_frames}
    dilation_px = int(report.get("dilation_px", default_dilation_px(tuple(report["target_shape"]))))

    for af in accepted_frames:
        rec = by_image.get(af["image"])
        if rec is None:
            continue
        npz_file = masks_dir / rec["mask_file"]
        with np.load(npz_file, allow_pickle=False) as data:
            saved = {k: data[k] for k in data.files}
        instances = saved["vehicle_instances"]
        person_mask = saved["person_mask"]
        align_exclude = saved["align_exclude"]
        h_p, w_p = person_mask.shape

        moving_raw = np.zeros((h_p, w_p), dtype=bool)
        parked_raw = np.zeros((h_p, w_p), dtype=bool)
        decisions: list[dict] = []
        moving_cnt = 0
        parked_cnt = 0
        ambig_cnt = 0

        for inst_idx in range(len(instances)):
            inst = instances[inst_idx]
            interior = erode_mask(inst, 2)
            if int(interior.sum()) < 12:
                interior = erode_mask(inst, 1)
            if int(interior.sum()) < 12:
                interior = inst
            valid_pts = interior & np.isfinite(af["depth"]) & (af["depth"] > 0.0) & np.isfinite(af["conf"]) & (af["conf"] > 0.0) & af["smooth"]
            if int(valid_pts.sum()) < 12:
                status = "ambiguous"
                ambig_cnt += 1
                moving_raw |= inst
                decisions.append({"instance": inst_idx, "status": status, "valid_pixels": int(valid_pts.sum())})
                continue

            v_coords, u_coords = np.nonzero(valid_pts)
            d_vals = af["scale"] * af["depth"][v_coords, u_coords]
            pixels = np.stack((u_coords, v_coords, np.ones_like(u_coords)), axis=-1).astype(np.float64)
            cam_pts = (pixels @ af["k_inv"].T) * d_vals[:, None]
            world_pts = cam_pts @ af["r_glob"] + af["c_glob"]

            sep_viols: list[float] = []
            all_agrees: list[float] = []
            for other in accepted_frames:
                if other["pos"] == af["pos"] or abs(other["pos"] - af["pos"]) > 40:
                    continue
                if af["timestamp"] is not None and other["timestamp"] is not None:
                    is_separated = abs(other["timestamp"] - af["timestamp"]) >= MIN_TIME_GAP_SECONDS
                else:
                    min_step = 2 if len(accepted_frames) >= 3 else 1
                    is_separated = abs(other["pos"] - af["pos"]) >= min_step

                p_cam = world_pts @ other["r_glob"].T + other["t_glob"]
                z_proj = p_cam[:, 2]
                in_front = z_proj > 1e-4
                if not in_front.any():
                    continue
                fx, fy = other["k"][0, 0], other["k"][1, 1]
                cx, cy = other["k"][0, 2], other["k"][1, 2]
                u_j = np.rint(fx * (p_cam[in_front, 0] / z_proj[in_front]) + cx).astype(np.int64)
                v_j = np.rint(fy * (p_cam[in_front, 1] / z_proj[in_front]) + cy).astype(np.int64)
                in_bounds = (u_j >= 0) & (u_j < w_p) & (v_j >= 0) & (v_j < h_p)
                if not in_bounds.any():
                    continue
                u_v, v_v = u_j[in_bounds], v_j[in_bounds]
                z_v = z_proj[in_front][in_bounds]
                d_obs_raw = other["depth"][v_v, u_v]
                c_obs = other["conf"][v_v, u_v]
                obs_ok = np.isfinite(d_obs_raw) & (d_obs_raw > 0.0) & np.isfinite(c_obs) & (c_obs > 0.0)
                min_vis = min(MIN_PROJECTED_PIXELS, max(8, len(world_pts) // 2))
                if int(obs_ok.sum()) < min_vis:
                    continue
                d_obs = other["scale"] * d_obs_raw[obs_ok]
                z_vis = z_v[obs_ok]
                viol_ratio = float(np.mean(d_obs > z_vis * (1.0 + FREE_SPACE_DEPTH_MARGIN)))
                agree_ratio = float(np.mean(np.abs(d_obs - z_vis) <= STATIC_AGREE_REL_TOL * z_vis))
                all_agrees.append(agree_ratio)
                if is_separated:
                    sep_viols.append(viol_ratio)

            max_viol = max(sep_viols) if sep_viols else 0.0
            ge35_count = sum(1 for v in sep_viols if v >= 0.35)
            max_agree = max(all_agrees) if all_agrees else 0.0

            if max_viol >= MOVING_VIOLATION_RATIO or ge35_count >= 2:
                status = "moving"
                moving_cnt += 1
                moving_raw |= inst
            elif max_viol < 0.35 and max_agree >= STATIC_SUPPORT_RATIO:
                status = "parked"
                parked_cnt += 1
                parked_raw |= inst
            else:
                status = "ambiguous"
                ambig_cnt += 1
                moving_raw |= inst

            decisions.append({
                "instance": inst_idx,
                "status": status,
                "max_free_space_violation": round(max_viol, 4),
                "max_static_agreement": round(max_agree, 4),
                "separated_views_checked": len(sep_viols),
            })

        parked_vehicle_mask = parked_raw
        moving_vehicle_mask = dilate_mask(moving_raw, dilation_px) & (~parked_vehicle_mask)
        fusion_exclude = person_mask | moving_vehicle_mask

        np.savez_compressed(
            npz_file,
            align_exclude=align_exclude,
            fusion_exclude=fusion_exclude,
            person_mask=person_mask,
            moving_vehicle_mask=moving_vehicle_mask,
            parked_vehicle_mask=parked_vehicle_mask,
            vehicle_instances=instances,
            vehicle_labels=saved["vehicle_labels"],
            vehicle_scores=saved["vehicle_scores"],
        )
        total_px = int(h_p * w_p)
        rec["moving_vehicles"] = moving_cnt
        rec["parked_vehicles"] = parked_cnt
        rec["ambiguous_vehicles"] = ambig_cnt
        rec["fusion_masked_pixels"] = int(fusion_exclude.sum())
        rec["fusion_masked_ratio"] = round(float(fusion_exclude.sum() / total_px), 6)
        rec["vehicle_decisions"] = decisions

    report["stage"] = "classified"
    report["classification_elapsed_seconds"] = round(time.perf_counter() - start, 3)
    report["summary"].update({
        "accepted_frames_classified": len(accepted_by_image),
        "moving_vehicles": sum(r["moving_vehicles"] for r in report["frames"]),
        "parked_vehicles": sum(r["parked_vehicles"] for r in report["frames"]),
        "ambiguous_vehicles": sum(r["ambiguous_vehicles"] for r in report["frames"]),
    })
    (masks_dir / "masks.json").write_text(json.dumps(report, indent=2) + "\n")
    if save_previews:
        _write_preview_contact_sheet(masks_dir, report)
    return report


def load_frame_mask(
    masks_dir: Path,
    image_id: str,
    kind: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    """Load one boolean mask array from masks_dir for image_id without importing torch/cv2."""
    if kind not in VALID_MASK_KINDS:
        raise ValueError(f"unsupported mask kind {kind!r}; expected one of {VALID_MASK_KINDS}")
    masks_dir = Path(masks_dir)
    manifest_path = masks_dir / "masks.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing masks.json in {masks_dir}")
    report = json.loads(manifest_path.read_text())
    frames = report.get("frames", [])

    matched = None
    for rec in frames:
        if rec.get("image") == image_id:
            matched = rec
            break
    if matched is None:
        resolved = str(Path(image_id).resolve())
        for rec in frames:
            if str(Path(rec.get("image", "")).resolve()) == resolved:
                matched = rec
                break
    if matched is None:
        name = Path(image_id).name
        by_name = [rec for rec in frames if rec.get("image_name") == name or Path(rec.get("image", "")).name == name]
        if len(by_name) == 1:
            matched = by_name[0]
    if matched is None:
        raise KeyError(f"no mask entry found for image {image_id!r} in {manifest_path}")

    with np.load(masks_dir / matched["mask_file"], allow_pickle=False) as data:
        if kind not in data:
            raise KeyError(f"mask {kind!r} missing in {matched['mask_file']}")
        arr = np.asarray(data[kind], dtype=bool)
    if arr.shape != tuple(expected_shape):
        raise ValueError(f"mask shape {arr.shape} disagrees with expected shape {expected_shape} for {image_id}")
    return arr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    seg = subparsers.add_parser("segment", help="Segment unique frames onto the DA3 grid")
    seg.add_argument("run_dir", type=Path, help="Run directory or input directory containing run.json")
    seg.add_argument("--output-dir", type=Path, required=True, help="Directory for masks.json and mask_NNNN.npz")
    seg.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Local Mask R-CNN v2 weights path")
    seg.add_argument("--batch-size", type=int, default=2)
    seg.add_argument("--device", help="Torch device (default: cuda if available else cpu)")
    seg.add_argument("--save-previews", action="store_true")

    cls = subparsers.add_parser("classify-motion", help="Classify vehicles as parked vs moving using aligned poses")
    cls.add_argument("run_dir", type=Path, help="Run directory containing input/ and frames.json")
    cls.add_argument("--alignment", type=Path, required=True, help="Path to alignment.json")
    cls.add_argument("--masks-dir", type=Path, required=True, help="Path to masks directory")
    cls.add_argument("--save-previews", action="store_true")

    args = parser.parse_args()
    if args.command == "segment":
        report = segment_run(
            args.run_dir,
            args.output_dir,
            weights_path=args.weights,
            batch_size=args.batch_size,
            device=args.device,
            save_previews=args.save_previews,
        )
        print(json.dumps(report["summary"], indent=2))
        return 0
    if args.command == "classify-motion":
        report = classify_vehicle_motion(
            args.run_dir,
            args.alignment,
            args.masks_dir,
            save_previews=args.save_previews,
        )
        print(json.dumps(report["summary"], indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
