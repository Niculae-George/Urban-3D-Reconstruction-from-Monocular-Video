#!/usr/bin/env python3
"""Generate two tiny depth-derived GLB scenes, using only Python's stdlib.

This checks unprojection, masking and object separation, without any ML model.
Depth is optical-axis Z in metres, not distance along the viewing ray.
"""

import argparse
import json
import struct
from pathlib import Path


CAMERA = {"width": 96, "height": 72, "fx": 80.0, "fy": 80.0,
          "cx": 48.0, "cy": 36.0}
NAMES = ("SM_Background", "SM_Object")
COLORS = ([0.6, 0.6, 0.6, 1.0], [0.95, 0.4, 0.12, 1.0])


def synthetic_observation():
    depth, instances, valid = [], [], []
    for v in range(CAMERA["height"]):
        for u in range(CAMERA["width"]):
            foreground = 32 <= u < 64 and 10 <= v < 26
            depth.append(2.0 if foreground else 4.0)
            instances.append(int(foreground))
            valid.append(v < CAMERA["height"] // 2)
    return depth, instances, valid


def mesh_from_depth(depth, instances, valid):
    width, height = CAMERA["width"], CAMERA["height"]
    meshes = [{"name": name, "positions": [], "indices": []} for name in NAMES]
    pixel_to_vertex = [{} for _ in NAMES]
    for pixel, z in enumerate(depth):
        if not valid[pixel]:
            continue
        v, u = divmod(pixel, width)
        x = (u + 0.5 - CAMERA["cx"]) * z / CAMERA["fx"]
        y = (v + 0.5 - CAMERA["cy"]) * z / CAMERA["fy"]
        instance = instances[pixel]
        pixel_to_vertex[instance][pixel] = len(meshes[instance]["positions"])
        # OpenCV camera: right/down/forward -> glTF: right/up/backward.
        meshes[instance]["positions"].append((x, -y, -z))

    for v in range(height - 1):
        for u in range(width - 1):
            a = v * width + u
            b, c, d = a + 1, a + width, a + width + 1
            # Counter-clockwise when viewed from the source camera: normal +Z.
            for triangle in ((a, c, b), (b, c, d)):
                if not all(valid[p] for p in triangle):
                    continue
                instance = instances[triangle[0]]
                if any(instances[p] != instance for p in triangle):
                    continue
                if max(depth[p] for p in triangle) - min(depth[p] for p in triangle) > 0.25:
                    continue
                meshes[instance]["indices"].extend(
                    pixel_to_vertex[instance][p] for p in triangle
                )
    return meshes


def write_glb(path, meshes, masked):
    binary = bytearray()
    views, accessors, gltf_meshes = [], [], []

    def add_accessor(values, component_type, kind, count, target, bounds=None):
        offset = len(binary)
        code = "f" if component_type == 5126 else "I"
        payload = struct.pack(f"<{len(values)}{code}", *values)
        binary.extend(payload)
        views.append({"buffer": 0, "byteOffset": offset,
                      "byteLength": len(payload), "target": target})
        accessor = {"bufferView": len(views) - 1, "componentType": component_type,
                    "count": count, "type": kind}
        if bounds:
            accessor["min"], accessor["max"] = bounds
        accessors.append(accessor)
        return len(accessors) - 1

    for index, mesh in enumerate(meshes):
        positions = mesh["positions"]
        bounds = ([min(p[axis] for p in positions) for axis in range(3)],
                  [max(p[axis] for p in positions) for axis in range(3)])
        position_accessor = add_accessor(
            [value for p in positions for value in p], 5126, "VEC3", len(positions), 34962, bounds
        )
        normal_accessor = add_accessor(
            [0.0, 0.0, 1.0] * len(positions), 5126, "VEC3", len(positions), 34962
        )
        index_accessor = add_accessor(
            mesh["indices"], 5125, "SCALAR", len(mesh["indices"]), 34963
        )
        gltf_meshes.append({"name": mesh["name"], "primitives": [{
            "attributes": {"POSITION": position_accessor, "NORMAL": normal_accessor},
            "indices": index_accessor, "material": index, "mode": 4,
        }]})

    document = {
        "asset": {"version": "2.0", "generator": "LICENTA diagnostic depth mesh"},
        "scene": 0,
        "scenes": [{"name": "Diagnostic", "nodes": [0, 1]}],
        "nodes": [{"name": mesh["name"], "mesh": i} for i, mesh in enumerate(meshes)],
        "meshes": gltf_meshes,
        "materials": [{
            "name": name + "_Material", "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": color,
                                    "metallicFactor": 0.0, "roughnessFactor": 1.0},
        } for name, color in zip(NAMES, COLORS)],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
        "extras": {"synthetic": True, "camera": CAMERA,
                   "depth_convention": "optical_axis_z_metres",
                   "lower_half_excluded": masked},
    }
    json_chunk = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    json_chunk += b" " * (-len(json_chunk) % 4)
    binary += b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(json_chunk), b"JSON") + json_chunk
        + struct.pack("<I4s", len(binary), b"BIN\x00") + binary
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "outputs" / "diagnostic")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    depth, instances, valid = synthetic_observation()
    width = CAMERA["width"]

    def rows(values):
        return [values[start:start + width] for start in range(0, len(values), width)]

    (args.output_dir / "depth.json").write_text(json.dumps({
        "camera": CAMERA, "depth_convention": "optical_axis_z_metres",
        "depth": rows(depth), "instance_id": rows(instances), "valid": rows(valid),
        "instance_names": {str(i): name for i, name in enumerate(NAMES)},
    }, indent=2), encoding="utf-8")

    summary = {"synthetic": True, "units": "metres", "camera": CAMERA,
               "expected_optical_depth_cm": {"SM_Background": 400, "SM_Object": 200},
               "variants": {}}
    for masked in (False, True):
        variant = "masked" if masked else "unmasked"
        meshes = mesh_from_depth(depth, instances, valid if masked else [True] * len(depth))
        path = args.output_dir / f"diagnostic_{variant}.glb"
        write_glb(path, meshes, masked)
        summary["variants"][variant] = {
            "file": path.name,
            "meshes": [{"name": m["name"], "vertices": len(m["positions"]),
                        "triangles": len(m["indices"]) // 3} for m in meshes],
        }
        print(path.resolve())
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
